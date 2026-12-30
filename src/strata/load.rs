use super::*;
use ::strata::gpu::{self, GpuJob};
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::mpsc::Sender;

fn job_count(s: &Strata, e: &Entry) -> usize {
    if e.codec == Codec::Raw {
        1
    } else {
        (e.numel() as usize).div_ceil(s.tensor_plan(e).chunk)
    }
}

fn payload(s: &Strata, e: &Entry, opt: &PrefixOptions) -> usize {
    let layers = if e.codec == Codec::Raw {
        1
    } else {
        opt.depth_for(e).min(s.tensor_plan(e).layers())
    };
    e.segments[..layers]
        .iter()
        .map(|&(_, len)| len as usize)
        .sum::<usize>()
        + gpu::PAD
}

// Use the same packing eligibility and allocation sizes in preflight and
// execution. Only the count of exception blocks depends on decoded values.
fn compact_layout(s: &Strata, e: &Entry, opt: &PrefixOptions) -> Option<(usize, usize, usize)> {
    let plan = s.tensor_plan(e);
    let bits = plan
        .bounds
        .get(opt.depth_for(e) - 1)
        .copied()
        .unwrap_or(16)
        .saturating_add(2);
    if opt.packing != Packing::Compact
        || e.codec != Codec::Ebp
        || plan.block != 256
        || !(4..=9).contains(&bits)
        || !e.shape.last().is_some_and(|w| w.is_multiple_of(256))
    {
        return None;
    }
    let blocks = e.numel() as usize / 256;
    let words = blocks * 8 * bits as usize + 1;
    Some((bits as usize, blocks, words))
}

/// The pipelined reader pins both full input regions until its streams finish.
/// Other readers keep one ordinary payload and job list alive at a time.
#[derive(Default, Clone, Copy)]
pub(super) struct Staging {
    pub host: usize,
    pub pinned: usize,
    pub minimum: usize,
    pub maximum: usize,
}

pub(super) fn staging(s: &Strata, order: &[usize], opt: &PrefixOptions) -> Staging {
    let descriptors = |e: &Entry| job_count(s, e) * size_of::<GpuJob>();
    if opt.order == LoadOrder::Pipeline {
        let jobs = s.entries.iter().map(descriptors).sum::<usize>();
        let pinned = gpu::blob_len(s, Some(opt.depth)) as usize + gpu::PAD + jobs;
        let dense = s
            .entries
            .iter()
            .map(|e| e.nbytes().next_multiple_of(256) as usize)
            .sum::<usize>();
        // The library also builds a pageable Vec of jobs for one batch.
        return Staging {
            host: pinned + 2 * jobs,
            pinned,
            minimum: dense + pinned,
            maximum: dense + pinned,
        };
    }
    let mut buffers = Staging::default();
    let (mut smallest, mut largest) = (0, 0);
    for &i in order {
        let e = &s.entries[i];
        let decode = payload(s, e, opt) + descriptors(e);
        buffers.host = buffers.host.max(decode);
        let dense = e.nbytes() as usize;
        // The decoder holds the previous matrices and this BF16 output.
        // Its input buffers are released before compact packing starts.
        let (resident, low, high) = match compact_layout(s, e, opt) {
            None => (dense, decode, decode),
            Some((_, blocks, words)) => {
                let fixed = 4 * (words + blocks);
                // Keep at least one BF16 exception slot. Retain a packed
                // image only when smaller than dense. The counter adds 4 B.
                (
                    (fixed + 2).min(dense),
                    decode.max(fixed + 4),
                    decode.max(dense + 4),
                )
            }
        };
        buffers.minimum = buffers.minimum.max(smallest + dense + low);
        buffers.maximum = buffers.maximum.max(largest + dense + high);
        smallest += resident;
        largest += dense;
    }
    buffers
}

fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    s: Arc<Strata>,
    order: Vec<usize>,
    opt: &PrefixOptions,
    path: &Path,
    ordinal: usize,
    budget: usize,
    buffers: Staging,
    ctx: Arc<CudaContext>,
    tx: &Sender<Message>,
    start: Instant,
) -> Result<()> {
    let stream = ctx.new_stream()?;
    // This budget includes temporary decode/packing buffers, in addition to final weights.
    let limit = budget.min(ctx.mem_get_info()?.0.saturating_sub(128 << 20));
    let mut stats = StorageStats::default();
    if opt.order == LoadOrder::Pipeline {
        stats.peak_preparation_device_bytes = buffers.maximum;
        if stats.peak_preparation_device_bytes > limit {
            return Err("Strata pipeline exceeds the available device budget".into());
        }
        let gpu = gpu::Gpu::open(ordinal as i32, 0)?;
        let mut loader = gpu::Loader::new(&gpu, 4)?;
        let loaded = loader.load(path, Some(opt.depth))?;
        // Same primary context and a completed, uniquely owned cuMemAlloc allocation.
        let bytes = Arc::new(unsafe {
            stream.upgrade_device_ptr::<u8>(loaded.out, loaded.out_bytes as usize)
        });
        drop(loader);
        stats.read_payload_bytes = loaded.read_bytes;
        stats.resident_weight_bytes = loaded.out_bytes as usize;
        stats.dense_matrices = s.entries.iter().filter(|e| e.shape.len() == 2).count();
        stats.worker_ms = elapsed(start);
        stats.last_matrix_ready_ms = stats.worker_ms;
        for i in order {
            let (off, n) = loaded.outputs[i];
            let m = PreparedMatrix::Dense {
                bytes: bytes.clone(),
                offset: off as usize,
                len: n as usize,
            };
            if tx.send(Ok((i, m, stats.clone()))).is_err() {
                break;
            }
        }
        return Ok(());
    }
    let decode_module = ctx.load_module(Ptx::from_src(include_str!(
        "../../crates/strata/gpu/decode.ptx"
    )))?;
    let decode = decode_module.load_function("strata_decode")?;
    let module = ctx.load_module(Ptx::from_src(include_str!("../../kernels/projection.ptx")))?;
    let pack = module.load_function("pack_prefix")?;
    let copy_raw = module.load_function("copy_raw")?;
    for i in order {
        let e = &s.entries[i];
        let depth = opt.depth_for(e);
        let count = e.numel() as usize;
        let len = count * 2;
        let mut jobs = Vec::with_capacity(job_count(&s, e));
        let mut threads = 32;
        gpu::entry_jobs(
            &s,
            e,
            depth,
            0,
            &|base, n| &s.data[s.data_start as usize + base as usize..][..n],
            &mut jobs,
            &mut threads,
        )?;
        let mut blob = Vec::with_capacity(payload(&s, e, opt));
        let layers = if e.codec == Codec::Raw {
            1
        } else {
            depth.min(s.tensor_plan(e).layers())
        };
        for l in 0..layers {
            let base = s.layers[l].0 + e.segments[l].0;
            let dest = blob.len() as u64;
            for job in &mut jobs {
                job.lay_off[l] = dest + (job.lay_off[l] - base);
            }
            blob.extend_from_slice(segment(&s, e, l)?);
        }
        stats.read_payload_bytes += blob.len() as u64;
        blob.resize(blob.len() + gpu::PAD, 0);
        let desc = gpu::jobs_bytes(&jobs);
        let used = stats.resident_weight_bytes;
        let mut peak = used + len + blob.len() + desc.len();
        if peak > limit {
            return Err("Strata decode exceeds the available device budget".into());
        }
        let mut dense = unsafe { stream.alloc::<u8>(len)? };
        {
            let compressed = stream.clone_htod(&blob)?;
            let descriptors = stream.clone_htod(desc)?;
            let njobs = jobs.len() as u32;
            let cfg = LaunchConfig {
                grid_dim: (njobs, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 384,
            };
            // Validated extent tables determine all reads and disjoint writes for these jobs.
            unsafe {
                stream
                    .launch_builder(&decode)
                    .arg(&compressed)
                    .arg(&descriptors)
                    .arg(&njobs)
                    .arg(&mut dense)
                    .arg(&0u64)
                    .launch(cfg)?
            };
            stream.synchronize()?;
        }
        drop(blob);
        let mut compact = None;
        if let Some((bits, blocks, words)) = compact_layout(&s, e, opt) {
            let packing_bytes = 4 * (words + blocks + 1);
            peak = peak.max(used + len + packing_bytes);
            if peak > limit {
                return Err("Strata packing exceeds the available device budget".into());
            }
            let mut codes = stream.alloc_zeros::<u32>(words)?;
            let mut headers = unsafe { stream.alloc::<u32>(blocks)? };
            let mut nraw = stream.alloc_zeros::<u32>(1)?;
            let cfg = LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&pack)
                    .arg(&dense)
                    .arg(&mut codes)
                    .arg(&mut headers)
                    .arg(&mut nraw)
                    .arg(&(bits as i32))
                    .launch(cfg)?
            };
            let failures = stream.clone_dtoh(&nraw)?[0] as usize;
            stats.raw_exception_blocks += failures;
            let raw_bytes = (failures * 256).max(1) * 2;
            if words * 4 + blocks * 4 + raw_bytes < len {
                peak = peak.max(used + len + packing_bytes + raw_bytes);
                if peak > limit {
                    return Err("Strata exception storage exceeds device budget".into());
                }
                let mut raw = unsafe { stream.alloc::<u16>(raw_bytes / 2)? };
                if failures > 0 {
                    let cfg = LaunchConfig {
                        grid_dim: (blocks as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    unsafe {
                        stream
                            .launch_builder(&copy_raw)
                            .arg(&dense)
                            .arg(&headers)
                            .arg(&mut raw)
                            .launch(cfg)?
                    };
                    stream.synchronize()?;
                }
                stats.resident_weight_bytes += words * 4 + blocks * 4 + raw_bytes;
                stats.compact_matrices += 1;
                compact = Some(PreparedMatrix::Compact {
                    codes,
                    headers,
                    raw,
                    bits: bits as i32,
                });
            }
        }
        let m = compact.unwrap_or_else(|| {
            stats.resident_weight_bytes += len;
            stats.dense_matrices += 1;
            PreparedMatrix::Dense {
                bytes: Arc::new(dense),
                offset: 0,
                len,
            }
        });
        stats.peak_preparation_device_bytes = stats.peak_preparation_device_bytes.max(peak);
        stats.worker_ms = elapsed(start);
        stats.last_matrix_ready_ms = stats.worker_ms;
        if tx.send(Ok((i, m, stats.clone()))).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a CUDA device"]
    fn compact_midpoints_or_raw_bf16_bits_survive_admission() -> Result<()> {
        let gpu = Device::new(0, 8 << 20)?;
        let stream = gpu.context().new_stream()?;
        let module = gpu
            .context()
            .load_module(Ptx::from_src(include_str!("../../kernels/projection.ptx")))?;
        let pack = module.load_function("pack_prefix")?;
        let raw_copy = module.load_function("copy_raw")?;
        for exceptional in [false, true] {
            let mut values: Vec<u16> = [0x3ff0, 0xbf90, 0x3ec0, 0]
                .into_iter()
                .cycle()
                .take(512)
                .collect();
            values[256] = 0x8000;
            values[257] = 0x3f81;
            if exceptional {
                values[258] = 0xff80;
                values[259] = 0x7fc1;
            }
            let dense = stream.clone_htod(&values)?;
            let mut words = stream.alloc_zeros::<u32>(65)?;
            let mut headers = stream.alloc_zeros::<u32>(2)?;
            let mut failures = stream.alloc_zeros::<u32>(1)?;
            let cfg = LaunchConfig {
                grid_dim: (2, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&pack)
                    .arg(&dense)
                    .arg(&mut words)
                    .arg(&mut headers)
                    .arg(&mut failures)
                    .arg(&4i32)
                    .launch(cfg)?
            };
            assert_eq!(stream.clone_dtoh(&failures)?, [1]);
            assert_eq!(
                stream.clone_dtoh(&headers)?,
                [0.25f32.to_bits(), 0x80000000]
            );
            let mut raw = stream.alloc_zeros::<u16>(256)?;
            unsafe {
                stream
                    .launch_builder(&raw_copy)
                    .arg(&dense)
                    .arg(&headers)
                    .arg(&mut raw)
                    .launch(LaunchConfig {
                        block_dim: (256, 1, 1),
                        ..cfg
                    })?
            };
            assert_eq!(stream.clone_dtoh(&raw)?, values[256..]);
            let matrix = PreparedMatrix::Compact {
                codes: words,
                headers,
                raw,
                bits: 4,
            };
            for row in 0..2 {
                let result = gpu.embedding_row(&matrix, row, 256)?;
                for (value, &word) in result.iter().zip(&values[row * 256..(row + 1) * 256]) {
                    assert_eq!(value.to_bits(), u32::from(word) << 16);
                }
            }
            if !exceptional {
                let input: Vec<_> = (0..256).map(|i| (i as f32 - 121.) / 13.).collect();
                let mut output = [0.; 2];
                gpu.project_prepared(&matrix, &input, &mut output)?;
                for (r, w) in values.chunks_exact(256).enumerate() {
                    let mut sums = [0.0_f32; 8];
                    for (i, (&bits, &x)) in w.iter().zip(&input).enumerate() {
                        sums[i % 8] += f32::from_bits((bits as u32) << 16) * x;
                    }
                    assert_eq!(output[r].to_bits(), sums.iter().sum::<f32>().to_bits());
                }
            }
        }
        Ok(())
    }
}
