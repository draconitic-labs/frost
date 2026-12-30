//! Optional CUDA mirror of completed QSA index blocks. The host owns the
//! canonical keys. The current (causal) suffix never enters a cached block.
use super::*;

pub(crate) const IMAGE: &str = include_str!("../../kernels/pool.ptx");
const SCORE: u32 = 462;
const KEEP: u32 = 463;
pub(crate) const BLOCK: usize = 2048;
const KEYS: usize = BLOCK / 4;
const WORDS: usize = KEYS * 128;
const SEGMENT: usize = 65536;
const MINIMUM: usize = 16384;
const LIMIT: usize = 1048576;

pub(crate) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("DRACONITIC_QSA_INDEX").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

pub(crate) fn budget(n: usize) -> usize {
    if n >= MINIMUM && enabled() {
        n / BLOCK * WORDS * 4
    } else {
        0
    }
}

// One score segment, possible replacement, candidate list and addresses.
// Host peak covers the temporary transposed block and segment winners.
pub(crate) fn scratch() -> usize {
    if enabled() { 9 << 20 } else { 0 }
}

impl Device {
    pub(crate) fn enable_pool_index(&mut self) -> io::Result<()> {
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(IMAGE))
            .map_err(error)?;
        self.functions
            .insert(SCORE, module.load_function("group_scores").map_err(error)?);
        self.functions
            .insert(KEEP, module.load_function("group_keep").map_err(error)?);
        Ok(())
    }
}

#[derive(Clone, Default)]
pub(crate) struct PoolIndex(Vec<Arc<CudaSlice<f32>>>);

impl PoolIndex {
    pub(crate) fn usable(&self, gpu: &Device, prior: usize) -> bool {
        prior >= MINIMUM && gpu.functions.contains_key(&SCORE)
    }
    pub(super) fn truncate(&mut self, positions: usize) {
        self.0.truncate(if positions < MINIMUM {
            0
        } else {
            positions / BLOCK
        });
    }
    pub(super) fn bytes(&self) -> usize {
        self.0.len() * WORDS * 4
    }
    pub(super) fn shared_bytes(&self, n: usize, seen: &mut HashSet<usize>) -> usize {
        self.0
            .iter()
            .take(n / BLOCK)
            .filter(|a| !seen.insert(Arc::as_ptr(a) as usize))
            .count()
            * WORDS
            * 4
    }

    /// Return the best 512 distinct pairs per full or partial segment. The
    /// caller merges them and scores the remaining causal tail on the host.
    pub(crate) fn rank(
        &mut self,
        gpu: &Device,
        prior: usize,
        iq: &[f32],
        mut transpose: impl FnMut(usize, &mut [f32]),
        mut accept: impl FnMut(usize, usize, f32),
    ) -> io::Result<Option<usize>> {
        if !self.usable(gpu, prior) {
            return Ok(None);
        }
        let queries = iq.len() / 512;
        let stream = &gpu.stream;
        if prior > LIMIT
            || !(1..=16).contains(&queries)
            || iq.len() != queries * 512
            || self
                .0
                .first()
                .is_some_and(|chunk| !Arc::ptr_eq(chunk.stream(), stream))
        {
            return Err(error("invalid pooled index size or owner"));
        }
        self.truncate(prior);
        let chunks = prior / BLOCK;
        let mut memory = gpu.memory.borrow_mut();
        let m = &mut *memory;
        if self.0.len() < chunks {
            let mut scratch = vec![0f32; WORDS];
            for offset in self.0.len()..chunks {
                transpose(offset, &mut scratch);
                self.0
                    .push(Arc::new(stream.clone_htod(&scratch).map_err(error)?));
                m.stats.pool_upload_bytes += (WORDS * 4) as u64;
                m.stats.activation_upload_bytes += (WORDS * 4) as u64;
            }
        }
        let groups = chunks * KEYS;
        let segments = groups.div_ceil(SEGMENT);
        // A short batch fits in one pass. Score all keys contiguously and
        // let independent blocks rank equal stripes of each query's row.
        // 1, 2 or 4 divides KEYS exactly, including a partial final segment.
        let stripes = segments.next_power_of_two();
        let stripes = if queries * stripes <= 16 { stripes } else { 1 };
        let span = SEGMENT * stripes;
        let passes = groups.div_ceil(span);
        let lists = queries * stripes;
        let output = lists * 512 * passes;
        // Same maximum score scratch (16 x SEGMENT) as the full panel.
        if m.input.len() < iq.len() {
            m.input = stream.alloc_zeros(iq.len()).map_err(error)?;
        }
        if m.output.len() < span * queries {
            m.output = stream.alloc_zeros(span * queries).map_err(error)?;
        }
        if m.pointers.len() < chunks + output {
            m.pointers = stream
                .alloc_zeros(LIMIT / BLOCK + 512 * 16 * 4)
                .map_err(error)?;
        }
        m.stats.workspace_bytes = (m.input.len() + m.output.len()) * 4 + m.pointers.len() * 8;
        let leases: Vec<_> = self
            .0
            .iter()
            .map(|chunk| chunk.device_ptr(stream))
            .collect();
        let addresses: Vec<_> = leases.iter().map(|lease| lease.0).collect();
        stream
            .memcpy_htod(&addresses, &mut m.pointers)
            .map_err(error)?;
        stream.memcpy_htod(iq, &mut m.input).map_err(error)?;
        for pass in 0..passes {
            let first = pass * span;
            let count = (groups - first).min(span);
            let dst = chunks + pass * lists * 512;
            let score = LaunchConfig {
                grid_dim: ((count / 128) as u32, queries.div_ceil(4) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let keep = LaunchConfig {
                grid_dim: (lists as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the immutable pointer leases last through synchronization.
            // Score reads complete chunks. Each stripe has 512..=65536
            // groups. Keep writes at most 512 words per query and stripe.
            unsafe {
                stream
                    .launch_builder(&gpu.functions[&SCORE])
                    .arg(&m.pointers.slice(first / KEYS..chunks))
                    .arg(&m.input)
                    .arg(&mut m.output)
                    .arg(&(count as i32))
                    .arg(&(queries as i32))
                    .launch(score)
            }
            .map_err(error)?;
            unsafe {
                stream
                    .launch_builder(&gpu.functions[&KEEP])
                    .arg(&m.output)
                    .arg(&mut m.pointers.slice_mut(dst..dst + lists * 512))
                    .arg(&((count / stripes) as i32))
                    .launch(keep)
            }
            .map_err(error)?;
        }
        let words = stream
            .clone_dtoh(&m.pointers.slice(chunks..chunks + output))
            .map_err(error)?;
        stream.synchronize().map_err(error)?;
        m.stats.pool_queries += queries as u64;
        m.stats.pool_groups += (groups * queries) as u64;
        m.stats.indexed_launches += (2 * passes) as u64;
        m.stats.activation_upload_bytes += (chunks * 8 + iq.len() * 4) as u64;
        m.stats.result_download_bytes += (output * 8) as u64;
        // A nonfinite sentinel forces a full CPU retry before any accepted
        // pairs can escape. Ordinary ranks use a 16-bit inverse source ID.
        if words.iter().any(|&key| key >= (0x7f800000u64 << 16)) {
            m.stats.pool_retries += 1;
            return Ok(None);
        }
        for (batch, keys) in words.chunks_exact(512).enumerate() {
            let (query, offset) = if stripes == 1 {
                (batch % queries, batch / queries * SEGMENT)
            } else {
                (batch / stripes, batch % stripes * (groups / stripes))
            };
            for &key in keys {
                let id = offset + usize::from(!(key as u16));
                if id >= groups {
                    return Err(error("invalid pooled key rank"));
                }
                accept(query, id, f32::from_bits((key >> 16) as u32));
            }
        }
        Ok(Some(chunks * BLOCK))
    }
}
