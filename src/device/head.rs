//! Exact progressive Q8 head for a single full-support categorical draw.
use super::*;
use crate::greedy::{GumbelChoice, GumbelDraw};
use crate::pack::quant;
use std::cell::OnceCell;

pub(super) fn register(
    ctx: &Arc<CudaContext>,
    functions: &mut HashMap<u32, CudaFunction>,
) -> io::Result<()> {
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../../kernels/head.ptx")))
        .map_err(error)?;
    for (id, name) in [
        (350, "head_limits"),
        (351, "head_survivors"),
        (352, "head_refine"),
    ] {
        functions.insert(id, module.load_function(name).map_err(error)?);
    }
    Ok(())
}

// Scheduling prior in equivalent device bytes, never a correctness argument.
// Charge whole 128-byte lines (including possible row misalignment), 1/16
// extra for the second FMA chain, 32 B/ID for bookkeeping, 32 device bytes
// per host byte of FP64 noise/results in either direction, and 2 MiB fixed
// dispatch overhead. Price irregular rereads at twice a full aligned row.
fn refinement_limit(blocks: usize, rows: usize) -> usize {
    let stride = blocks * 34;
    let pad = if stride.is_multiple_of(128) { 0 } else { 127 };
    let coarse = (blocks * 26 + pad).next_multiple_of(128);
    let screen = coarse + stride.div_ceil(16) + 32 + 8 * 32;
    let margin = stride.saturating_sub(screen) * rows;
    let per_finalist = 2 * (stride + pad).next_multiple_of(128) + 2 * 8 * 32;
    margin.saturating_sub((2 << 20) + 1) / per_finalist
}

impl Device {
    /// None requests the ordinary Q8 projection followed by draw.from_scores.
    /// Cold, wide, processed or masked scores belong on the direct path.
    pub(crate) fn progressive_q8(
        &self,
        data: &[u8],
        x: &[f32],
        scales: &OnceCell<Vec<f32>>,
        draw: GumbelDraw,
    ) -> io::Result<Option<GumbelChoice>> {
        let blocks = x.len() / 32;
        let stride = blocks * 34;
        if blocks == 0
            || !x.len().is_multiple_of(32)
            || data.is_empty()
            || !data.len().is_multiple_of(stride)
            || x.len() > i32::MAX as usize
            || stride > i32::MAX as usize
            || data.len() / stride > i32::MAX as usize / 2
        {
            return Err(error("invalid progressive Q8 head geometry"));
        }
        let rows = data.len() / stride;
        let key = (data.as_ptr() as usize, data.len());
        let cap = refinement_limit(blocks, rows);
        let mut memory = self.memory.borrow_mut();
        let m = &mut *memory;
        if cap == 0
            || m.cache.get(key).is_none()
            || quant::expected_survivors(
                scales.get_or_init(|| quant::max_scales(data, stride)),
                x,
                draw.temperature(),
                rows,
            ) > cap as f64
        {
            m.stats.head_skips += 1;
            return Ok(None);
        }
        m.cache.touch(key, m.stats.launches);
        // Use the reference Philox and host log implementation once. Neither
        // compacted rank nor GPU math libraries can change a token's noise.
        let mut noise = vec![0.; rows];
        draw.noise(0, &mut noise);
        let mut words = vec![0u64; 3 + cap];
        words.extend(noise.iter().map(|g| g.to_bits()));
        if m.pointers.len() < words.len() {
            m.pointers = self.stream.alloc_zeros(words.len()).map_err(error)?;
        }
        if m.input.len() < x.len() {
            m.input = self.stream.alloc_zeros(x.len()).map_err(error)?;
        }
        self.stream.memcpy_htod(x, &mut m.input).map_err(error)?;
        self.stream
            .memcpy_htod(&words, &mut m.pointers)
            .map_err(error)?;
        let cfg = |count: usize, per_block: usize| LaunchConfig {
            grid_dim: (count.div_ceil(per_block) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let w = m.cache.get(key).unwrap();
        let b = blocks as i32;
        let n = rows as i32;
        let limit = cap as i32;
        let t = draw.temperature();
        self.time_start()?;
        // The single stream orders threshold, compaction and refinement.
        // Geometry above bounds all row reads. The counter may exceed cap
        // but only the first cap IDs are written and overflow disables refine.
        unsafe {
            self.stream
                .launch_builder(&self.functions[&350])
                .arg(w)
                .arg(&m.input)
                .arg(&mut m.pointers)
                .arg(&b)
                .arg(&n)
                .arg(&limit)
                .arg(&t)
                .launch(cfg(rows, 4))
                .map_err(error)?;
            self.stream
                .launch_builder(&self.functions[&351])
                .arg(&mut m.pointers)
                .arg(&n)
                .arg(&limit)
                .launch(cfg(rows, 128))
                .map_err(error)?;
            self.stream
                .launch_builder(&self.functions[&352])
                .arg(w)
                .arg(&m.input)
                .arg(&mut m.pointers)
                .arg(&b)
                .arg(&limit)
                .launch(cfg(cap, 4))
                .map_err(error)?;
        }
        self.time_end()?;
        m.stats.activation_upload_bytes += (words.len() * 8 + x.len() * 4) as u64;
        words.truncate(3 + cap);
        self.stream
            .memcpy_dtoh(&m.pointers.slice(..words.len()), &mut words)
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        m.stats.result_download_bytes += (words.len() * 8) as u64;
        m.stats.launches += 3;
        m.stats.head_screens += 1;
        m.stats.projected_weight_bytes += (blocks * 26 * rows) as u64;
        let count = words[2] as usize;
        if words[1] != 0 || !(1..=cap).contains(&count) {
            m.stats.head_rescans += 1;
            return Ok(None);
        }
        m.stats.head_refined_rows += count as u64;
        m.stats.projected_weight_bytes += (stride * count) as u64;
        let mut best = GumbelChoice {
            row: usize::MAX,
            score: 0.,
            perturbed: f64::NEG_INFINITY,
            exact_rows: count,
        };
        for &word in &words[3..3 + count] {
            let row = word as u32 as usize;
            let score = f32::from_bits((word >> 32) as u32);
            if row >= rows || !score.is_finite() {
                m.stats.head_rescans += 1;
                return Ok(None);
            }
            let key = draw.key(score as f64, noise[row]);
            if key > best.perturbed || (key == best.perturbed && row < best.row) {
                best.row = row;
                best.score = score;
                best.perturbed = key;
            }
        }
        Ok(Some(best))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    const D: usize = 4096;
    const N: usize = 5003; // incomplete warp group and compacting block
    const STRIDE: usize = D / 32 * 34;

    #[test]
    fn gate_prices_whole_lines_and_contracts_at_low_temperature() {
        assert_eq!(refinement_limit(1, 151936), 0);
        assert_eq!(refinement_limit(128, 256), 0);
        let cap = refinement_limit(128, 151936);
        assert!(cap > 0 && cap * 34 < 8 * 151936);
        let x = [1.; D];
        let scales = [0.0001; D / 32];
        for t in [0., f64::MIN_POSITIVE, 0.01] {
            assert!(quant::expected_survivors(&scales, &x, t, 151936) > cap as f64);
        }
        assert!(quant::expected_survivors(&scales, &x, 1., 151936) < cap as f64);
    }

    fn direct(gpu: &Device, data: &[u8], x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.; N];
        assert!(
            gpu.project_compact(quant::Q8, data, D, STRIDE, 1., x, &mut out)
                .unwrap()
        );
        out
    }

    fn same(a: GumbelChoice, b: GumbelChoice) {
        assert_eq!(a.row, b.row);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
        assert_eq!(a.perturbed.to_bits(), b.perturbed.to_bits());
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn cuda_resident_screen_matches_full_q8_and_fixed_noise() {
        let gpu = Device::new(0, 32 << 20).unwrap();
        let mut data = vec![0u8; N * STRIDE];
        let mut seed = 117u32;
        for (id, row) in data.chunks_exact_mut(STRIDE).enumerate() {
            for v in row.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 24) as u8;
            }
            for (b, block) in row[..D / 32 * 26].chunks_exact_mut(26).enumerate() {
                let d = if b == 0 {
                    f16::from_bits(1)
                } else {
                    f16::from_f32(0.0001)
                };
                block[..2].copy_from_slice(&d.to_le_bytes());
            }
            if id == 0 {
                row[2] = 32;
                row[D / 32 * 26] = 0;
            } // signed -128
        }
        let mut x: Vec<_> = (0..D).map(|i| (i % 71) as f32 / 36. - 1.).collect();
        x[0] = f32::from_bits(1);
        x[1] = -0.;
        let scales = OnceCell::new();
        let cold = GumbelDraw::new(7771, 57, 0.9).unwrap();
        assert!(
            gpu.progressive_q8(&data, &x, &scales, cold)
                .unwrap()
                .is_none()
        );
        assert!(scales.get().is_none());
        let full = direct(&gpu, &data, &x);
        let mut refined = 0;
        for (step, t) in [0.9, 1., 1.01, 3., f64::MAX].into_iter().enumerate() {
            let draw = GumbelDraw::new(7771, 57 + step as u64, t).unwrap();
            let got = gpu
                .progressive_q8(&data, &x, &scales, draw)
                .unwrap()
                .unwrap();
            same(got, draw.from_scores(&full).unwrap());
            let (id, n) = quant::progressive(&data, &x, draw).unwrap();
            assert_eq!((got.row, got.exact_rows), (id as usize, n));
            refined += n;
        }
        let stats = gpu.stats();
        assert_eq!(stats.head_skips, 1);
        assert_eq!(stats.head_screens, 5);
        assert_eq!(stats.head_rescans, 0);
        assert_eq!(stats.head_refined_rows, refined as u64);
        assert_eq!(
            stats.projected_weight_bytes,
            (data.len() + 5 * N * 26 * (D / 32) + refined * STRIDE) as u64
        );
        x[42] = f32::NAN;
        assert!(
            gpu.progressive_q8(&data, &x, &scales, cold)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn cuda_earliest_tie_and_overflow_fallback() {
        let gpu = Device::new(0, 32 << 20).unwrap();
        let mut data = vec![0u8; N * STRIDE];
        for (id, row) in data.chunks_exact_mut(STRIDE).enumerate() {
            row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            if id == 1 || id == N - 1 {
                row[2] = 31;
                row[D / 32 * 26] = 3;
            }
            if id == N - 1 {
                row[D / 32 * 26] |= 1 << 4; // coefficient 2 is +1
                row[4] = 128; // coefficient 3 is -128
            }
        }
        let mut x = vec![0.; D];
        x[0] = 1.;
        let draw = GumbelDraw::new(0, 1, f64::MIN_POSITIVE).unwrap();
        let logits = direct(&gpu, &data, &x);
        assert!(
            gpu.progressive_q8(&data, &x, &OnceCell::new(), draw)
                .unwrap()
                .is_none()
        );
        // Deliberately underestimate the width. This can affect the chosen
        // schedule only. Ties must survive compaction even in reverse order.
        let optimistic = OnceCell::from(vec![0.; D / 32]);
        let winner = gpu
            .progressive_q8(&data, &x, &optimistic, draw)
            .unwrap()
            .unwrap();
        same(winner, draw.from_scores(&logits).unwrap());
        assert_eq!((winner.row, winner.exact_rows), (1, 2));
        for (i, v, value) in [(2, 2f32.powi(-17), 127f32.next_up()), (3, -1., 128.)] {
            if i == 3 {
                x.fill(0.);
            }
            x[i] = v;
            let logits = direct(&gpu, &data, &x);
            let result = gpu
                .progressive_q8(&data, &x, &optimistic, draw)
                .unwrap()
                .unwrap();
            same(result, draw.from_scores(&logits).unwrap());
            assert_eq!((result.row, result.score), (N - 1, value));
        }
        x.fill(0.);
        x[1] = 1.;
        let logits = direct(&gpu, &data, &x);
        assert!(
            gpu.progressive_q8(&data, &x, &optimistic, draw)
                .unwrap()
                .is_none()
        );
        same(
            draw.from_scores(&direct(&gpu, &data, &x)).unwrap(),
            draw.from_scores(&logits).unwrap(),
        );
        assert_eq!(gpu.stats().head_rescans, 1);
        // Unread low digits could overflow, even though the actual zero
        // coefficient yields finite logits. Never let an endpoint decide here.
        x[1] = f32::MAX;
        assert!(
            gpu.progressive_q8(&data, &x, &optimistic, draw)
                .unwrap()
                .is_none()
        );
        assert!(direct(&gpu, &data, &x).iter().all(|&v| v == 0.));
        assert_eq!(gpu.stats().head_rescans, 2);
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn cuda_unsupported_scales_request_the_reference() {
        let gpu = Device::new(0, 32 << 20).unwrap();
        let mut data = vec![0u8; N * STRIDE];
        data[(N - 1) * STRIDE..][..2].copy_from_slice(&f16::NAN.to_le_bytes());
        let x = vec![1.; D];
        let draw = GumbelDraw::new(91, 5, 1.).unwrap();
        let scores = direct(&gpu, &data, &x);
        assert!(
            gpu.progressive_q8(&data, &x, &OnceCell::new(), draw)
                .unwrap()
                .is_none()
        );
        assert_eq!(gpu.stats().head_rescans, 1);
        assert!(draw.from_scores(&scores).is_err());
    }
}
