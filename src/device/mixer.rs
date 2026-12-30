//! Keep both Q8 projections, their low-rank activations and the four
//! ordered gates on one stream. Return just branch inputs and injections.
use super::*;

pub(crate) const IMAGE: &str = include_str!("../../kernels/mixer.ptx");
pub(super) const DELTA_TAPS: u32 = 465;
pub(super) const DELTA_GATE: u32 = 466;
const LOW: u32 = 460;
const STREAMS: u32 = 461;
pub(super) const EXPERT_PRODUCT: u32 = 464;

const HC_NORM: u32 = 467;
const HC_ADD: u32 = 468;
const WIDTH: usize = 8192;
const ROWS: usize = 128;

pub(crate) struct Residual<'a> {
    device: &'a Device,
    data: std::cell::RefCell<CudaSlice<f32>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Region<'a> {
    state: &'a Residual<'a>,
    offset: usize,
}

impl Residual<'_> {
    pub(crate) fn at(&self, row: usize) -> Region<'_> {
        Region {
            state: self,
            offset: row * WIDTH,
        }
    }

    pub(crate) fn finish(self, host: &mut [f32]) -> io::Result<()> {
        let x = self.data.into_inner();
        if host.len() != x.len() {
            return Err(error("incompatible residual readback"));
        }
        let d = self.device;
        d.stream.memcpy_dtoh(&x, host).map_err(error)?;
        d.stream.synchronize().map_err(error)?;
        d.memory.borrow_mut().stats.result_download_bytes += size_of_val(host) as u64;
        Ok(())
    }
}

impl Region<'_> {
    pub(crate) fn advance(self, rows: usize) -> Self {
        Self {
            offset: self.offset + rows * WIDTH,
            ..self
        }
    }

    pub(crate) fn add(self, branch: &[f32], inject: &[f32]) -> io::Result<()> {
        let d = self.state.device;
        let mut x = self.state.data.borrow_mut();
        let n = branch.len() / 2048;
        let end = self.offset + n * WIDTH;
        if !(1..=64).contains(&n)
            || branch.len() != n * 2048
            || inject.len() != n * 4
            || end > x.len()
        {
            return Err(error("incompatible residual injection"));
        }
        let mut m = d.memory.borrow_mut();
        let words = branch.len() + inject.len();
        if m.input.len() < words {
            m.input = d.stream.alloc_zeros(words).map_err(error)?;
        }
        d.stream.memcpy_htod(branch, &mut m.input).map_err(error)?;
        d.stream
            .memcpy_htod(inject, &mut m.input.slice_mut(branch.len()..words))
            .map_err(error)?;
        // SAFETY: eight 256-thread blocks own one branch row. The
        // stream reads the four gains after the branch and updates
        // disjoint coordinates within exactly n * WIDTH floats.
        unsafe {
            d.stream
                .launch_builder(&d.functions[&HC_ADD])
                .arg(&mut x.slice_mut(self.offset..end))
                .arg(&m.input)
                .arg(&(n as i32))
                .launch(LaunchConfig {
                    grid_dim: ((8 * n) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
        }
        .map_err(error)?;
        d.stream.synchronize().map_err(error)?;
        m.stats.launches += 1;
        m.stats.activation_upload_bytes += (words * 4) as u64;
        Ok(())
    }
}

impl Device {
    pub(crate) fn residual_storage(&self) -> usize {
        if self.functions.contains_key(&HC_NORM) {
            ROWS * WIDTH * 4
        } else {
            0
        }
    }

    pub(crate) fn begin_residual(&self, x: &[f32]) -> io::Result<Option<Residual<'_>>> {
        let mut mem = self.memory.borrow_mut();
        let bytes = (8192 * 260 + 256 * 8192) / 32 * 34;
        if x.is_empty()
            || !x.len().is_multiple_of(WIDTH)
            || size_of_val(x) > self.residual_storage()
            || !mem.cache.pinned_experts
            || !mem.cache.fits(bytes)
            || bytes > self.limit
        {
            return Ok(None);
        }
        let data = self.stream.clone_htod(x).map_err(error)?;
        mem.stats.activation_upload_bytes += size_of_val(x) as u64;
        Ok(Some(Residual {
            device: self,
            data: std::cell::RefCell::new(data),
        }))
    }

    pub(crate) fn enable_mixer(&mut self) -> io::Result<()> {
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(IMAGE))
            .map_err(error)?;
        let low = module.load_function("mixer_low").map_err(error)?;
        let streams = module.load_function("mixer_streams").map_err(error)?;
        let product = module.load_function("expert_product").map_err(error)?;
        self.functions.insert(
            DELTA_TAPS,
            module.load_function("delta_taps").map_err(error)?,
        );
        self.functions.insert(
            DELTA_GATE,
            module.load_function("delta_gate").map_err(error)?,
        );
        self.functions
            .insert(HC_NORM, module.load_function("hc_norm").map_err(error)?);
        self.functions
            .insert(HC_ADD, module.load_function("hc_add").map_err(error)?);
        self.functions.insert(LOW, low);
        self.functions.insert(STREAMS, streams);
        self.functions.insert(EXPERT_PRODUCT, product);
        Ok(())
    }

    pub(crate) fn mixer(
        &self,
        x: &[f32],
        down: ExpertBank<'_>,
        up: ExpertBank<'_>,
    ) -> io::Result<Option<(Vec<f32>, Vec<f32>)>> {
        self.mixer_grid(x, down, up, None)
    }

    pub(crate) fn mixer_grid(
        &self,
        x: &[f32],
        down: ExpertBank<'_>,
        up: ExpertBank<'_>,
        resident: Option<(Region<'_>, &[f32])>,
    ) -> io::Result<Option<(Vec<f32>, Vec<f32>)>> {
        let n = x.len() / 8192;
        if !self.functions.contains_key(&LOW)
            || !(1..=64).contains(&n)
            || x.len() != 8192 * n
            || down.width != 8192
            || !matches!(down.rows, 256 | 260)
            || (up.width, up.rows) != (256, 8192)
            || [&down, &up].iter().any(|b| {
                let bytes = match b.kind {
                    2 => 18,
                    8 => 34,
                    _ => return true,
                };
                b.stride != b.width / 32 * bytes || b.data.len() != b.stride * b.rows
            })
        {
            return Ok(None);
        }
        let mut mem = self.memory.borrow_mut();
        let m = &mut *mem;
        let banks = [&down, &up];
        let keys = banks.map(|b| (b.data.as_ptr() as usize, b.data.len()));
        let protected = HashSet::from(keys);
        // Smaller grants can run the projections one by one as before.
        if !m.cache.pinned_experts
            || !m.cache.fits(keys[0].1 + keys[1].1)
            || !m.cache.prepare(
                keys.into_iter(),
                false,
                &protected,
                self.limit,
                &mut m.stats,
            )?
        {
            return Ok(None);
        }
        let upload = keys
            .iter()
            .filter(|&&k| m.cache.get(k).is_none())
            .map(|k| k.1)
            .sum();
        self.make_upload_room(m, upload, &protected)?;
        for (b, key) in banks.into_iter().zip(keys) {
            if m.cache.get(key).is_none() {
                let data = self.stream.clone_htod(b.data).map_err(error)?;
                m.cache.admit(key, data, false, &mut m.stats);
            }
            m.cache.touch(key, m.stats.launches);
        }
        let answer = x.len() + n * 256;
        let end = answer + n * (2048 + down.rows - 256);
        if m.input.len() < end {
            m.input = self.stream.alloc_zeros(end).map_err(error)?;
        }
        if m.output.len() < x.len() {
            m.output = self.stream.alloc_zeros(x.len()).map_err(error)?;
        }
        m.stats.workspace_bytes = (m.input.len() + m.output.len()) * 4 + 8 * m.pointers.len();
        if let Some((region, gain)) = resident {
            let values = region.state.data.borrow();
            let end = region.offset + x.len();
            if !std::ptr::eq(self, region.state.device) || gain.len() != WIDTH || end > values.len()
            {
                return Err(error("incompatible mixer stream"));
            }
            // Output scratch holds only the 8192 gain values here. The
            // projection that reuses it follows normalization in stream order.
            self.stream
                .memcpy_htod(gain, &mut m.output)
                .map_err(error)?;
            // SAFETY: one 256-thread block per 2048-float stream. Gain
            // and residual slices are bounded and all n inputs are written.
            unsafe {
                self.stream
                    .launch_builder(&self.functions[&HC_NORM])
                    .arg(&mut m.input)
                    .arg(&values.slice(region.offset..end))
                    .arg(&m.output)
                    .launch(LaunchConfig {
                        grid_dim: ((4 * n) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(error)?;
            m.stats.launches += 1;
            m.stats.activation_upload_bytes += size_of_val(gain) as u64;
            m.stats.device_residual_rows += n as u64;
        } else {
            self.stream.memcpy_htod(x, &mut m.input).map_err(error)?;
            m.stats.activation_upload_bytes += size_of_val(x) as u64;
        }
        self.time_start()?;
        self.launch_projection(m, &down, n, 0, 0, None)?;
        // SAFETY: the down panel has n*rows values. 256 rank values per row
        // precede compact outputs and optional four injection values.
        unsafe {
            self.stream
                .launch_builder(&self.functions[&LOW])
                .arg(&mut m.input)
                .arg(&m.output)
                .arg(&(n as i32))
                .arg(&(down.rows as i32))
                .launch(LaunchConfig::for_num_elems((n * down.rows) as u32))
        }
        .map_err(error)?;
        self.launch_projection(m, &up, n, x.len(), 0, None)?;
        // SAFETY: each of n*2048 coordinates reads its four streams and
        // stores one value beyond the last live low rank. X stays intact.
        unsafe {
            self.stream
                .launch_builder(&self.functions[&STREAMS])
                .arg(&mut m.input)
                .arg(&m.output)
                .arg(&(n as i32))
                .launch(LaunchConfig::for_num_elems((n * 2048) as u32))
        }
        .map_err(error)?;
        self.time_end()?;
        let mut input = self
            .stream
            .clone_dtoh(&m.input.slice(answer..end))
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        m.stats.result_download_bytes += (input.len() * 4) as u64;
        m.stats.launches += 2;
        m.stats.device_mixer_rows += n as u64;
        let inject = input.split_off(n * 2048);
        Ok(Some((input, inject)))
    }
}

#[test]
fn ordered_gates_keep_heads_tails_and_small_grants() -> io::Result<()> {
    if !Device::available() {
        return Ok(());
    }
    let mut gpu = Device::new(0, 12 << 20)?;
    gpu.pin_native_experts(12 << 20);
    gpu.enable_q8_tiles()?;
    gpu.enable_mixer()?;
    let mut state = 781u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state
    };
    let mut weights = vec![0u8; (8192 * 260 + 256 * 8192) / 32 * 34];
    for block in weights.chunks_exact_mut(34) {
        // Vary scales, signs and coefficients while keeping output finite.
        let scale = 0x0900 | (random() as u16 & 0x83ff);
        block[..2].copy_from_slice(&scale.to_le_bytes());
        for byte in &mut block[2..] {
            *byte = (random() >> 24) as u8;
        }
    }
    let (a, b) = weights.split_at(8192 * 260 / 32 * 34);
    let down = |rows| ExpertBank {
        kind: 8,
        data: &a[..rows * 8192 / 32 * 34],
        stride: 8192 / 32 * 34,
        width: 8192,
        rows,
    };
    let up = || ExpertBank {
        kind: 8,
        data: b,
        stride: 256 / 32 * 34,
        width: 256,
        rows: 8192,
    };
    let xs: Vec<_> = (0..64 * 8192)
        .map(|_| random() as i32 as f32 * 1e-9)
        .collect();
    for (n, rows) in [(1, 260), (9, 260), (64, 260), (8, 256), (1, 256)] {
        let x = &xs[..n * 8192];
        let proj = |w: ExpertBank<'_>, input: &[f32]| -> io::Result<Vec<f32>> {
            let mut out = vec![0.; n * w.rows];
            assert!(gpu.project(w.kind, w.data, w.width, w.stride, false, input, &mut out)?);
            Ok(out)
        };
        let raw = proj(down(rows), x)?;
        let mut activated = Vec::new();
        let mut injection = Vec::new();
        for token in raw.chunks_exact(rows) {
            for &v in &token[..256] {
                let v = v * 0.25;
                activated.push(v * crate::activation::sigmoid(v));
            }
            for &v in &token[256..] {
                injection.push(2. * crate::activation::sigmoid(v * 0.25));
            }
        }
        let gates = proj(up(), &activated)?;
        let before = gpu.stats();
        let (input, got) = gpu.mixer(x, down(rows), up())?.unwrap();
        let after = gpu.stats();
        assert_eq!(
            after.activation_upload_bytes - before.activation_upload_bytes,
            (x.len() * 4) as u64
        );
        assert_eq!(
            after.result_download_bytes - before.result_download_bytes,
            ((input.len() + got.len()) * 4) as u64
        );
        assert_eq!(got, injection);
        assert_eq!(input.len(), n * 2048);
        for (i, value) in input.iter().enumerate() {
            let k = (i / 2048) * 8192 + i % 2048;
            let mut y = 0.0f32;
            for s in 0..4 {
                let p = k + s * 2048;
                y += x[p] * crate::activation::sigmoid(gates[p]);
            }
            assert_eq!(
                value.to_bits(),
                (0.25 * y).to_bits(),
                "rows {rows}, n {n}, i {i}"
            );
        }
    }
    let mut host: Vec<_> = xs.iter().copied().chain(xs.iter().rev().copied()).collect();
    let grid = gpu.begin_residual(&host)?.unwrap();
    for (offset, n) in [(64, 64), (0, 64), (0, 32), (96, 32), (32, 32), (64, 32)] {
        let region = grid.at(offset);
        let current = &mut host[offset * WIDTH..(offset + n) * WIDTH];
        let gain: Vec<_> = (0..WIDTH)
            .map(|_| (random() as i32 as f32) * 5e-10)
            .collect();
        let mut normed = current.to_vec();
        for (i, row) in normed.chunks_exact_mut(2048).enumerate() {
            let mut sums = [0f32; 8];
            for (j, v) in row.iter().enumerate() {
                sums[j % 8] += v * v;
            }
            let inv = 1. / (sums.iter().sum::<f32>() / 2048. + 1e-6).sqrt();
            for (j, v) in row.iter_mut().enumerate() {
                *v = *v * inv * gain[(i % 4) * 2048 + j];
            }
        }
        let (expected, inject) = gpu.mixer(&normed, down(260), up())?.unwrap();
        // Only the host slice's extent may affect the resident path.
        let stale = vec![f32::NAN; current.len()];
        let (input, actual) = gpu
            .mixer_grid(&stale, down(260), up(), Some((region, &gain)))?
            .unwrap();
        assert!(
            input
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(
            actual
                .iter()
                .zip(&inject)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        region.add(&input, &actual)?;
        for (i, row) in current.chunks_exact_mut(2048).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += inject[i] * expected[(i / 4) * 2048 + j];
            }
        }
    }
    let mut result = vec![0.; host.len()];
    grid.finish(&mut result)?;
    assert!(
        result
            .iter()
            .zip(host)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(gpu.stats().device_residual_rows, 256);
    gpu.resize_weight_cache(3 << 20);
    assert!(gpu.begin_residual(&xs)?.is_none());
    let before = gpu.stats();
    assert!(gpu.mixer(&xs[..8192], down(260), up())?.is_none());
    let after = gpu.stats();
    assert_eq!(after.launches, before.launches);
    assert_eq!(after.evictions, before.evictions);
    Ok(())
}
