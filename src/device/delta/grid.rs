//! The ordinary native solver can consume its prepared rows in place.
//! Prompt grids and narrow decode panels share the same scratch layout. Keep the
//! scalar decay function on the host along with the three rolling taps.
use super::*;
use crate::delta::{
    Activation, VALUE,
    native::{GRID, Native, ROW},
};
use crate::device::mixer::{DELTA_GATE, DELTA_TAPS};

const WIDTH: usize = 2048;
const LANES: usize = 128;
const CHANNELS: usize = 8192;
const GATES: usize = 64;
const STRIDE: usize = CHANNELS + VALUE;
const PROJECTED: usize = GRID * (STRIDE + GATES);
const COEFFICIENTS: usize = GRID * (ROW + VALUE);
const FLAG: usize = COEFFICIENTS + LANES;
const AUX: usize = 7 * CHANNELS + GRID * GATES;
const _: () = assert!(GRID == 64 && ROW == CHANNELS + GATES && VALUE == 4096);

pub(crate) struct Grid<'a> {
    pub banks: [ExpertBank<'a>; 3],
    pub activation: &'a Activation,
    pub frames: &'a mut [f32],
    pub position: u64,
    pub save_raw: Option<&'a mut Vec<f32>>,
    pub input: &'a [f32],
    pub output: &'a mut [f32],
}

impl Device {
    pub(crate) fn delta_grid(&self, state: &mut Native, grid: Grid<'_>) -> io::Result<bool> {
        let Grid {
            banks,
            activation,
            frames,
            position,
            save_raw,
            input,
            output,
        } = grid;
        let n = input.len() / WIDTH;
        let ring = position as usize % 3;
        let (merge, start, capacity) = state.geometry(position, n);
        if !self.functions.contains_key(&DELTA_TAPS)
            || !self.functions.contains_key(&PRODUCTS)
            || !(n == GRID || (1..=5).contains(&n))
            || start + n > capacity
            || input.len() != n * WIDTH
            || output.len() != n * WIDTH
            || frames.len() != 3 * CHANNELS
            || activation.gain.len() != LANES
            || activation.conv.iter().any(|w| w.len() != CHANNELS)
        {
            return Ok(false);
        }
        let stream = &self.stream;
        let mut memory = self.memory.borrow_mut();
        let m = &mut *memory;
        let shapes = [(WIDTH, STRIDE), (WIDTH, GATES), (VALUE, WIDTH)];
        if !m.cache.pinned_experts
            || banks.iter().zip(shapes).any(|(b, shape)| {
                (b.width, b.rows) != shape
                    || !matches!(b.kind, 0 | 1 | 8 | 12 | 13 | 14 | 23 | 30)
                    || b.data.len() != b.rows * b.stride
                    || m.cache
                        .get((b.data.as_ptr() as usize, b.data.len()))
                        .is_none()
            })
        {
            return Ok(false);
        }
        // Reuse the normal projection buffers. No weight is admitted or
        // evicted while the input, solver and output projections are live.
        if m.input.len() <= FLAG {
            m.input = stream.alloc_zeros(FLAG + 1).map_err(error)?;
        }
        if m.output.len() < PROJECTED + AUX {
            m.output = stream.alloc_zeros(PROJECTED + AUX).map_err(error)?;
        }
        stream.memcpy_htod(input, &mut m.input).map_err(error)?;
        self.time_start()?;
        for (b, at) in banks.iter().take(2).zip([0, n * STRIDE]) {
            m.cache
                .touch((b.data.as_ptr() as usize, b.data.len()), m.stats.launches);
            self.launch_projection(m, b, n, 0, at, None)?;
        }
        self.time_end()?;
        // A private panel needs all raw frames for an arbitrary accepted cut.
        // Direct reads need only the last three. The arena keeps fixed slots
        // for the taps and Z, independent of the current launch width.
        let first = if save_raw.is_some() {
            0
        } else {
            n.saturating_sub(3)
        };
        let tail = stream
            .clone_dtoh(&m.output.slice(first * STRIDE..n * (STRIDE + GATES)))
            .map_err(error)?;
        stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        let ba = &tail[(n - first) * STRIDE..];
        if ba.iter().any(|x| !x.is_finite()) {
            return Err(error("nonfinite native DeltaNet projection"));
        }
        let mut aux = Vec::with_capacity(AUX);
        aux.extend_from_slice(&frames[ring * CHANNELS..]);
        aux.extend_from_slice(&frames[..ring * CHANNELS]);
        for tap in &activation.conv {
            aux.extend_from_slice(tap);
        }
        aux.resize(7 * CHANNELS + n * GATES, 0.);
        let gates = &mut aux[7 * CHANNELS..];
        crate::activation_rows(gates, GATES, |i, row| {
            activation.gates(&ba[i * GATES..][..GATES], row)
        });
        if gates.iter().any(|x| !(0. ..=1.).contains(x)) {
            return Err(error("invalid native DeltaNet gates"));
        }
        let mut coefficients = [0.; LANES + 1];
        coefficients[..LANES].copy_from_slice(&activation.gain);
        stream
            .memcpy_htod(
                &aux,
                &mut m.output.slice_mut(PROJECTED..PROJECTED + aux.len()),
            )
            .map_err(error)?;
        stream
            .memcpy_htod(&coefficients, &mut m.input.slice_mut(COEFFICIENTS..=FLAG))
            .map_err(error)?;
        let cfg = LaunchConfig {
            grid_dim: (8, n as u32, 1),
            block_dim: (LANES as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: 8 blocks of 8 heads cover one 8192-lane row. Its
        // 4096 Z lanes and the status word follow the prepared rows.
        unsafe {
            stream
                .launch_builder(&self.functions[&DELTA_TAPS])
                .arg(&mut m.input)
                .arg(&m.output)
                .launch(cfg)
        }
        .map_err(error)?;
        m.stats.activation_upload_bytes +=
            ((input.len() + aux.len() + coefficients.len()) * 4) as u64;
        m.stats.attention_input_saved_bytes += (input.len() * 4) as u64;
        m.stats.result_download_bytes += (tail.len() * 4) as u64;
        drop(memory);

        // The middle kernel can report a nonfinite innovation through
        // its output. Do not publish journals or frames until checked.
        let mut staged = state.clone();
        self.solve_delta(&mut staged, merge, capacity, Transfer::ResidentGrid(n))?;
        let mut memory = self.memory.borrow_mut();
        let m = &mut *memory;
        // SAFETY: exactly n * VALUE readout lanes. The norm gains,
        // Z and validation word never alias the new projection input.
        unsafe {
            stream
                .launch_builder(&self.functions[&DELTA_GATE])
                .arg(&mut m.input)
                .arg(&m.output)
                .launch(LaunchConfig {
                    grid_dim: ((n * 4) as u32, 1, 1),
                    ..cfg
                })
        }
        .map_err(error)?;
        let out = &banks[2];
        m.cache.touch(
            (out.data.as_ptr() as usize, out.data.len()),
            m.stats.launches,
        );
        self.time_start()?;
        self.launch_projection(m, out, n, 0, 0, None)?;
        self.time_end()?;
        let mut flag = [0f32];
        stream
            .memcpy_dtoh(&m.input.slice(FLAG..=FLAG), &mut flag)
            .map_err(error)?;
        stream
            .memcpy_dtoh(&m.output.slice(..output.len()), output)
            .map_err(error)?;
        stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        m.stats.result_download_bytes += ((1 + output.len()) * 4) as u64;
        m.stats.launches += 2;
        if flag[0].to_bits() != 0 || output.iter().any(|v| !v.is_finite()) {
            return Err(error("nonfinite native DeltaNet grid"));
        }
        let mut saved = save_raw;
        for (i, row) in tail.chunks_exact(STRIDE).enumerate() {
            let index = i + first;
            if index + 3 < n {
                if let Some(v) = &mut saved {
                    v.extend_from_slice(&row[..CHANNELS]);
                }
            } else {
                let offset = (ring + index) % 3 * CHANNELS;
                frames[offset..offset + CHANNELS].copy_from_slice(&row[..CHANNELS]);
            }
        }
        staged.commit_solve(position, merge, start, n);
        *state = staged;
        m.stats.device_delta_rows += n as u64;
        Ok(true)
    }
}
