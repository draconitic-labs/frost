//! Qwen4-35B-A3B Gated DeltaNet in the checkpoint's physical head order.
//! Input is the 2,048-wide attention HC mixture. Output is the 2,048-wide SSM projection.
//! Each record holds 32 decays, 2,048 normalized key lanes and 4,096 innovations.
//! Legacy replays a short from-zero journal. Native programs preserve the last
//! scheduled base, exact open innovations and the prompt/decode merge history.
pub(crate) mod native;
pub use native::{DeltaProgram, DeltaWindow};

use crate::format::invalid;
use crate::weights::{Tensor, Weights};
use sha2::{Digest, Sha256};
use std::io::Result;

const INPUT: usize = 2048;
const PANEL: usize = 16;
const WIDTH: usize = 128;
const K_HEADS: usize = 16;
const V_HEADS: usize = 32;
const KEY: usize = K_HEADS * WIDTH;
pub(crate) const VALUE: usize = V_HEADS * WIDTH;
const CHANNELS: usize = 2 * KEY + VALUE;
const PAST: usize = 3;
const MATRIX: usize = V_HEADS * WIDTH * WIDTH;
pub(crate) const RECORD: usize = V_HEADS + KEY + VALUE;
const MAX_RECORDS: usize = MATRIX / RECORD;
const EPS: f32 = 1e-6;
const MAGIC: &[u8; 8] = b"DRCDLT01";
const HEADER: usize = 24;
const DIGEST: usize = 32;

pub struct DeltaLayer<'a> {
    program: DeltaProgram,
    id: u32,
    qkvz: Tensor<'a>,
    beta_alpha: Tensor<'a>,
    out: Tensor<'a>,
    activation: Activation,
}

// The projection tensors borrow a thread-local device. Row-local arithmetic
// needs only these immutable host coefficients.
pub(crate) struct Activation {
    pub(crate) conv: [Vec<f32>; PAST + 1],
    dt: Vec<f32>,
    negative_a: Vec<f32>,
    pub(crate) gain: Vec<f32>,
}

/// One request and layer. The dense matrix is stored as [value head, key lane, value lane].
pub struct DeltaState {
    layer: u32,
    position: u64,
    frames: Vec<f32>,
    matrix: crate::device::Accumulator,
    journal: Option<Vec<f32>>,
    native: Option<Box<native::Native>>,
}

impl DeltaState {
    /// Worst-case CUDA state of one active layer, including its private
    /// candidate at a merge. Legacy replay scratch is shared by a stage.
    pub(crate) fn cuda_budget(program: DeltaProgram) -> usize {
        if program == DeltaProgram::Legacy {
            MATRIX * 4
        } else {
            2 * (MATRIX + native::GRID * RECORD) * 4
        }
    }

    pub(crate) fn state_budget(positions: usize) -> usize {
        (PAST * CHANNELS + MATRIX + 2 * positions.min(MAX_RECORDS) * RECORD) * 4
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    // A restored short prefix keeps its exact innovation records until the next body step.
    // The existing hidden vector is sufficient to rank or score the current position.
    fn pending_records(&self) -> Option<&[f32]> {
        if matches!(self.matrix, crate::device::Accumulator::Zero) {
            self.journal
                .as_deref()
                .filter(|records| !records.is_empty())
        } else {
            None
        }
    }

    pub(crate) fn device_bytes(&self) -> usize {
        self.matrix.device_bytes() + self.native.as_ref().map_or(0, |n| n.device_bytes())
    }

    /// Host payload bytes including reserved capacity. Shared allocations count in each view.
    pub fn allocated_bytes(&self) -> usize {
        4 * (self.frames.capacity()
            + self.matrix.host_bytes() / 4
            + self.journal.as_ref().map_or(0, Vec::capacity))
            + self.native.as_ref().map_or(0, |n| n.host_bytes())
    }
}

// View initial frames (oldest first) followed by raw projected rows.
// The last three raw rows can be committed once all windows are finished.
fn taps<'a>(frames: &'a [f32], ring: usize, projected: &'a [f32], row: usize) -> [&'a [f32]; 4] {
    std::array::from_fn(|tap| {
        let j = row + tap;
        if j < PAST {
            let at = (ring + j) % PAST * CHANNELS;
            &frames[at..at + CHANNELS]
        } else {
            let at = (j - PAST) * (CHANNELS + VALUE);
            &projected[at..at + CHANNELS]
        }
    })
}

impl Activation {
    fn prepare(&self, frames: [&[f32]; 4], ba: &[f32], prepared: &mut [f32]) {
        let (conv, gates) = prepared.split_at_mut(CHANNELS);
        // Keep four contiguous weight streams, one per chronological tap.
        // Vectorize over channels without reassociating the accumulation.
        let [x0, x1, x2, raw] = frames.map(|v| &v[..CHANNELS]);
        let [w0, w1, w2, w3] = self.conv.each_ref().map(|v| &v[..CHANNELS]);
        for c in 0..CHANNELS {
            conv[c] = x0[c] * w0[c] + x1[c] * w1[c] + x2[c] * w2[c] + raw[c] * w3[c];
        }
        crate::activation::multiply(conv, None);
        let (q, kv) = conv.split_at_mut(KEY);
        let (k, _) = kv.split_at_mut(KEY);
        normalize_heads(q, (WIDTH as f32).sqrt().recip());
        normalize_heads(k, 1.);
        self.gates(ba, gates);
    }

    pub(crate) fn gates(&self, ba: &[f32], gates: &mut [f32]) {
        let (decay, beta) = gates.split_at_mut(V_HEADS);
        for h in 0..V_HEADS {
            let a = ba[V_HEADS + h] + self.dt[h];
            let softplus = a.max(0.) + (-a.abs()).exp().ln_1p();
            decay[h] = (self.negative_a[h] * softplus).exp();
            beta[h] = sigmoid(ba[h]);
        }
    }

    fn gate(&self, readout: &mut [f32], z: &[f32]) {
        for result in readout.chunks_exact_mut(WIDTH) {
            let scale = (result.iter().map(|x| x * x).sum::<f32>() / WIDTH as f32 + EPS)
                .sqrt()
                .recip();
            for (x, gain) in result.iter_mut().zip(&self.gain) {
                *x = *x * scale * gain;
            }
        }
        crate::activation::multiply(readout, Some(z));
    }
}

impl<'a> DeltaLayer<'a> {
    /// Bind the merged QKVZ and beta/alpha form in the installed Qwen4 GGUF.
    /// The four-tap kernel, head counts and epsilon are for this architecture/size.
    pub fn open(weights: &Weights<'a>, layer: usize) -> Result<Self> {
        let tensor = |suffix: &str, shape: &[usize]| -> Result<Tensor<'a>> {
            let t = weights.tensor(&format!("blk.{layer}.{suffix}"))?;
            if t.dims() != shape {
                return Err(invalid("unexpected Qwen4 DeltaNet tensor dimensions"));
            }
            Ok(t)
        };
        let vector = |suffix, width| -> Result<Vec<f32>> {
            let mut v = vec![0.; width];
            tensor(suffix, &[width])?.row(0, &mut v)?;
            Ok(v)
        };
        let kernel = tensor("ssm_conv1d.weight", &[PAST + 1, CHANNELS])?;
        let mut conv = std::array::from_fn(|_| vec![0.; CHANNELS]);
        for channel in 0..CHANNELS {
            let mut row = [0.; PAST + 1];
            kernel.row(channel, &mut row)?;
            for (tap, value) in conv.iter_mut().zip(row) {
                tap[channel] = value;
            }
        }
        Ok(Self {
            program: DeltaProgram::Legacy,
            id: layer
                .try_into()
                .map_err(|_| invalid("layer ID exceeds wire format"))?,
            qkvz: tensor("attn_qkv_gate.weight", &[INPUT, CHANNELS + VALUE])?,
            beta_alpha: tensor("ssm_beta_alpha.weight", &[INPUT, 2 * V_HEADS])?,
            out: tensor("ssm_out.weight", &[VALUE, INPUT])?,
            activation: Activation {
                conv,
                dt: vector("ssm_dt.bias", V_HEADS)?,
                negative_a: vector("ssm_a", V_HEADS)?,
                gain: vector("ssm_norm.weight", WIDTH)?,
            },
        })
    }

    pub fn state(&self) -> DeltaState {
        DeltaState {
            layer: self.id,
            position: 0,
            frames: vec![0.; PAST * CHANNELS],
            matrix: crate::device::Accumulator::Zero,
            journal: None,
            native: native::Native::new(self.program),
        }
    }

    /// Include exact innovations for short-prefix checkpoints. Recording ends automatically
    /// once a list of innovations would exceed the dense matrix. Native programs
    /// already retain a live journal regardless of this legacy storage option.
    pub fn state_with_journal(&self) -> DeltaState {
        let mut state = self.state();
        if state.native.is_none() {
            state.journal = Some(Vec::new());
        }
        state
    }

    /// Apply one contracted HC input. The caller handles HC expansion and residuals.
    /// The engine invalidates a partially advanced request if a device operation fails.
    pub fn step(&self, state: &mut DeltaState, input: &[f32], output: &mut [f32]) -> Result<()> {
        if input.len() != INPUT {
            return Err(invalid("DeltaNet single-token input width"));
        }
        self.prefill(state, input, output)
    }

    /// Process token-major HC inputs. Native prompts may be fragmented at any row.
    /// Call DeltaState::begin_decode before the first generation window.
    pub fn prefill(
        &self,
        state: &mut DeltaState,
        inputs: &[f32],
        outputs: &mut [f32],
    ) -> Result<()> {
        self.prefill_capturing(state, inputs, outputs, None)
    }

    pub(crate) fn prefill_capturing(
        &self,
        state: &mut DeltaState,
        inputs: &[f32],
        outputs: &mut [f32],
        save_raw: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        if !inputs.len().is_multiple_of(INPUT)
            || inputs.len() != outputs.len()
            || state.layer != self.id
            || state.program() != self.program
        {
            return Err(invalid("DeltaNet input, output or layer mismatch"));
        }
        let tokens = inputs.len() / INPUT;
        state
            .position
            .checked_add(tokens as u64)
            .ok_or_else(|| invalid("token position overflow"))?;
        if state.native.is_some() {
            return self.run_native(state, inputs, outputs, save_raw);
        }
        let capacity = tokens.min(PANEL);
        if capacity == 0 {
            return Ok(());
        }
        if let Some(records) = state.pending_records() {
            state.matrix = match self.qkvz.device() {
                Some(device) => device.replay_delta(records)?,
                None => crate::device::Accumulator::Host(replay_host(records)),
            };
        }
        let mut qkvz = vec![0.; capacity * (CHANNELS + VALUE)];
        let mut ba = vec![0.; capacity * 2 * V_HEADS];
        let mut readouts = vec![0.; capacity * VALUE];
        // All projections' matrix extents were checked at open. These slices make
        // the remaining project_many shape checks invariant before state mutation.
        for (x, y) in inputs
            .chunks(PANEL * INPUT)
            .zip(outputs.chunks_mut(PANEL * INPUT))
        {
            let n = x.len() / INPUT;
            let projected = &mut qkvz[..n * (CHANNELS + VALUE)];
            let scalars = &mut ba[..n * 2 * V_HEADS];
            let gated = &mut readouts[..n * VALUE];
            self.qkvz.project_many(x, 0, CHANNELS + VALUE, projected)?;
            self.beta_alpha.project_many(x, 0, 2 * V_HEADS, scalars)?;
            for ((mixed, alpha_beta), out) in projected
                .chunks_exact(CHANNELS + VALUE)
                .zip(scalars.chunks_exact(2 * V_HEADS))
                .zip(gated.chunks_exact_mut(VALUE))
            {
                self.advance(state, mixed, alpha_beta, out)?;
            }
            self.out.project_many(gated, 0, INPUT, y)?;
        }
        Ok(())
    }

    fn advance(
        &self,
        state: &mut DeltaState,
        qkvz: &[f32],
        ba: &[f32],
        readout: &mut [f32],
    ) -> Result<()> {
        let (raw, z) = qkvz.split_at(CHANNELS);

        let ring = (state.position % PAST as u64) as usize;
        let mut input = vec![0.; CHANNELS + 2 * V_HEADS];
        self.activation
            .prepare(taps(&state.frames, ring, qkvz, 0), ba, &mut input);
        let (conv, gates) = input.split_at(CHANNELS);
        let (q, kv) = conv.split_at(KEY);
        let (k, v) = kv.split_at(KEY);
        let (decay, beta) = gates.split_at(V_HEADS);
        let mut innovation = vec![0.; VALUE];
        readout.fill(0.);
        if let Some(gpu) = self.qkvz.device() {
            let recording = state.journal.is_some() && state.position < MAX_RECORDS as u64;
            let mut output = vec![0.; if recording { 2 * VALUE } else { VALUE }];
            gpu.delta_step(&mut state.matrix, &input, &mut output)?;
            readout.copy_from_slice(&output[..VALUE]);
            if recording {
                innovation.copy_from_slice(&output[VALUE..])
            }
        } else {
            let matrix = state.matrix.host()?;
            for h in 0..V_HEADS {
                let g = (h % K_HEADS) * WIDTH;
                let key = &k[g..g + WIDTH];
                let query = &q[g..g + WIDTH];
                let value = &v[h * WIDTH..(h + 1) * WIDTH];
                let delta = &mut innovation[h * WIDTH..(h + 1) * WIDTH];
                let result = &mut readout[h * WIDTH..(h + 1) * WIDTH];
                let old = &mut matrix[h * WIDTH * WIDTH..(h + 1) * WIDTH * WIDTH];
                for (row, &kj) in old.chunks_exact(WIDTH).zip(key) {
                    for i in 0..WIDTH {
                        delta[i] += (row[i] * decay[h]) * kj;
                    }
                }
                for i in 0..WIDTH {
                    delta[i] = (value[i] - delta[i]) * beta[h];
                }
                for ((row, &kj), &qj) in old.chunks_exact_mut(WIDTH).zip(key).zip(query) {
                    for i in 0..WIDTH {
                        row[i] = row[i] * decay[h] + kj * delta[i];
                        result[i] += row[i] * qj;
                    }
                }
            }
        }
        self.activation.gate(readout, z);
        state.frames[ring * CHANNELS..(ring + 1) * CHANNELS].copy_from_slice(raw);
        state.position += 1;
        if state.position > MAX_RECORDS as u64 {
            state.journal = None;
        } else if let Some(records) = &mut state.journal {
            let required = records.len() + RECORD;
            if required > records.capacity() {
                let target = (2 * records.capacity()).clamp(required, MAX_RECORDS * RECORD);
                records.reserve_exact(target - records.len());
            }
            records.extend_from_slice(decay);
            records.extend_from_slice(k);
            records.extend_from_slice(&innovation);
        }
        Ok(())
    }

    /// Save a layer/position-bound numerical payload. The enclosing request pins the
    /// checkpoint identity and request ID before restoring this inner payload.
    pub fn snapshot(&self, state: &DeltaState) -> Result<Vec<u8>> {
        self.encode(state, state.journal.as_deref())
    }

    /// Write the dense matrix even when early-prefix recording is enabled.
    /// A native base always includes its exact open tail. Parking never merges it.
    pub fn snapshot_dense(&self, state: &DeltaState) -> Result<Vec<u8>> {
        self.encode(state, None)
    }

    fn encode(&self, state: &DeltaState, records: Option<&[f32]>) -> Result<Vec<u8>> {
        if state.layer != self.id || state.program() != self.program {
            return Err(invalid("DeltaNet snapshot layer mismatch"));
        }
        if let Some(native) = &state.native {
            return native.encode(state);
        }
        let count = state.position.min(PAST as u64) as usize;
        let dense;
        let payload = if let Some(records) = records {
            records
        } else {
            dense = if let Some(records) = state.pending_records() {
                std::borrow::Cow::Owned(replay_host(records))
            } else {
                state.matrix.image()?
            };
            &dense
        };

        let mut out = Vec::with_capacity(HEADER + 4 * (count * CHANNELS + payload.len()) + DIGEST);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.id.to_le_bytes());
        out.extend_from_slice(&u32::from(records.is_some()).to_le_bytes());
        out.extend_from_slice(&state.position.to_le_bytes());
        for p in state.position - count as u64..state.position {
            let frame = (p % PAST as u64) as usize;
            put_floats(
                &mut out,
                &state.frames[frame * CHANNELS..(frame + 1) * CHANNELS],
            );
        }
        put_floats(&mut out, payload);
        let checksum = Sha256::digest(&out);
        out.extend_from_slice(&checksum);
        Ok(out)
    }

    pub fn restore(&self, bytes: &[u8]) -> Result<DeltaState> {
        if self.program != DeltaProgram::Legacy {
            return native::restore(self.id, self.program, bytes);
        }
        if bytes.len() < HEADER + DIGEST || &bytes[..8] != MAGIC {
            return Err(invalid("invalid DeltaNet snapshot header"));
        }
        let u32_at = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
        let (layer, kind) = (u32_at(8), u32_at(12));
        let position = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let count = position.min(PAST as u64) as usize;
        let payload = match kind {
            0 => MATRIX,
            1 if position <= MAX_RECORDS as u64 => position as usize * RECORD,
            _ => return Err(invalid("invalid DeltaNet state representation")),
        };
        let end = HEADER + 4 * (count * CHANNELS + payload);
        if layer != self.id
            || bytes.len() != end + DIGEST
            || Sha256::digest(&bytes[..end])[..] != bytes[end..]
        {
            return Err(invalid("DeltaNet layer, extent or checksum mismatch"));
        }
        if !crate::checkpoint::finite_fp32(&bytes[HEADER..end]) {
            return Err(invalid("nonfinite legacy DeltaNet snapshot"));
        }
        let mut state = self.state();
        state.position = position;
        let mut cursor = HEADER;
        for p in position - count as u64..position {
            let frame = (p % PAST as u64) as usize;
            take_floats(
                bytes,
                &mut cursor,
                &mut state.frames[frame * CHANNELS..(frame + 1) * CHANNELS],
            );
        }
        if kind == 0 {
            take_floats(bytes, &mut cursor, state.matrix.host()?);
        } else {
            let mut records = vec![0.; payload];
            take_floats(bytes, &mut cursor, &mut records);
            state.journal = Some(records);
        }
        Ok(state)
    }
}

use crate::activation::sigmoid;

pub(crate) fn normalize_heads(heads: &mut [f32], scale: f32) {
    for row in heads.chunks_exact_mut(WIDTH) {
        let inv = (row.iter().map(|x| x * x).sum::<f32>() + EPS)
            .sqrt()
            .recip();
        for x in row {
            *x = *x * inv * scale;
        }
    }
}

fn replay_host(records: &[f32]) -> Vec<f32> {
    let mut matrix = vec![0.; MATRIX];
    for record in records.chunks_exact(RECORD) {
        let (decay, data) = record.split_at(V_HEADS);
        let (keys, update) = data.split_at(KEY);
        apply_update(&mut matrix, decay, keys, update);
    }
    matrix
}

// Live commit and exact journal replay use the same two FP32 operations in order.
fn apply_update(matrix: &mut [f32], decay: &[f32], keys: &[f32], innovations: &[f32]) {
    for (h, head) in matrix.chunks_exact_mut(WIDTH * WIDTH).enumerate() {
        let g = (h % K_HEADS) * WIDTH;
        let delta = &innovations[h * WIDTH..(h + 1) * WIDTH];
        for (row, &k) in head.chunks_exact_mut(WIDTH).zip(&keys[g..g + WIDTH]) {
            for i in 0..WIDTH {
                row[i] = row[i] * decay[h] + k * delta[i];
            }
        }
    }
}

fn put_floats(bytes: &mut Vec<u8>, values: &[f32]) {
    for x in values {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
}

fn take_floats(bytes: &[u8], cursor: &mut usize, out: &mut [f32]) {
    let end = *cursor + 4 * out.len();
    for (x, b) in out.iter_mut().zip(bytes[*cursor..end].chunks_exact(4)) {
        *x = f32::from_le_bytes(b.try_into().unwrap());
    }
    *cursor = end;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_taps_preserve_the_scalar_activation_order() {
        let a = Activation {
            conv: std::array::from_fn(|i| {
                (0..CHANNELS).map(|c| ((i * 73 + c) as f32).cos()).collect()
            }),
            dt: vec![0.; V_HEADS],
            negative_a: vec![-1.; V_HEADS],
            gain: vec![1.; WIDTH],
        };
        let frames: [Vec<f32>; 4] = std::array::from_fn(|i| {
            (0..CHANNELS)
                .map(|c| ((c * 119 + i) as f32).sin())
                .collect()
        });
        let mut prepared = vec![0.; CHANNELS + 2 * V_HEADS];
        a.prepare(
            frames.each_ref().map(Vec::as_slice),
            &[0.; 2 * V_HEADS],
            &mut prepared,
        );
        let mut expected: Vec<_> = (0..CHANNELS)
            .map(|c| {
                let term = |i: usize| frames[i][c] * a.conv[i][c];
                let v = term(0) + term(1) + term(2) + term(3);
                v * sigmoid(v)
            })
            .collect();
        normalize_heads(&mut expected[..KEY], (WIDTH as f32).sqrt().recip());
        normalize_heads(&mut expected[KEY..KEY * 2], 1.);
        assert!(
            prepared
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn tiled_value_heads_share_keys_and_keep_independent_decay_and_innovation() {
        let mut matrix = vec![0.; MATRIX];
        let mut decay = [1.; V_HEADS];
        let mut keys = [0.; KEY];
        let mut updates = [0.; VALUE];
        let target = |h| (h * WIDTH + 3) * WIDTH + 9;
        for h in [0, 1, 16] {
            matrix[target(h)] = 4.;
        }
        decay[0] = 0.5;
        decay[16] = 0.25;
        keys[3] = 2.;
        keys[WIDTH + 3] = -1.;
        updates[9] = 1.;
        updates[WIDTH + 9] = 3.;
        updates[16 * WIDTH + 9] = -2.;
        apply_update(&mut matrix, &decay, &keys, &updates);
        assert_eq!(matrix[target(0)], 4.);
        assert_eq!(matrix[target(1)], 1.);
        assert_eq!(matrix[target(16)], -3.);
        assert_eq!(matrix.iter().filter(|&&x| x != 0.).count(), 3);
    }

    #[test]
    fn squared_l2_epsilon_and_query_scale_are_separate_from_output_rms() {
        let mut q = vec![0.; 2 * WIDTH];
        q[WIDTH] = 1e-3;
        normalize_heads(&mut q, (WIDTH as f32).sqrt().recip());
        assert!(q[..WIDTH].iter().all(|&x| x == 0.));
        assert!((q[WIDTH] - 0.0625).abs() < 1e-7);
    }
}
