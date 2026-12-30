use super::{CHANNELS, HashSpec, History, ModelIdentity, STREAMS, WIDTH, invalid};
use sha2::{Digest, Sha256};
use std::io::Result;

pub(super) const HISTORY: usize = 9;
const MAGIC: &[u8; 8] = b"DrcPLE\x01\x00";
const REFERENCE_MAGIC: &[u8; 8] = b"DrcPLE\x02\x00";
const HEADER: usize = 108;
const REFERENCE_BYTES: usize = 2 * 8 + 2 * STREAMS * 4;
// HashSpec bounds every product to i64::MAX, so XOR cannot set the high bit.
const UNKNOWN: [u64; 2] = [u64::MAX; 2];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SnapshotKind {
    #[default]
    SelfContained,
    Lexical,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RestoreStats {
    pub kind: SnapshotKind,
    /// Distinct keys resolved by copying a prepared feature from the model.
    pub resident_values: usize,
    /// Distinct keys requiring sixteen Q8_0 rows and one V projection each.
    pub value_projections: usize,
    /// Additional frame occurrences sharing an already resolved key.
    pub repeated_frames: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryLayout {
    Materialized,
    Factored,
}

impl HistoryLayout {
    pub(super) fn width(self) -> usize {
        match self {
            Self::Materialized => CHANNELS,
            Self::Factored => WIDTH + 2 * STREAMS,
        }
    }
}

pub(super) struct Frame<'a> {
    pub(super) keys: [u64; 2],
    pub(super) value: &'a [f32],
    pub(super) gate: [f32; STREAMS],
    pub(super) inv: [f32; STREAMS],
}

/// The lexical predecessor IDs and the causal convolution history belong to
/// one request. The model retains the large read-only projection cache.
#[derive(Clone)]
pub struct Request {
    pub(super) identity: ModelIdentity,
    pub(super) history: History,
    request_id: u128,
    position: u64,
    keys: Option<Box<[[u64; 2]; HISTORY]>>,
    frames: Vec<f32>,
    next: usize,
    filled: usize,
}

impl super::QwenPle<'_> {
    /// At most one write per ring slot in a verification window. Unwind the
    /// rejected writes from the immutable parent, including lexical keys.
    pub(crate) fn retain_window(
        &self,
        state: &mut Request,
        parent: &Request,
        accepted: &[u32],
    ) -> Result<()> {
        let rows = state.position.saturating_sub(parent.position) as usize;
        if !(1..=HISTORY).contains(&rows)
            || !(1..=rows).contains(&accepted.len())
            || parent.layout() != state.layout()
        {
            return Err(invalid("invalid lexical verification cut"));
        }
        let width = state.layout().width();
        for i in accepted.len()..rows {
            let slot = (parent.next + i) % HISTORY;
            let frame = slot * width..(slot + 1) * width;
            state.frames[frame.clone()].copy_from_slice(&parent.frames[frame]);
            if let (Some(keys), Some(old)) = (&mut state.keys, &parent.keys) {
                keys[slot] = old[slot];
            }
        }
        state.history = parent.history;
        for &id in accepted {
            self.spec.keys(id, &mut state.history);
        }
        state.next = (parent.next + accepted.len()) % HISTORY;
        state.filled = (parent.filled + accepted.len()).min(HISTORY);
        state.position = parent.position + accepted.len() as u64;
        Ok(())
    }
}

impl Request {
    pub(super) fn new(
        identity: ModelIdentity,
        history: History,
        layout: HistoryLayout,
        request_id: u128,
    ) -> Self {
        Self {
            identity,
            history,
            request_id,
            position: 0,
            keys: (layout == HistoryLayout::Factored).then(|| Box::new([UNKNOWN; HISTORY])),
            frames: vec![0.0; HISTORY * layout.width()],
            next: 0,
            filled: 0,
        }
    }

    pub fn history_bytes(&self) -> usize {
        self.frames.len() * 4
    }

    /// Per-request heap payload for lexical provenance, separate from history_bytes().
    pub fn provenance_bytes(&self) -> usize {
        self.keys.as_deref().map_or(0, std::mem::size_of_val)
    }

    fn layout(&self) -> HistoryLayout {
        if self.keys.is_some() {
            HistoryLayout::Factored
        } else {
            HistoryLayout::Materialized
        }
    }

    fn chronological_slot(&self, i: usize) -> usize {
        (self.next + HISTORY - self.filled + i) % HISTORY
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    /// Versioned little-endian, chronological live frames with an integrity digest.
    pub fn snapshot(&self) -> Vec<u8> {
        self.encode(None)
    }

    pub(crate) fn snapshot_bytes(&self) -> usize {
        HEADER + self.filled * self.layout().width() * 4 + 32
    }

    pub(crate) fn snapshot_bound(n: usize) -> usize {
        HEADER + n.min(HISTORY) * CHANNELS * 4 + 32
    }

    /// Substitute immutable V references when every live frame has known provenance.
    /// Materialized frames and live frames read from a version-1 snapshot use version 1.
    pub fn snapshot_with_references(&self) -> (SnapshotKind, Vec<u8>) {
        if let Some(keys) = self.keys.as_deref()
            && (0..self.filled).all(|i| keys[self.chronological_slot(i)] != UNKNOWN)
        {
            return (SnapshotKind::Lexical, self.encode(Some(keys)));
        }
        (SnapshotKind::SelfContained, self.snapshot())
    }

    fn encode(&self, keys: Option<&[[u64; 2]; HISTORY]>) -> Vec<u8> {
        let layout = self.layout();
        let stride = layout.width();
        let (magic, record) = if keys.is_some() {
            (REFERENCE_MAGIC, REFERENCE_BYTES)
        } else {
            (MAGIC, stride * 4)
        };
        let mut out = Vec::with_capacity(HEADER + self.filled * record + 32);
        out.extend_from_slice(magic);
        out.extend_from_slice(&self.identity.body_sha256);
        out.extend_from_slice(&self.identity.table_sha256);
        out.extend_from_slice(&[
            u8::from(layout == HistoryLayout::Factored),
            self.filled as u8,
            0,
            0,
        ]);
        for token in self.history.0 {
            out.extend_from_slice(&token.to_le_bytes());
        }
        out.extend_from_slice(&self.request_id.to_le_bytes());
        out.extend_from_slice(&self.position.to_le_bytes());
        for i in 0..self.filled {
            let slot = self.chronological_slot(i);
            let start = slot * stride;
            let from = if let Some(keys) = keys {
                for key in keys[slot] {
                    out.extend_from_slice(&key.to_le_bytes());
                }
                WIDTH
            } else {
                0
            };
            for x in &self.frames[start + from..start + stride] {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        let check = Sha256::digest(&out);
        out.extend_from_slice(&check);
        out
    }

    pub(super) fn restore(
        identity: ModelIdentity,
        spec: HashSpec,
        request_id: u128,
        position: u64,
        data: &[u8],
        resolve: impl FnOnce(&[[u64; 2]], &mut [f32]) -> Result<RestoreStats>,
    ) -> Result<(Self, RestoreStats)> {
        if data.len() < HEADER + 32
            || data[8..40] != identity.body_sha256
            || data[40..72] != identity.table_sha256
            || data[74..76] != [0, 0]
        {
            return Err(invalid("invalid PLE snapshot version or model identity"));
        }
        let lexical = if &data[..8] == REFERENCE_MAGIC {
            true
        } else if &data[..8] == MAGIC {
            false
        } else {
            return Err(invalid("invalid PLE snapshot version"));
        };
        if data[84..100] != request_id.to_le_bytes() || data[100..108] != position.to_le_bytes() {
            return Err(invalid("snapshot belongs to another request or position"));
        }
        let layout = match data[72] {
            0 if !lexical => HistoryLayout::Materialized,
            1 => HistoryLayout::Factored,
            _ => return Err(invalid("invalid snapshot layout")),
        };
        let filled = usize::from(data[73]);
        let stride = layout.width();
        let record = if lexical { REFERENCE_BYTES } else { stride * 4 };
        if filled != position.min(HISTORY as u64) as usize
            || data.len() != HEADER + filled * record + 32
        {
            return Err(invalid("invalid PLE snapshot size"));
        }
        let (payload, check) = data.split_at(data.len() - 32);
        if Sha256::digest(payload)[..] != *check {
            return Err(invalid("PLE snapshot integrity check failed"));
        }
        let tokens = std::array::from_fn(|i| {
            u32::from_le_bytes(data[76 + i * 4..80 + i * 4].try_into().unwrap())
        });
        let history = History(tokens);
        spec.check_input(&[], &history)?;
        let mut state = Self::new(identity, history, layout, request_id);
        state.position = position;
        state.filled = filled;
        state.next = filled % HISTORY;
        let payload = &payload[HEADER..];
        let frames = &mut state.frames[..filled * stride];
        let stats = if lexical {
            let keys = &mut state.keys.as_deref_mut().unwrap()[..filled];
            for ((bytes, key), frame) in payload
                .chunks_exact(record)
                .zip(&mut *keys)
                .zip(frames.chunks_exact_mut(stride))
            {
                *key = std::array::from_fn(|i| {
                    u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap())
                });
                if key.iter().any(|&k| k > i64::MAX as u64) {
                    return Err(invalid("lexical key outside supported hash domain"));
                }
                read_floats(&bytes[16..], &mut frame[WIDTH..]);
            }
            resolve(keys, frames)?
        } else {
            read_floats(payload, frames);
            RestoreStats::default()
        };
        Ok((state, stats))
    }

    pub(super) fn latest(&self, gain: &[f32], out: &mut [f32; CHANNELS]) -> bool {
        if self.filled == 0 {
            return false;
        }
        let layout = self.layout();
        let start = ((self.next + HISTORY - 1) % HISTORY) * layout.width();
        if layout == HistoryLayout::Materialized {
            out.copy_from_slice(&self.frames[start..start + CHANNELS]);
        } else {
            for (s, dst) in out.chunks_exact_mut(WIDTH).enumerate() {
                let g = self.frames[start + WIDTH + s];
                let inv = self.frames[start + WIDTH + STREAMS + s];
                for (j, y) in dst.iter_mut().enumerate() {
                    *y = ((g * self.frames[start + j]) * inv) * gain[s * WIDTH + j];
                }
            }
        }
        true
    }

    pub(super) fn consume(
        &mut self,
        frame: Frame<'_>,
        gain: &[f32],
        kernel: &[[f32; 4]],
        hidden: &[f32; CHANNELS],
        out: &mut [f32; CHANNELS],
    ) {
        if let Some(keys) = self.keys.as_deref_mut() {
            keys[self.next] = frame.keys;
            self.convolve::<true>(frame, gain, kernel, hidden, out);
        } else {
            self.convolve::<false>(frame, gain, kernel, hidden, out);
        }
        self.filled = (self.filled + 1).min(HISTORY);
        self.next = (self.next + 1) % HISTORY;
        self.position += 1;
    }

    fn convolve<const FACTORED: bool>(
        &mut self,
        frame: Frame<'_>,
        gain: &[f32],
        kernel: &[[f32; 4]],
        hidden: &[f32; CHANNELS],
        out: &mut [f32; CHANNELS],
    ) {
        let stride = if FACTORED {
            WIDTH + 2 * STREAMS
        } else {
            CHANNELS
        };
        let starts = [0, 3, 6].map(|delta| ((self.next + delta) % HISTORY) * stride);
        let live = [9, 6, 3].map(|lag| self.filled >= lag);
        for s in 0..STREAMS {
            let scales = if FACTORED {
                starts.map(|p| {
                    (
                        self.frames[p + WIDTH + s],
                        self.frames[p + WIDTH + STREAMS + s],
                    )
                })
            } else {
                [(0.0, 0.0); 3]
            };
            for j in 0..WIDTH {
                let c = s * WIDTH + j;
                let b = frame.gate[s] * frame.value[j];
                let normalized = (b * frame.inv[s]) * gain[c];
                let past = |i: usize| {
                    if !live[i] {
                        0.0
                    } else if FACTORED {
                        ((scales[i].0 * self.frames[starts[i] + j]) * scales[i].1) * gain[c]
                    } else {
                        self.frames[starts[i] + c]
                    }
                };
                let w = kernel[c];
                let acc = past(0) * w[0];
                let acc = past(1).mul_add(w[1], acc);
                let acc = past(2).mul_add(w[2], acc);
                let acc = normalized.mul_add(w[3], acc);
                let silu = acc / (1.0 + (-acc).exp());
                out[c] = hidden[c] + (b + silu);
                if !FACTORED {
                    self.frames[starts[0] + c] = normalized;
                }
            }
        }
        if FACTORED {
            let dst = &mut self.frames[starts[0]..starts[0] + stride];
            dst[..WIDTH].copy_from_slice(frame.value);
            dst[WIDTH..WIDTH + STREAMS].copy_from_slice(&frame.gate);
            dst[WIDTH + STREAMS..].copy_from_slice(&frame.inv);
        }
    }
}

fn read_floats(bytes: &[u8], dst: &mut [f32]) {
    for (source, x) in bytes.chunks_exact(4).zip(dst) {
        *x = f32::from_le_bytes(source.try_into().unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn restore_legacy(
        id: ModelIdentity,
        spec: HashSpec,
        request: u128,
        position: u64,
        bytes: &[u8],
    ) -> Result<Request> {
        Request::restore(id, spec, request, position, bytes, |_, _| unreachable!())
            .map(|(state, _)| state)
    }

    #[test]
    fn lexical_wire_preserves_wrapped_frame_order_and_scalar_bits() {
        let id = ModelIdentity {
            body_sha256: [3; 32],
            table_sha256: [9; 32],
        };
        let spec = HashSpec::new(
            8,
            32,
            [19, 7, 3],
            std::array::from_fn(|i| i as u64),
            [1; 16],
        )
        .unwrap();
        let mut state = Request::new(id, History([19, 7]), HistoryLayout::Factored, 41);
        state.filled = HISTORY;
        state.position = 11;
        state.next = 2;
        let stride = state.layout().width();
        let value = |key: u64, j: usize| f32::from_bits((key as u32) ^ j as u32);
        for i in 0..HISTORY {
            let slot = state.chronological_slot(i);
            let keys = [
                0x1234_5678_9abc_0000 + i as u64,
                0x7fff_ffff_ffff_0000 + i as u64,
            ];
            state.keys.as_deref_mut().unwrap()[slot] = keys;
            let frame = &mut state.frames[slot * stride..(slot + 1) * stride];
            for (j, x) in frame[..WIDTH].iter_mut().enumerate() {
                *x = value(keys[0], j);
            }
            for (j, x) in frame[WIDTH..].iter_mut().enumerate() {
                // Signed zero, subnormals and distinct NaN payloads survive as stored.
                *x = f32::from_bits([0x8000_0000, 1, 0x7fc0_2121][(i + j) % 3]);
            }
        }
        let (kind, bytes) = state.snapshot_with_references();
        assert_eq!(kind, SnapshotKind::Lexical);
        assert_eq!(bytes.len(), 572);
        let (loaded, _) = Request::restore(id, spec, 41, 11, &bytes, |keys, frames| {
            for (i, (&key, frame)) in keys.iter().zip(frames.chunks_exact_mut(stride)).enumerate() {
                assert_eq!(
                    key,
                    [
                        0x1234_5678_9abc_0000 + i as u64,
                        0x7fff_ffff_ffff_0000 + i as u64
                    ]
                );
                for (j, x) in frame[..WIDTH].iter_mut().enumerate() {
                    *x = value(key[0], j);
                }
            }
            Ok(RestoreStats {
                kind: SnapshotKind::Lexical,
                ..Default::default()
            })
        })
        .unwrap();
        assert_eq!(loaded.history, state.history);
        assert_eq!(loaded.snapshot(), state.snapshot());
        assert_eq!(loaded.snapshot_with_references(), (kind, bytes));
        let legacy = state.snapshot();
        let unknown = restore_legacy(id, spec, 41, 11, &legacy).unwrap();
        assert_eq!(
            unknown.snapshot_with_references(),
            (SnapshotKind::SelfContained, legacy)
        );
    }

    #[test]
    fn factored_history_rebuilds_each_rounded_value_and_survives_a_restore() {
        let id = ModelIdentity {
            body_sha256: [1; 32],
            table_sha256: [2; 32],
        };
        let spec = HashSpec::new(
            20,
            32,
            [19, 7, 3],
            std::array::from_fn(|i| i as u64 * 7),
            [7; 16],
        )
        .unwrap();
        let mut dense = Request::new(id, spec.history(), HistoryLayout::Materialized, 45);
        let mut compact = Request::new(id, spec.history(), HistoryLayout::Factored, 45);
        let gain: Vec<_> = (0..CHANNELS)
            .map(|i| ((i % 31) as f32 - 15.0) / 11.0)
            .collect();
        let weights: Vec<_> = (0..CHANNELS)
            .map(|i| [0.03125, ((i % 19) as f32 - 9.0) / 41.0, -0.25, 0.5])
            .collect();
        let hidden = [0.0; CHANNELS];
        let mut a = [0.0; CHANNELS];
        let mut b = [0.0; CHANNELS];
        let same_bits =
            |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for t in 0..24 {
            let value: [f32; WIDTH] =
                std::array::from_fn(|j| ((j * 19 + t * 65) % 713) as f32 / 213.0 - 1.25);
            let gate = [0.0, 0.0047, 0.71981, 1.0];
            let inv = gate.map(|g| crate::ple::inv_rms_scaled(&value, g, 1e-6));
            for (s, out) in [(&mut dense, &mut a), (&mut compact, &mut b)] {
                s.consume(
                    Frame {
                        keys: [t as u64; 2],
                        value: &value,
                        gate,
                        inv,
                    },
                    &gain,
                    &weights,
                    &hidden,
                    out,
                );
                assert_eq!(s.position(), t as u64 + 1);
            }
            assert!(same_bits(&a, &b));
            dense.latest(&gain, &mut a);
            compact.latest(&gain, &mut b);
            assert!(same_bits(&a, &b));
            if matches!(t, 2 | 8 | 13 | 21) {
                for s in [&mut dense, &mut compact] {
                    let checkpoint = s.snapshot();
                    assert!(restore_legacy(id, spec, 46, s.position(), &checkpoint).is_err());
                    assert!(restore_legacy(id, spec, 45, s.position() + 1, &checkpoint).is_err());
                    *s = restore_legacy(id, spec, 45, s.position(), &checkpoint).unwrap();
                    assert_eq!(s.snapshot(), checkpoint);
                }
            }
        }
        assert_eq!(dense.history_bytes(), 294912);
        assert_eq!(compact.history_bytes(), 74016);
        let mut bad = compact.snapshot();
        bad[HEADER + 5] ^= 1;
        assert!(restore_legacy(id, spec, 45, 24, &bad).is_err());
    }
}
