//! Qwen4's layer-2 n-gram consumer on immutable GGUF weights.
mod projection;
mod state;
use super::{HEADS, HashSpec, History, ROW_BYTES, Table, format};
use crate::gather::PANEL;
use format::invalid;
use projection::Matrix;
pub use state::{HistoryLayout, Request, RestoreStats, SnapshotKind};
use std::io::{Error, Result};

pub const WIDTH: usize = 2048;
pub const STREAMS: usize = 4;
pub const CHANNELS: usize = WIDTH * STREAMS;
const FEATURES: usize = CHANNELS + WIDTH;

/// The caller supplies both complete, previously verified artifact digests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelIdentity {
    pub body_sha256: [u8; 32],
    pub table_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub gate: [f32; STREAMS],
    pub projection_cache_hit: bool,
    pub reads: crate::Reads,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Batch {
    pub projections: usize,
    pub cache_hits: usize,
    pub in_batch_reuses: usize,
    pub reads: crate::Reads,
}

#[derive(Clone, Copy)]
enum Source {
    Resident(usize),
    Pending(usize),
}

struct Consumer {
    key_gain: Vec<f32>,
    query_gain: Vec<f32>,
    conv_gain: Vec<f32>,
    conv: Vec<[f32; 4]>,
    eps: f32,
}

// Four ways protect a hot context from unrelated prefixes with the same set index.
struct ProjectionCache {
    tags: Vec<Option<[u64; 2]>>,
    features: Vec<f32>,
    victim: Vec<u8>,
    ways: usize,
}

impl ProjectionCache {
    fn new(slots: usize) -> Result<Self> {
        if slots != 0 && !slots.is_power_of_two() {
            return Err(invalid(
                "projection cache requires zero or a power-of-two slot count",
            ));
        }
        let count = slots
            .max(1)
            .checked_mul(FEATURES)
            .ok_or_else(|| invalid("cache size overflow"))?;
        let mut features = Vec::new();
        features.try_reserve_exact(count).map_err(Error::other)?;
        features.resize(count, 0.0);
        let mut tags = Vec::new();
        tags.try_reserve_exact(slots).map_err(Error::other)?;
        tags.resize(slots, None);
        let ways = slots.clamp(1, 4);
        Ok(Self {
            tags,
            features,
            ways,
            victim: vec![0; slots / ways],
        })
    }
    fn set(&self, keys: [u64; 2]) -> usize {
        let mut x = keys[0].rotate_left(23) ^ keys[1];
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) as usize) & (self.victim.len() - 1)
    }
    fn find(&self, keys: [u64; 2]) -> Option<usize> {
        if self.tags.is_empty() {
            return None;
        }
        let base = self.set(keys) * self.ways;
        self.tags[base..base + self.ways]
            .iter()
            .position(|&x| x == Some(keys))
            .map(|way| base + way)
    }
    fn claim(&mut self, keys: [u64; 2]) -> usize {
        if self.tags.is_empty() {
            return 0;
        }
        let set = self.set(keys);
        let base = set * self.ways;
        let slot = base + usize::from(self.victim[set]);
        self.victim[set] = ((usize::from(self.victim[set]) + 1) % self.ways) as u8;
        self.tags[slot] = Some(keys);
        slot
    }
    fn entry(&self, slot: usize) -> &[f32] {
        &self.features[slot * FEATURES..(slot + 1) * FEATURES]
    }
    fn entry_mut(&mut self, slot: usize) -> &mut [f32] {
        &mut self.features[slot * FEATURES..(slot + 1) * FEATURES]
    }
}

pub struct QwenPle<'a> {
    identity: ModelIdentity,
    spec: HashSpec,
    rows: Table<'a>,
    key_matrix: Matrix<'a>,
    value_matrix: Matrix<'a>,
    consumer: Consumer,
    cache: ProjectionCache,
}

fn decode(
    rows: Table<'_>,
    spec: &HashSpec,
    keys: &[[u64; 2]],
    out: &mut [[f32; WIDTH]],
) -> crate::Reads {
    let dst = out.as_flattened_mut();
    let keys = keys.iter().copied();
    match rows.width() {
        ROW_BYTES => crate::gather::lexical(
            rows.bytes.as_chunks::<ROW_BYTES>().0,
            spec,
            keys,
            dst,
            WIDTH / HEADS,
            crate::weights::decode_q8_0,
        ),
        256 => crate::gather::lexical(
            rows.bytes.as_chunks::<256>().0,
            spec,
            keys,
            dst,
            WIDTH / HEADS,
            |src, out| crate::weights::decode(30, src, out),
        ),
        _ => unreachable!("validated n-gram table"),
    }
}

fn inv_rms_scaled(values: &[f32], scale: f32, eps: f32) -> f32 {
    let mut sums = [0.0; 8];
    for block in values.chunks_exact(8) {
        for i in 0..8 {
            let v = block[i] * scale;
            sums[i] += v * v;
        }
    }
    (sums.iter().sum::<f32>() / WIDTH as f32 + eps)
        .sqrt()
        .recip()
}

impl<'a> QwenPle<'a> {
    pub fn open(
        body: &'a [u8],
        table: &'a [u8],
        identity: ModelIdentity,
        cache_slots: usize,
    ) -> Result<Self> {
        let spec = format::qwen_hash(body)?;
        let rows = format::qwen_rows(table)?;
        if rows.rows() < spec.high_water() {
            return Err(invalid("table too small for the PLE partitions"));
        }
        let ([key_matrix, value_matrix, key, query, norm, conv], eps) = format::ple_tensors(body)?;
        let gains = |t: crate::weights::Tensor<'_>| -> Result<Vec<f32>> {
            let mut v = vec![0.; CHANNELS];
            t.row(0, &mut v)?;
            Ok(v)
        };
        let mut taps = vec![[0.; 4]; CHANNELS];
        for (i, row) in taps.iter_mut().enumerate() {
            conv.row(i, row)?;
        }
        Ok(Self {
            identity,
            spec,
            rows,
            key_matrix: Matrix::new(key_matrix),
            value_matrix: Matrix::new(value_matrix),
            consumer: Consumer {
                key_gain: gains(key)?,
                query_gain: gains(query)?,
                conv_gain: gains(norm)?,
                conv: taps,
                eps,
            },
            cache: ProjectionCache::new(cache_slots)?,
        })
    }

    pub fn history(&self) -> History {
        self.spec.history()
    }

    pub fn request(&self, request_id: u128, layout: HistoryLayout) -> Request {
        Request::new(self.identity, self.history(), layout, request_id)
    }

    pub fn restore(&self, request_id: u128, position: u64, snapshot: &[u8]) -> Result<Request> {
        self.restore_with_references(request_id, position, snapshot)
            .map(|(request, _)| request)
    }

    /// Accept either wire format. A reference restore consults the prepared cache;
    /// value-only misses do not alter its admission or eviction state.
    pub fn restore_with_references(
        &self,
        request_id: u128,
        position: u64,
        snapshot: &[u8],
    ) -> Result<(Request, RestoreStats)> {
        Request::restore(
            self.identity,
            self.spec,
            request_id,
            position,
            snapshot,
            |keys, frames| self.resolve_values(keys, frames),
        )
    }

    fn resolve_values(&self, keys: &[[u64; 2]], frames: &mut [f32]) -> Result<RestoreStats> {
        let stride = HistoryLayout::Factored.width();
        let mut stats = RestoreStats {
            kind: SnapshotKind::Lexical,
            ..Default::default()
        };
        let mut routes = [Source::Pending(0); state::HISTORY];
        let mut missing = [[0; 2]; state::HISTORY];
        for (i, &key) in keys.iter().enumerate() {
            routes[i] = if let Some(prev) = keys[..i].iter().position(|&k| k == key) {
                stats.repeated_frames += 1;
                routes[prev]
            } else if let Some(slot) = self.cache.find(key) {
                stats.resident_values += 1;
                Source::Resident(slot)
            } else {
                let lane = stats.value_projections;
                missing[lane] = key;
                stats.value_projections += 1;
                Source::Pending(lane)
            };
        }
        if stats.value_projections > 0 {
            let mut embeddings = Vec::new();
            embeddings
                .try_reserve_exact(stats.value_projections)
                .map_err(Error::other)?;
            embeddings.resize(stats.value_projections, [0.0; WIDTH]);
            decode(
                self.rows,
                &self.spec,
                &missing[..stats.value_projections],
                &mut embeddings,
            );
            self.value_matrix
                .project_many(&embeddings, frames, stride, 0);
        }
        // The unique misses temporarily occupy the first V fields. Each source
        // lane is at most its first destination, so reverse scatter preserves
        // all earlier sources and never touches a frame's gate or inverse RMS.
        for (i, &route) in routes[..keys.len()].iter().enumerate().rev() {
            let dst = i * stride;
            match route {
                Source::Resident(slot) => {
                    frames[dst..dst + WIDTH].copy_from_slice(&self.cache.entry(slot)[CHANNELS..])
                }
                Source::Pending(lane) if lane != i => {
                    frames.copy_within(lane * stride..lane * stride + WIDTH, dst)
                }
                Source::Pending(_) => (),
            }
        }
        Ok(stats)
    }

    pub fn clear_projection_cache(&mut self) {
        self.cache.tags.fill(None);
        self.cache.victim.fill(0);
    }

    pub fn latest_conv_input(&self, req: &Request, out: &mut [f32; CHANNELS]) -> Result<bool> {
        if req.identity != self.identity {
            return Err(invalid("request belongs to different weights"));
        }
        Ok(req.latest(&self.consumer.conv_gain, out))
    }

    pub fn embedding(
        &self,
        token: u32,
        history: &mut History,
        out: &mut [f32; WIDTH],
    ) -> Result<()> {
        self.spec
            .check_input(std::slice::from_ref(&token), history)?;
        let keys = self.spec.keys(token, history);
        decode(self.rows, &self.spec, &[keys], std::slice::from_mut(out));
        Ok(())
    }

    pub fn project_embedding(
        &self,
        embedding: &[f32; WIDTH],
        key: &mut [f32; CHANNELS],
        value: &mut [f32; WIDTH],
    ) {
        self.key_matrix.project(embedding, key);
        self.value_matrix.project(embedding, value);
    }

    pub fn step(
        &mut self,
        req: &mut Request,
        token: u32,
        hidden: &[f32; CHANNELS],
        output: &mut [f32; CHANNELS],
    ) -> Result<Step> {
        if req.identity != self.identity {
            return Err(invalid("request belongs to different weights"));
        }
        if req.position() == u64::MAX {
            return Err(invalid("request position overflow"));
        }
        self.spec
            .check_input(std::slice::from_ref(&token), &req.history)?;
        let keys = self.spec.keys(token, &mut req.history);
        let hit = self.cache.find(keys);
        let slot = hit.unwrap_or_else(|| self.cache.claim(keys));
        let data = self.cache.entry_mut(slot);
        let mut reads = crate::Reads::default();
        if hit.is_none() {
            let (key, value) = data.split_at_mut(CHANNELS);
            let mut embedding = [0.0; WIDTH];
            reads = decode(
                self.rows,
                &self.spec,
                &[keys],
                std::slice::from_mut(&mut embedding),
            );
            self.key_matrix.project(&embedding, key);
            self.value_matrix.project(&embedding, value);
            self.consumer.normalize_key(key);
        }
        let gate = self.consumer.inject(req, keys, data, hidden, output);
        Ok(Step {
            gate,
            projection_cache_hit: hit.is_some(),
            reads,
        })
    }

    /// Reuse lexical features across a known prompt. The causal part advances
    /// in request order. Staging is bounded independently of the prompt length.
    pub fn prefill(
        &mut self,
        req: &mut Request,
        tokens: &[u32],
        hidden: &[[f32; CHANNELS]],
        out: &mut [[f32; CHANNELS]],
    ) -> Result<Batch> {
        if req.identity != self.identity
            || hidden.len() != tokens.len()
            || out.len() != tokens.len()
            || req.position().checked_add(tokens.len() as u64).is_none()
        {
            return Err(invalid("invalid PLE prompt dimensions, model, or position"));
        }
        if tokens.len() == 1 {
            let s = self.step(req, tokens[0], &hidden[0], &mut out[0])?;
            return Ok(Batch {
                projections: usize::from(!s.projection_cache_hit),
                cache_hits: usize::from(s.projection_cache_hit),
                in_batch_reuses: 0,
                reads: s.reads,
            });
        }
        self.spec.check_input(tokens, &req.history)?;
        let capacity = tokens.len().min(PANEL);
        let mut embeddings: Vec<[f32; WIDTH]> = Vec::new();
        let mut projected: Vec<f32> = Vec::new();
        embeddings
            .try_reserve_exact(capacity)
            .map_err(Error::other)?;
        projected
            .try_reserve_exact(capacity * FEATURES)
            .map_err(Error::other)?;
        let mut counts = Batch::default();
        for ((ids, hs), ys) in tokens
            .chunks(PANEL)
            .zip(hidden.chunks(PANEL))
            .zip(out.chunks_mut(PANEL))
        {
            let mut routes = [Source::Pending(0); PANEL];
            let mut keys = [[0; 2]; PANEL];
            let mut misses = 0;
            // Predict only known demand. Keep causal history private until
            // this exact panel has consumed all of its prepared features.
            let mut next = req.history;
            for (t, &id) in ids.iter().enumerate() {
                let key = self.spec.keys(id, &mut next);
                routes[t] = if let Some(slot) = self.cache.find(key) {
                    counts.cache_hits += 1;
                    Source::Resident(slot)
                } else if let Some(lane) = keys[..misses].iter().position(|&k| k == key) {
                    counts.in_batch_reuses += 1;
                    Source::Pending(lane)
                } else {
                    keys[misses] = key;
                    misses += 1;
                    Source::Pending(misses - 1)
                };
            }
            if misses != 0 {
                embeddings.resize(misses, [0.0; WIDTH]);
                projected.resize(misses * FEATURES, 0.0);
                counts.reads += decode(self.rows, &self.spec, &keys[..misses], &mut embeddings);
                self.key_matrix
                    .project_many(&embeddings, &mut projected, FEATURES, 0);
                self.value_matrix
                    .project_many(&embeddings, &mut projected, FEATURES, CHANNELS);
                for block in projected.chunks_exact_mut(FEATURES) {
                    self.consumer.normalize_key(&mut block[..CHANNELS]);
                }
                counts.projections += misses;
            }
            for ((&route, h), y) in routes[..ids.len()].iter().zip(hs).zip(ys) {
                let (key, features) = match route {
                    Source::Resident(slot) => {
                        (self.cache.tags[slot].unwrap(), self.cache.entry(slot))
                    }
                    Source::Pending(lane) => (
                        keys[lane],
                        &projected[lane * FEATURES..(lane + 1) * FEATURES],
                    ),
                };
                self.consumer.inject(req, key, features, h, y);
            }
            req.history = next;
            // All resident references from this panel have now been consumed.
            // Admitting misses earlier could overwrite a still-needed colliding slot.
            if !self.cache.tags.is_empty() {
                for (i, &key) in keys[..misses].iter().enumerate() {
                    let slot = self.cache.claim(key);
                    self.cache
                        .entry_mut(slot)
                        .copy_from_slice(&projected[i * FEATURES..(i + 1) * FEATURES]);
                }
            }
        }
        Ok(counts)
    }
}

impl Consumer {
    fn normalize_key(&self, key: &mut [f32]) {
        for (stream, gain) in key
            .chunks_exact_mut(WIDTH)
            .zip(self.key_gain.chunks_exact(WIDTH))
        {
            let inv = inv_rms_scaled(stream, 1.0, self.eps);
            for (v, &g) in stream.iter_mut().zip(gain) {
                *v = (*v * inv) * g;
            }
        }
    }
    fn inject(
        &self,
        req: &mut Request,
        keys: [u64; 2],
        features: &[f32],
        hidden: &[f32; CHANNELS],
        output: &mut [f32; CHANNELS],
    ) -> [f32; STREAMS] {
        let (key, value) = features.split_at(CHANNELS);
        let gate = std::array::from_fn(|s| {
            let at = s * WIDTH;
            let inv = inv_rms_scaled(&hidden[at..at + WIDTH], 1.0, self.eps);
            let mut sums = [0.0; 8];
            for j in (at..at + WIDTH).step_by(8) {
                for (i, sum) in sums.iter_mut().enumerate() {
                    let query = (hidden[j + i] * inv) * self.query_gain[j + i];
                    *sum += key[j + i] * query;
                }
            }
            let d = sums.iter().sum::<f32>() * (WIDTH as f32).sqrt().recip();
            let signed_root = if d == 0.0 {
                0.0
            } else {
                d.abs().max(1e-6).sqrt().copysign(d)
            };
            (1.0 + (-signed_root).exp()).recip()
        });
        let inv = gate.map(|g| inv_rms_scaled(value, g, self.eps));
        req.consume(
            state::Frame {
                keys,
                value,
                gate,
                inv,
            },
            &self.conv_gain,
            &self.conv,
            hidden,
            output,
        );
        gate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn physical_collisions_preserve_token_heads_and_signed_q8_values() {
        let spec = HashSpec::new(
            19,
            32,
            [3, 7, 11],
            std::array::from_fn(|i| i as u64 * 7),
            [7; HEADS],
        )
        .unwrap();
        let mut rows = vec![[0; ROW_BYTES]; spec.high_water()];
        for (i, row) in rows.iter_mut().enumerate() {
            for (b, block) in row.chunks_exact_mut(34).enumerate() {
                block[..2].copy_from_slice(&f16::from_f32((b as f32 - 1.) / 2.).to_le_bytes());
                for (j, v) in block[2..].iter_mut().enumerate() {
                    *v = (128 + i + j) as u8;
                }
            }
        }
        // Shared bigram, modulo collision on distinct trigram keys, and
        // neighboring offsets in both banks. None of the full keys repeat.
        let keys = [[1, 4], [1, 5], [2, 12], [8, 13]];
        let mut actual = vec![[0.; WIDTH]; keys.len()];
        let rows = Table::new(rows.as_flattened(), 0, rows.len(), ROW_BYTES).unwrap();
        let reads = decode(rows, &spec, &keys, &mut actual);
        assert_eq!(reads, crate::Reads { rows: 40, runs: 16 });
        for (pair, out) in keys.iter().zip(&actual) {
            for (head, got) in out.chunks_exact(128).enumerate() {
                let id = head * 7 + (pair[head / 8] % 7) as usize;
                for (i, &x) in got.iter().enumerate() {
                    let code = (128 + id + i % 32) as i8;
                    let expected = ((i / 32) as f32 - 1.) / 2. * f32::from(code);
                    assert_eq!(x.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn bf16_table_gathers_original_signed_values_and_rejects_truncation() {
        let spec = HashSpec::new(
            19,
            32,
            [3, 7, 11],
            std::array::from_fn(|i| i as u64 * 7),
            [7; HEADS],
        )
        .unwrap();
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        let name = b"per_layer_token_embd.weight";
        file.extend((name.len() as u64).to_le_bytes());
        file.extend(name);
        file.extend(2u32.to_le_bytes());
        file.extend(128u64.to_le_bytes());
        file.extend((spec.high_water() as u64).to_le_bytes());
        let kind = file.len();
        file.extend(30u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.resize(file.len().next_multiple_of(32), 0);
        for i in 0..spec.high_water() {
            for lane in 0..128 {
                file.extend(half::bf16::from_f32((i as f32 - lane as f32) / 4.).to_le_bytes());
            }
        }
        let rows = format::qwen_rows(&file).unwrap();
        let keys = [[1, 3], [1, 5], [8, 10]];
        let mut out = [[0.; WIDTH]; 3];
        assert_eq!(decode(rows, &spec, &keys, &mut out).rows, 24);
        for (pair, values) in keys.iter().zip(out) {
            for (h, row) in values.chunks_exact(128).enumerate() {
                let id = h * 7 + (pair[h / 8] % 7) as usize;
                for (lane, &v) in row.iter().enumerate() {
                    assert_eq!(v, (id as f32 - lane as f32) / 4.);
                }
            }
        }
        assert!(format::qwen_rows(&file[..file.len() - 1]).is_err());
        file[kind] = 1;
        assert!(format::qwen_rows(&file).is_err());
    }

    #[test]
    fn panel_split_eos_and_eviction_preserve_history() {
        let spec = HashSpec::new(
            19,
            32,
            [3, 7, 11],
            std::array::from_fn(|i| i as u64 * 7),
            [7; HEADS],
        )
        .unwrap();
        let mut rows = vec![[0; ROW_BYTES]; spec.high_water()];
        for (i, row) in rows.iter_mut().enumerate() {
            row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            row[2] = i as u8;
        }
        // One projected coordinate suffices to distinguish row choices.
        // Keep the full shape for single-token and panel paths alike.
        let mut weight = vec![0; CHANNELS * WIDTH * 2];
        weight[..2].copy_from_slice(&0x3f80_u16.to_le_bytes());
        let mut ple = QwenPle {
            spec,
            rows: Table::new(rows.as_flattened(), 0, rows.len(), ROW_BYTES).unwrap(),
            key_matrix: Matrix::Bf16(&weight),
            value_matrix: Matrix::Bf16(&weight[..WIDTH * WIDTH * 2]),
            identity: ModelIdentity {
                body_sha256: [0; 32],
                table_sha256: [1; 32],
            },
            consumer: Consumer {
                key_gain: vec![1.; CHANNELS],
                query_gain: vec![1.; CHANNELS],
                conv_gain: vec![1.; CHANNELS],
                conv: vec![[0.01; 4]; CHANNELS],
                eps: 1e-6,
            },
            cache: ProjectionCache::new(1).unwrap(),
        };
        let ids = [
            19, 2, 3, 19, 2, 3, 19, 2, 3, 19, 2, 3, 19, 2, 3, 19, 2, 3, 19, 2, 3,
        ];
        let hidden = vec![[1.; CHANNELS]; ids.len()];
        let mut whole = ple.request(1, HistoryLayout::Factored);
        let mut split = whole.clone();
        let mut a = vec![[0.; CHANNELS]; ids.len()];
        let mut b = a.clone();
        let counts = ple.prefill(&mut whole, &ids, &hidden, &mut a).unwrap();
        assert!(counts.cache_hits > 0 && counts.in_batch_reuses > 0);
        assert!(counts.reads.rows < counts.projections * HEADS);
        ple.clear_projection_cache();
        for span in [0..3, 3..11, 11..ids.len()] {
            ple.prefill(
                &mut split,
                &ids[span.clone()],
                &hidden[span.clone()],
                &mut b[span],
            )
            .unwrap();
        }
        assert_eq!(a, b);
        assert_eq!(
            whole.snapshot_with_references(),
            split.snapshot_with_references()
        );
        assert_eq!(whole.snapshot(), split.snapshot());
        assert_eq!(whole.history, History([3, 2]));
        // Verify every cut across ring wrap and an EOS reset, before and
        // after the chronological checkpoint has rebased the ring slots.
        let window = [7, 19, 4, 5, 6];
        let mut probe = vec![[0.; CHANNELS]; window.len()];
        for parent in [
            &whole,
            &ple.restore(1, ids.len() as u64, &whole.snapshot()).unwrap(),
        ] {
            let mut trial = parent.clone();
            ple.prefill(&mut trial, &window, &hidden[..5], &mut probe)
                .unwrap();
            for keep in 1..=5 {
                let mut cut = trial.clone();
                ple.retain_window(&mut cut, parent, &window[..keep])
                    .unwrap();
                let mut direct = parent.clone();
                ple.prefill(
                    &mut direct,
                    &window[..keep],
                    &hidden[..keep],
                    &mut probe[..keep],
                )
                .unwrap();
                assert!(cut.snapshot() == direct.snapshot());
                assert!(cut.snapshot_with_references() == direct.snapshot_with_references());
            }
        }
        let before = split.snapshot();
        let mut bad = ids;
        bad[20] = 32;
        assert!(ple.prefill(&mut split, &bad, &hidden, &mut b).is_err());
        assert_eq!(split.snapshot(), before);
        assert_eq!(a, b);
    }
}
