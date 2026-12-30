//! Qwen4-35B-A3B sparse GQA for a single contiguous text request. Input is the
//! contracted HC mixture; output is the gated, 2,048-wide attention projection.
mod compact;
use crate::format::invalid;
use crate::weights::{Tensor, Weights};
use sha2::{Digest, Sha256};
use std::io::{Error, Result};

const INPUT: usize = 2048;
const HEAD: usize = 256;
const QUERY_HEADS: usize = 16;
const KV_HEADS: usize = 2;
const KV: usize = KV_HEADS * HEAD;
const ROTARY: usize = 64;
const INDEX: usize = 128;
const INDEX_HEADS: usize = 4;
const POOL: usize = 4;
const KEEP: usize = 512;
const CONTEXT: usize = 1_048_576;
const MAGIC: &[u8; 8] = b"DRCQSA01";
const HEADER: usize = 24;

pub struct QsaLayer<'a> {
    compact: bool,
    id: u32,
    q: Tensor<'a>,
    k: Tensor<'a>,
    v: Tensor<'a>,
    out: Tensor<'a>,
    iq: Tensor<'a>,
    ik: Tensor<'a>,
    gain_q: Vec<f32>,
    gain_k: Vec<f32>,
    gain_iq: Vec<f32>,
    gain_ik: Vec<f32>,
    frequency: [f32; ROTARY / 2],
}

/// Rotated keys and plain values stay in causal order. Each complete four-token
/// group stores one normalized, rotated index key. An incomplete group keeps its raw sum.
#[derive(Clone)]
pub struct QsaState {
    compact: Option<compact::History>,
    layer: u32,
    keys: Vec<f32>,
    values: Vec<f32>,
    pools: Vec<f32>,
    tail_sum: [f32; INDEX],
}

impl QsaState {
    pub(crate) fn state_budget(positions: usize) -> usize {
        // Up to twice the logical length for geometric vector growth.
        (2 * KV * positions + positions.div_ceil(POOL) * INDEX) * 8 + INDEX * 4
    }

    pub fn position(&self) -> u64 {
        self.compact
            .as_ref()
            .map_or(self.keys.len() / KV, |h| h.len) as u64
    }

    pub(crate) fn reserve_tokens(&mut self, additional: usize) -> Result<()> {
        let start = self.position() as usize;
        let end = start
            .checked_add(additional)
            .filter(|end| *end <= CONTEXT)
            .ok_or_else(|| invalid("QSA text position exceeds checkpoint context"))?;
        if let Some(h) = &mut self.compact {
            return h.reserve(end);
        }
        let lanes = additional * KV;
        self.keys.try_reserve(lanes).map_err(Error::other)?;
        self.values.try_reserve(lanes).map_err(Error::other)?;
        self.pools
            .try_reserve((end / POOL - start / POOL) * INDEX)
            .map_err(Error::other)
    }
}

impl<'a> QsaLayer<'a> {
    pub fn open(weights: &Weights<'a>, layer: usize) -> Result<Self> {
        if layer >= 40 || !(layer + 1).is_multiple_of(4) {
            return Err(invalid("expected one of the ten Qwen4 text QSA layers"));
        }
        Self::bind(weights, layer)
    }

    /// The optional single NextN block is separate from the ten trunk layers.
    pub(crate) fn open_mtp(weights: &Weights<'a>) -> Result<Self> {
        Self::bind(weights, 40)
    }

    fn bind(weights: &Weights<'a>, layer: usize) -> Result<Self> {
        let tensor = |suffix: &str, dims: &[usize]| -> Result<Tensor<'a>> {
            let t = weights.tensor(&format!("blk.{layer}.{suffix}"))?;
            if t.dims() != dims {
                return Err(invalid("Qwen4 QSA tensor dimensions"));
            }
            Ok(t)
        };
        let gain = |suffix, width| -> Result<Vec<f32>> {
            let mut values = vec![0.; width];
            tensor(suffix, &[width])?.row(0, &mut values)?;
            Ok(values)
        };
        Ok(Self {
            compact: false,
            id: layer as u32,
            q: tensor("attn_q.weight", &[INPUT, 2 * QUERY_HEADS * HEAD])?,
            k: tensor("attn_k.weight", &[INPUT, KV])?,
            v: tensor("attn_v.weight", &[INPUT, KV])?,
            out: tensor("attn_output.weight", &[QUERY_HEADS * HEAD, INPUT])?,
            iq: tensor("indexer.q_proj.weight", &[INPUT, INDEX_HEADS * INDEX])?,
            ik: tensor("indexer.k_proj.weight", &[INPUT, INDEX])?,
            gain_q: gain("attn_q_norm.weight", HEAD)?,
            gain_k: gain("attn_k_norm.weight", HEAD)?,
            gain_iq: gain("indexer.q_norm.weight", INDEX)?,
            gain_ik: gain("indexer.k_norm.weight", INDEX)?,
            frequency: std::array::from_fn(|i| {
                1. / 10_000_000f32.powf((2 * i) as f32 / ROTARY as f32)
            }),
        })
    }

    /// INT8 K/V, FP16 scales, FP32 index and online attention. This is a distinct
    /// target from the FP32 reference and has its own checkpoint envelope.
    pub fn open_compact(weights: &Weights<'a>, layer: usize) -> Result<Self> {
        Ok(Self {
            compact: true,
            ..Self::open(weights, layer)?
        })
    }

    pub fn state(&self) -> QsaState {
        QsaState {
            compact: self
                .compact
                .then(|| compact::History::new(self.q.device().is_some())),
            layer: self.id,
            keys: Vec::new(),
            values: Vec::new(),
            pools: Vec::new(),
            tail_sum: [0.; INDEX],
        }
    }

    pub fn step(&self, state: &mut QsaState, input: &[f32], output: &mut [f32]) -> Result<()> {
        if input.len() != INPUT {
            return Err(invalid("expected one QSA input row"));
        }
        if self.compact {
            return self.prefill(state, input, output);
        }
        self.step_with_selection(state, input, output).map(|_| ())
    }

    pub fn prefill(&self, state: &mut QsaState, input: &[f32], output: &mut [f32]) -> Result<()> {
        if !input.len().is_multiple_of(INPUT) || input.len() != output.len() {
            return Err(invalid("QSA input/output extent mismatch"));
        }
        if self.compact {
            return self.compact_panel(state, input, output, None, None);
        }
        for (x, y) in input
            .chunks_exact(INPUT)
            .zip(output.chunks_exact_mut(INPUT))
        {
            self.step(state, x, y)?;
        }
        Ok(())
    }

    /// A committed NextN input already has its trunk output. Only the
    /// rotated keys, values and pooled index can affect future queries.
    pub(crate) fn append_mtp(&self, state: &mut QsaState, input: &[f32]) -> Result<()> {
        if self.id != 40
            || state.layer != self.id
            || self.compact
            || state.compact.is_some()
            || !input.len().is_multiple_of(INPUT)
        {
            return Err(invalid("invalid NextN history panel"));
        }
        let n = input.len() / INPUT;
        state.reserve_tokens(n)?;
        let mut keys = vec![0.; n * KV];
        let mut values = vec![0.; n * KV];
        let mut index = vec![0.; n * INDEX];
        self.k.project_many(input, 0, KV, &mut keys)?;
        self.v.project_many(input, 0, KV, &mut values)?;
        self.ik.project_many(input, 0, INDEX, &mut index)?;
        for (key, tail) in keys.chunks_exact_mut(KV).zip(index.chunks_exact_mut(INDEX)) {
            let pos = state.keys.len() / KV;
            let angles = self.angles(pos);
            for head in key.chunks_exact_mut(HEAD) {
                norm_rope(head, &self.gain_k, &angles);
            }
            self.accumulate_index(state, pos + 1, tail);
            state.keys.extend_from_slice(key);
            Self::commit_index(state, pos + 1, tail);
        }
        state.values.extend_from_slice(&values);
        Ok(())
    }

    fn accumulate_index(&self, state: &QsaState, len: usize, tail: &mut [f32]) {
        for (x, &old) in tail.iter_mut().zip(&state.tail_sum) {
            *x += old;
        }
        if len.is_multiple_of(POOL) {
            for x in tail.iter_mut() {
                *x *= 1. / POOL as f32;
            }
            norm_rope(tail, &self.gain_ik, &self.angles(len - POOL));
        }
    }

    fn commit_index(state: &mut QsaState, len: usize, tail: &[f32]) {
        if len.is_multiple_of(POOL) {
            state.pools.extend_from_slice(tail);
            state.tail_sum.fill(0.);
        } else {
            state.tail_sum.copy_from_slice(tail);
        }
    }

    /// Return the actual visible text token offsets, in physical attention order.
    pub fn step_with_selection(
        &self,
        state: &mut QsaState,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<Vec<usize>> {
        if state.layer != self.id
            || self.compact != state.compact.is_some()
            || input.len() != INPUT
            || output.len() != INPUT
        {
            return Err(invalid("QSA layer or input/output width mismatch"));
        }
        if self.compact {
            let mut rows = Vec::new();
            self.compact_panel(state, input, output, Some(&mut rows), None)?;
            return Ok(rows);
        }
        let pos = state.keys.len() / KV;
        state.reserve_tokens(1)?;
        let len = pos + 1;
        let mut qg = vec![0.; 2 * QUERY_HEADS * HEAD];
        let mut k = [0.; KV];
        let mut v = [0.; KV];
        let mut tail = [0.; INDEX];
        self.q.project(input, 0, &mut qg)?;
        self.k.project(input, 0, &mut k)?;
        self.v.project(input, 0, &mut v)?;
        self.ik.project(input, 0, &mut tail)?;
        self.accumulate_index(state, len, &mut tail);
        let angles = self.angles(pos);
        for head in qg.chunks_exact_mut(2 * HEAD) {
            norm_rope(&mut head[..HEAD], &self.gain_q, &angles);
        }
        for head in k.chunks_exact_mut(HEAD) {
            norm_rope(head, &self.gain_k, &angles);
        }
        let complete = len.is_multiple_of(POOL);

        // Up to 512 completed groups plus the unscored incomplete tail every
        // visible row is selected. Keep the key history needed for later queries.
        let rows = if len / POOL <= KEEP {
            (0..len).collect()
        } else {
            let mut iq = [0.; INDEX_HEADS * INDEX];
            self.iq.project(input, 0, &mut iq)?;
            for head in iq.chunks_exact_mut(INDEX) {
                norm_rope(head, &self.gain_iq, &angles);
            }
            let mut scores = Vec::with_capacity(len / POOL);
            for pool in state.pools.chunks_exact(INDEX) {
                scores.push(score_pool(&iq, pool));
            }
            if complete {
                scores.push(score_pool(&iq, &tail));
            }
            select_rows(&scores, len)
        };
        let mut attended = vec![0.; QUERY_HEADS * HEAD];
        let mut probabilities = Vec::with_capacity(rows.len());
        for (h, (qgate, dst)) in qg
            .chunks_exact(2 * HEAD)
            .zip(attended.chunks_exact_mut(HEAD))
            .enumerate()
        {
            let (query, gate) = qgate.split_at(HEAD);
            let base = h / (QUERY_HEADS / KV_HEADS) * HEAD;
            probabilities.clear();
            for &t in &rows {
                let key = if t == pos {
                    &k[..]
                } else {
                    &state.keys[t * KV..(t + 1) * KV]
                };
                probabilities.push(dot(query, &key[base..base + HEAD]) / (HEAD as f32).sqrt());
            }
            let peak = probabilities
                .iter()
                .fold(f32::NEG_INFINITY, |acc, &x| acc.max(x));
            let mut sum = 0.;
            for p in &mut probabilities {
                *p = (*p - peak).exp();
                sum += *p;
            }
            for (&t, &p) in rows.iter().zip(&probabilities) {
                let values = if t == pos {
                    &v[..]
                } else {
                    &state.values[t * KV..(t + 1) * KV]
                };
                let prob = p / sum;
                for (y, &e) in dst.iter_mut().zip(&values[base..base + HEAD]) {
                    *y += prob * e;
                }
            }
            crate::activation::multiply(dst, Some(gate));
        }
        self.out.project(&attended, 0, output)?;
        state.keys.extend_from_slice(&k);
        state.values.extend_from_slice(&v);
        Self::commit_index(state, len, &tail);
        Ok(rows)
    }

    // The three interleaved MRoPE axes have the same position for text. The
    // half-rotation inside the first 64 physical lanes therefore uses one phase per frequency.
    fn angles(&self, pos: usize) -> [(f32, f32); ROTARY / 2] {
        self.frequency.map(|f| (f * (pos as f32)).sin_cos())
    }

    /// Inner numerical envelope. The caller binds the checkpoint and request identities.
    pub fn snapshot(&self, state: &QsaState) -> Result<Vec<u8>> {
        if self.id != state.layer || self.compact != state.compact.is_some() {
            return Err(invalid("QSA snapshot layer mismatch"));
        }
        if let Some(h) = &state.compact {
            return h.snapshot(self.id, &state.tail_sum, self.q.device().is_some());
        }
        let pos = state.position() as usize;
        let mut out = Vec::with_capacity(HEADER + 4 * words(pos) + 32);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.id.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(pos as u64).to_le_bytes());
        let tail = if pos.is_multiple_of(POOL) {
            &[][..]
        } else {
            &state.tail_sum[..]
        };
        for data in [&state.keys[..], &state.values, &state.pools, tail] {
            for x in data {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        let checksum = Sha256::digest(&out);
        out.extend_from_slice(&checksum);
        Ok(out)
    }

    pub fn restore(&self, bytes: &[u8]) -> Result<QsaState> {
        if self.compact {
            return compact::History::restore(self.id, bytes, self.q.device());
        }
        if bytes.len() < HEADER + 32
            || &bytes[..8] != MAGIC
            || u32::from_le_bytes(bytes[8..12].try_into().unwrap()) != self.id
            || bytes[12..16] != [0; 4]
        {
            return Err(invalid("QSA snapshot header or layer mismatch"));
        }
        let n = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        if n > CONTEXT as u64 {
            return Err(invalid("QSA snapshot position out of range"));
        }
        let pos = n as usize;
        let end = HEADER + 4 * words(pos);
        if bytes.len() != end + 32 || Sha256::digest(&bytes[..end])[..] != bytes[end..] {
            return Err(invalid("QSA snapshot extent or checksum mismatch"));
        }
        if !crate::checkpoint::finite_fp32(&bytes[HEADER..end]) {
            return Err(invalid("nonfinite legacy QSA snapshot"));
        }
        let mut values = bytes[HEADER..end]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        let keys = values.by_ref().take(pos * KV).collect();
        let history_values = values.by_ref().take(pos * KV).collect();
        let pools = values.by_ref().take(pos / POOL * INDEX).collect();
        let mut tail_sum = [0.; INDEX];
        if !pos.is_multiple_of(POOL) {
            for (x, v) in tail_sum.iter_mut().zip(values) {
                *x = v;
            }
        }
        Ok(QsaState {
            compact: None,
            layer: self.id,
            keys,
            values: history_values,
            pools,
            tail_sum,
        })
    }
}

fn words(pos: usize) -> usize {
    2 * pos * KV + pos / POOL * INDEX + usize::from(!pos.is_multiple_of(POOL)) * INDEX
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm_rope(head: &mut [f32], gain: &[f32], angles: &[(f32, f32); ROTARY / 2]) {
    let scale = (dot(head, head) / head.len() as f32 + 1e-6).sqrt().recip();
    for (x, &g) in head.iter_mut().zip(gain) {
        *x = *x * scale * g;
    }
    let (lo, hi) = head[..ROTARY].split_at_mut(ROTARY / 2);
    for ((a, b), &(sin, cos)) in lo.iter_mut().zip(hi).zip(angles) {
        let (x, y) = (*a, *b);
        *a = x * cos - y * sin;
        *b = y * cos + x * sin;
    }
}

fn score_pool(query: &[f32], pool: &[f32]) -> f32 {
    query
        .chunks_exact(INDEX)
        .map(|q| dot(q, pool).max(0.))
        .sum::<f32>()
        / (INDEX as f32).sqrt()
}

fn select_rows(scores: &[f32], length: usize) -> Vec<usize> {
    let mut ranks: Vec<_> = (0..scores.len()).collect();
    if ranks.len() > KEEP {
        // Equal index scores prefer the earliest group deterministically.
        ranks.select_nth_unstable_by(KEEP, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        ranks.truncate(KEEP);
        ranks.sort_unstable();
    }
    let mut rows = Vec::with_capacity(POOL * ranks.len() + length % POOL);
    for g in ranks {
        rows.extend(g * POOL..(g + 1) * POOL);
    }
    rows.extend(length / POOL * POOL..length);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserving_across_a_pool_boundary_preserves_the_observed_prefix() {
        let mut s = QsaState {
            compact: None,
            layer: 3,
            keys: vec![2.; 3 * KV],
            values: vec![4.; 3 * KV],
            pools: Vec::new(),
            tail_sum: [3.; INDEX],
        };
        assert!(s.reserve_tokens(usize::MAX).is_err());
        s.reserve_tokens(2).unwrap();
        assert!(s.keys.capacity() >= 5 * KV && s.values.capacity() >= 5 * KV);
        assert!(s.pools.capacity() >= INDEX && s.pools.is_empty());
        assert_eq!(s.position(), 3);
        assert!(s.keys.iter().all(|&x| x == 2.) && s.values.iter().all(|&x| x == 4.));
        assert_eq!(s.tail_sum, [3.; INDEX]);
    }

    #[test]
    fn complete_groups_use_budget_and_incomplete_tail_is_always_visible() {
        let full = vec![1.; KEEP];
        assert_eq!(select_rows(&full, 2051), (0..2051).collect::<Vec<_>>());
        let mut over = vec![1.; KEEP + 1];
        over[5] = -2.;
        let selected = select_rows(&over, 2055);
        assert_eq!(selected.len(), 2051);
        assert!((20..24).all(|i| !selected.contains(&i)));
        assert_eq!(&selected[selected.len() - 3..], &[2052, 2053, 2054]);
        // At a cutoff tie the implementation makes a stable, reproducible choice.
        let tied = select_rows(&vec![1.; KEEP + 1], 2052);
        assert_eq!(tied, (0..2048).collect::<Vec<_>>());
    }

    #[test]
    fn partial_rotary_pairs_two_halves_and_preserves_normalized_suffix() {
        for width in [HEAD, INDEX] {
            let mut lanes = vec![1.; width];
            let gains = vec![2.; width];
            norm_rope(&mut lanes, &gains, &[(1., 0.); ROTARY / 2]);
            let expected = (1f32 + 1e-6).sqrt().recip() * 2.;
            assert!(lanes[..ROTARY / 2].iter().all(|&x| x == -expected));
            assert!(lanes[ROTARY / 2..].iter().all(|&x| x == expected));
        }
    }
}
