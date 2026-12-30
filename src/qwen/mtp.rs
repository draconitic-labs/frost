//! Qwen4's trained single NextN block. A committed input is paired with the
//! PREVIOUS target residual. Only positions inside a proposal chain use the
//! predictor's own output in place of a trunk residual.
use super::{Block, CHANNELS, EPS, ExpertOrder, HIDDEN, Mixer, tensor};
use crate::format::invalid;
use crate::qsa::{QsaLayer, QsaState};
use crate::sampling::TopKPolicy;
use crate::weights::{Tensor, Weights};
use std::{collections::VecDeque, io::Result, sync::Arc};

const LAYER: usize = 40;
pub(super) const RECENT: usize = 16;
const PRIVATE_CONTEXT: usize = 64;

// Library requests follow model activation by default. Serving pins an
// explicit choice per request, including requests restored from shared prefixes.
#[derive(Clone, Default)]
pub(super) struct MtpCapture {
    enabled: Option<bool>,
    history: Option<Box<MtpHistory>>,
}

impl MtpCapture {
    pub(super) fn enabled(&self, model_enabled: bool) -> bool {
        model_enabled && self.enabled.unwrap_or(true)
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = Some(enabled);
        if !enabled {
            self.history = None;
        }
    }

    pub(super) fn history(&mut self) -> Option<&mut MtpHistory> {
        self.history.as_deref_mut()
    }

    pub(super) fn capture(
        &mut self,
        model_enabled: bool,
        first: bool,
        ids: &[u32],
        residual: &[f32],
    ) {
        if self.enabled(model_enabled) {
            self.history
                .get_or_insert_with(Default::default)
                .capture(first, ids, residual);
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct MtpHistory {
    carry: Option<Arc<[f32]>>,
    recent: VecDeque<(u32, Arc<[f32]>)>,
    cached: Option<QsaState>,
    pending: usize,
}

impl MtpHistory {
    pub(super) fn capture(&mut self, first: bool, ids: &[u32], residual: &[f32]) {
        debug_assert_eq!(ids.len() * CHANNELS, residual.len());
        // Wide prompt panels overwrite the entire private suffix. Seed it
        // with the immediately preceding trunk residual and rebase lazily.
        let skip = ids.len().saturating_sub(RECENT);
        if skip > 0 {
            self.recent.clear();
            self.cached = None;
            self.pending = 0;
            self.carry = Some(Arc::from(&residual[(skip - 1) * CHANNELS..skip * CHANNELS]));
        } else if first {
            self.carry = Some(vec![0.; CHANNELS].into());
        }
        for (&id, row) in ids[skip..]
            .iter()
            .zip(residual[skip * CHANNELS..].chunks_exact(CHANNELS))
        {
            if let Some(previous) = self.carry.replace(Arc::from(row)) {
                if self.recent.len() == RECENT {
                    self.recent.pop_front();
                }
                self.recent.push_back((id, previous));
                self.pending += 1;
            }
        }
    }

    fn reusable(&self, depth: usize) -> bool {
        self.pending <= self.recent.len()
            && self
                .cached
                .as_ref()
                .is_some_and(|s| s.position() as usize + self.pending + depth <= PRIVATE_CONTEXT)
    }
}

pub(super) struct Mtp<'a> {
    embedding: Tensor<'a>,
    pub(super) output: Tensor<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    projection: Tensor<'a>,
    block: Block<'a, QsaLayer<'a>>,
    head: Mixer<'a>,
}

fn norm(values: &mut [f32], gain: &[f32]) {
    let mean = values.iter().map(|x| x * x).sum::<f32>() / values.len() as f32;
    let inv = (mean + EPS).sqrt().recip();
    for (x, &g) in values.iter_mut().zip(gain) {
        *x = (*x * inv) * g;
    }
}

fn fuse(mut e: Vec<f32>, h: &[f32], enorm: &[f32], hnorm: &[f32]) -> Vec<f32> {
    norm(&mut e, enorm);
    // The trained hnorm spans all four streams, unlike the HC mixer's
    // per-stream normalizations. Each row concatenates [e ; h_stream].
    let mut h = h.to_vec();
    norm(&mut h, hnorm);
    let mut input = Vec::with_capacity(2 * CHANNELS);
    for stream in h.chunks_exact(HIDDEN) {
        input.extend_from_slice(&e);
        input.extend_from_slice(stream);
    }
    input
}

impl<'a> Mtp<'a> {
    pub(super) fn open(weights: &Weights<'a>) -> Result<Self> {
        let get = |name: &str, dims: &[usize]| {
            tensor(weights, &format!("blk.{LAYER}.nextn.{name}.weight"), dims)
        };
        let gain = |name, width| -> Result<Vec<f32>> {
            let mut values = vec![0.; width];
            get(name, &[width])?.row(0, &mut values)?;
            Ok(values)
        };
        Ok(Self {
            embedding: weights.tensor("token_embd.weight")?,
            output: weights.tensor("output.weight")?,
            enorm: gain("enorm", HIDDEN)?,
            hnorm: gain("hnorm", CHANNELS)?,
            projection: get("eh_proj", &[2 * HIDDEN, HIDDEN])?,
            block: Block::open(weights, LAYER, QsaLayer::open_mtp(weights)?)?,
            head: Mixer::head(weights, "blk.40.nextn.hc_head")?,
        })
    }

    fn project<'h>(
        &self,
        rows: impl ExactSizeIterator<Item = (u32, &'h [f32])>,
    ) -> Result<Vec<f32>> {
        let mut panel = vec![0.; rows.len() * CHANNELS];
        let mut input = Vec::with_capacity(2 * panel.len());
        for (id, h) in rows {
            let mut e = vec![0.; HIDDEN];
            self.embedding.row(id as usize, &mut e)?;
            input.extend(fuse(e, h, &self.enorm, &self.hnorm));
        }
        self.projection
            .project_many(&input, 0, HIDDEN, &mut panel)?;
        Ok(panel)
    }

    fn prepare(&self, history: &mut MtpHistory, depth: usize) -> Result<QsaState> {
        // Catch up lazily, after the target has committed. A long gap or full
        // private window rebases a short contiguous suffix at local position 0.
        let (mut state, start) = if history.reusable(depth) {
            (
                history.cached.take().unwrap(),
                history.recent.len() - history.pending,
            )
        } else {
            (self.block.attention.state(), 0)
        };
        state.reserve_tokens(history.recent.len() - start + depth)?;
        // Committed residuals are known. Build all missing K/V together
        // without computing queries, attention or unused output projections.
        if start < history.recent.len() {
            let rows = history
                .recent
                .iter()
                .skip(start)
                .map(|(id, h)| (*id, h.as_ref()));
            let panel = self.project(rows)?;
            let mix = self
                .block
                .attn_mix
                .mix(&panel, &mut None, LAYER, "mtp_attn_norm")?;
            self.block.attention.append_mtp(&mut state, &mix.input)?;
        }
        history.pending = 0;
        history.cached = Some(state.clone());
        Ok(state)
    }

    pub(super) fn propose(
        &self,
        history: &mut MtpHistory,
        anchor: u32,
        depth: usize,
        order: ExpertOrder,
        mut sample: impl FnMut(&[f32], usize) -> Result<(u32, bool)>,
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(depth);
        if depth == 0 {
            return Ok(ids);
        }
        let mut branch = self.prepare(history, depth)?;
        let mut h = history
            .carry
            .as_deref()
            .ok_or_else(|| invalid("missing MTP carry"))?
            .to_vec();
        let mut token = anchor;
        for i in 0..depth {
            h = self.project(std::iter::once((token, &h[..])))?;
            self.block.run(
                &mut h,
                None,
                order,
                LAYER,
                &mut None,
                &mut [],
                0..0,
                |x, y| self.block.attention.step(&mut branch, x, y),
            )?;
            let mixed = self.head.mix(&h, &mut None, LAYER, "mtp_head_norm")?;
            let (id, terminal) = sample(&mixed.input, i)?;
            ids.push(id);
            if terminal {
                break;
            }
            token = id;
        }
        Ok(ids)
    }
}

pub(super) struct DraftHead<'a> {
    output: Tensor<'a>,
    ids: Option<Vec<u32>>,
    pub(super) policy: TopKPolicy,
}

impl<'a> DraftHead<'a> {
    pub(super) fn new(
        output: Tensor<'a>,
        candidates: Option<&[u32]>,
        policy: TopKPolicy,
    ) -> Result<Self> {
        let vocab = output.dims()[1];
        let mut ids = candidates.map(<[u32]>::to_vec);
        if let Some(ids) = &mut ids {
            ids.sort_unstable();
            if ids.is_empty()
                || ids[ids.len() - 1] as usize >= vocab
                || ids.windows(2).any(|pair| pair[0] == pair[1])
            {
                return Err(invalid(
                    "MTP candidate IDs must be unique, nonempty and in range",
                ));
            }
        }
        let k = policy.k().min(ids.as_ref().map_or(vocab, Vec::len));
        let policy = TopKPolicy::new(
            k,
            policy.temperature(),
            policy.seed() ^ u64::from_le_bytes(*b"q4-mtp01"),
        )?;
        Ok(Self {
            output,
            ids,
            policy,
        })
    }

    pub(super) fn sample(&self, hidden: &[f32], position: u64) -> Result<u32> {
        let Some(ids) = &self.ids else {
            let mut scores = vec![0.; self.output.dims()[1]];
            self.output.project(hidden, 0, &mut scores)?;
            return self.policy.select_logits(&scores, position);
        };
        let mut scores = vec![0.; ids.len()];
        let mut start = 0;
        while start < ids.len() {
            let mut end = start + 1;
            while end < ids.len() && ids[end] == ids[end - 1] + 1 {
                end += 1;
            }
            // Every range directly borrows original immutable GGUF rows.
            self.output
                .project(hidden, ids[start] as usize, &mut scores[start..end])?;
            start = end;
        }
        Ok(ids[self.policy.select_logits(&scores, position)? as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_capture_override_isolates_model_activation_and_forks() {
        let mut library = MtpCapture::default();
        let row = vec![1.; CHANNELS];
        library.capture(false, true, &[10], &row);
        assert!(library.history().is_none());
        // Existing library requests still observe a proposer enabled later.
        library.capture(true, true, &[10], &row);
        assert_eq!(library.history().unwrap().carry.as_ref().unwrap()[0], 1.);

        let mut unrelated = library.clone();
        unrelated.set_enabled(false);
        assert!(unrelated.history().is_none());
        assert!(!unrelated.enabled(true));
        unrelated.capture(true, false, &[11], &row);
        assert!(unrelated.history().is_none());
        let mut fork = unrelated.clone();
        fork.capture(true, false, &[12], &row);
        assert!(fork.history().is_none());
        // Disabling a reused request never releases another request's carry.
        assert_eq!(library.history().unwrap().carry.as_ref().unwrap()[0], 1.);
    }

    #[test]
    fn capture_opt_in_waits_for_real_carry_after_restore_or_disable() {
        let mut restored = MtpCapture::default();
        restored.set_enabled(true);
        assert!(restored.history().is_none());
        restored.capture(false, false, &[7], &vec![4.; CHANNELS]);
        assert!(restored.history().is_none());
        restored.capture(true, false, &[7], &vec![4.; CHANNELS]);
        let history = restored.history().unwrap();
        assert_eq!(history.carry.as_ref().unwrap()[0], 4.);
        assert!(history.recent.is_empty());
        restored.capture(true, false, &[8], &vec![5.; CHANNELS]);
        let history = restored.history().unwrap();
        assert_eq!(history.recent[0].0, 8);
        assert_eq!(history.recent[0].1[0], 4.);
        restored.set_enabled(true);
        assert_eq!(restored.history().unwrap().carry.as_ref().unwrap()[0], 5.);
        restored.set_enabled(false);
        restored.set_enabled(true);
        assert!(restored.history().is_none());
    }

    #[test]
    fn request_capture_keeps_only_committed_speculative_rows() {
        let mut parent = MtpCapture::default();
        parent.set_enabled(true);
        parent.capture(true, true, &[10], &vec![1.; CHANNELS]);
        let window = [11, 12, 13, 14, 15];
        let rows: Vec<_> = (2..=6)
            .flat_map(|n| std::iter::repeat_n(n as f32, CHANNELS))
            .collect();
        for keep in 1..=window.len() {
            let mut candidate = parent.clone();
            assert!(candidate.enabled(true));
            candidate.capture(true, false, &window[..keep], &rows[..keep * CHANNELS]);
            let history = candidate.history().unwrap();
            assert_eq!(history.carry.as_ref().unwrap()[0], (keep + 1) as f32);
            assert_eq!(history.recent.back().unwrap().0, window[keep - 1]);
            assert_eq!(history.recent.back().unwrap().1[0], keep as f32);
            let mut disabled = parent.clone();
            disabled.set_enabled(false);
            assert!(!disabled.enabled(true));
            disabled.capture(true, false, &window[..keep], &rows[..keep * CHANNELS]);
            assert!(disabled.history().is_none());
        }
        assert_eq!(parent.history().unwrap().carry.as_ref().unwrap()[0], 1.);
    }

    #[test]
    fn capture_shifts_pairs_across_panels_and_isolates_rejected_rows() {
        let mut history = MtpHistory::default();
        history.capture(true, &[10], &vec![1.; CHANNELS]);
        history.capture(false, &[11], &vec![2.; CHANNELS]);
        assert_eq!(history.recent[0].1[0], 0.);
        assert_eq!(history.recent[1].1[0], 1.);
        let window = [12, 13, 14, 15, 16];
        let rows: Vec<_> = (3..=7)
            .flat_map(|n| std::iter::repeat_n(n as f32, CHANNELS))
            .collect();
        for keep in 1..=window.len() {
            let mut provisional = history.clone();
            provisional.capture(false, &window, &rows);
            let mut accepted = history.clone();
            accepted.capture(false, &window[..keep], &rows[..keep * CHANNELS]);
            assert_eq!(accepted.carry.as_ref().unwrap()[0], (keep + 2) as f32);
            assert_eq!(accepted.recent.back().unwrap().0, window[keep - 1]);
            assert_eq!(accepted.recent.back().unwrap().1[0], (keep + 1) as f32);
            assert_eq!(provisional.carry.as_ref().unwrap()[0], 7.);
            assert_eq!(history.carry.as_ref().unwrap()[0], 2.);
        }
    }

    #[test]
    fn restored_history_waits_for_a_real_carry_and_remains_bounded() {
        let mut history = MtpHistory::default();
        history.capture(false, &[7], &vec![4.; CHANNELS]);
        assert!(history.recent.is_empty());
        history.capture(false, &[8], &vec![5.; CHANNELS]);
        assert_eq!(history.recent[0].1[0], 4.);
        history.capture(false, &[9; RECENT], &vec![6.; CHANNELS * RECENT]);
        assert_eq!(history.recent.len(), RECENT);
        assert_eq!(history.recent[0].1[0], 5.);
        assert!(!history.reusable(4));
    }

    #[test]
    fn fusion_uses_one_hidden_rms_and_repeats_normalized_embedding_first() {
        let mut h = vec![0.; CHANNELS];
        h[..HIDDEN].fill(2.);
        let joined = fuse(vec![3.; HIDDEN], &h, &vec![4.; HIDDEN], &vec![5.; CHANNELS]);
        assert_eq!(joined.len(), CHANNELS * 2);
        for (i, pair) in joined.chunks_exact(2 * HIDDEN).enumerate() {
            let expected = if i == 0 { 10. } else { 0. };
            assert!(pair[..HIDDEN].iter().all(|v| (*v - 4.).abs() < 1e-5));
            assert!(pair[HIDDEN..].iter().all(|v| (*v - expected).abs() < 1e-5));
        }
    }

    #[test]
    fn reduced_sampling_maps_ties_to_original_ids_and_separates_draws() -> Result<()> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.push(b'w');
        bytes.extend(2u32.to_le_bytes());
        for n in [2u64, 7] {
            bytes.extend(n.to_le_bytes());
        }
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        for score in [0f32, 2., 3., 70., 0., 3., 1.] {
            bytes.extend(score.to_le_bytes());
            bytes.extend(0f32.to_le_bytes());
        }
        let output = Weights::open(&bytes)?.tensor("w")?;
        let policy = TopKPolicy::new(1, 0., 35)?;
        let full = DraftHead::new(output, None, policy)?;
        assert_eq!(full.sample(&[1., 0.], 12)?, 3);
        let reduced = DraftHead::new(output, Some(&[5, 2, 1]), policy)?;
        assert_eq!(reduced.sample(&[1., 0.], 12)?, 2);
        assert_ne!(reduced.policy.seed(), policy.seed());
        for bad in [&[][..], &[1, 1], &[7]] {
            assert!(DraftHead::new(output, Some(bad), policy).is_err());
        }
        Ok(())
    }
}
