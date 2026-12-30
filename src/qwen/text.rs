pub(crate) mod admission;
mod image;
mod progressive;
pub use progressive::ProgressiveHeadStats;

use super::mtp::{Mtp, MtpCapture};
use super::routes::{History as RouteHistory, Mask, RouteStats};
use super::{
    Block, CHANNELS, Checkpoint, Execution, ExpertOrder, HIDDEN, LAYERS, Mixer, ModelIdentity,
    PANEL, Prefix, PrefixState, Trace, observe, tensor,
};
use crate::delta::{DeltaLayer, DeltaProgram, DeltaState};
use crate::format::invalid;
use crate::greedy::exact_greedy;
use crate::qsa::{QsaLayer, QsaState};
use crate::sampling::TopKPolicy;
use crate::weights::{Tensor, Weights};
use sha2::Digest;
use std::io::Result;

pub(crate) const DEPTH: usize = 40;
pub(crate) const CONTEXT: u64 = 1_048_576;

enum Attention<'a> {
    Delta(Box<DeltaLayer<'a>>),
    Sparse(Box<QsaLayer<'a>>),
}
enum History {
    Delta(DeltaState),
    Sparse(Box<QsaState>),
}

impl History {
    fn position(&self) -> u64 {
        match self {
            Self::Delta(s) => s.position(),
            Self::Sparse(s) => s.position(),
        }
    }
}

/// Select what the caller needs from the vocabulary head on an unpadded request.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScoreRows {
    All,
    Last,
    /// Save precisely the same final greedy choice as Last. No score buffer is required.
    Greedy,
    Deferred,
}

pub struct TextModel<'a> {
    program: DeltaProgram,
    cuda: Vec<admission::Stage<'a>>,
    pub(crate) host_working_set: usize,
    prefix: Prefix<'a>,
    tail: Vec<Block<'a, Attention<'a>>>,
    head: Mixer<'a>,
    output: Tensor<'a>,
    progressive: Option<Box<progressive::Head<'a>>>,
    mtp: Option<Box<Mtp<'a>>>,
}

pub struct TextRequest {
    prefix: PrefixState,
    tail: Vec<History>,
    hidden: Vec<f32>,
    greedy: Option<u32>,
    // Only the proposer reads this private suffix. Target snapshots omit it.
    mtp: MtpCapture,
    routes: Option<Box<RouteHistory>>,
}

/// Temporary data for exactly one private decode panel. In layer order,
/// save only overwritten convolution frames or unfinished index sums.
/// The drafter and router history observe only the eventual committed cut.
struct Window {
    cuts: [Vec<f32>; DEPTH],
    hidden: Vec<f32>,
    residual: Vec<f32>,
    masks: Vec<Mask>,
}

impl TextRequest {
    pub fn position(&self) -> u64 {
        self.prefix.position()
    }
    /// Bounded routing observations are enabled by default for native
    /// requests. They are independent of numerical state and start empty on restore.
    pub fn route_stats(&self) -> Option<RouteStats> {
        self.routes.as_deref().map(RouteHistory::stats)
    }

    /// Disabling observation releases the masks and clears all counters.
    pub fn set_route_tracking(&mut self, enabled: bool) {
        if enabled {
            self.routes.get_or_insert_with(Default::default);
        } else {
            self.routes = None;
        }
    }

    pub(crate) fn set_mtp_capture(&mut self, enabled: bool) {
        self.mtp.set_enabled(enabled);
    }

    pub(crate) fn device_bytes(&self) -> usize {
        self.prefix
            .delta
            .iter()
            .map(DeltaState::device_bytes)
            .sum::<usize>()
            + self
                .tail
                .iter()
                .map(|s| match s {
                    History::Delta(d) => d.device_bytes(),
                    History::Sparse(s) => s.device_bytes(),
                })
                .sum::<usize>()
    }
    pub(crate) fn automatic_inputs(&self, requested: usize) -> usize {
        self.prefix.delta[0].automatic_inputs(requested)
    }

    pub(crate) fn begin_decode(&mut self) {
        for d in &mut self.prefix.delta {
            d.begin_decode();
        }
        for history in &mut self.tail {
            if let History::Delta(d) = history {
                d.begin_decode();
            }
        }
    }

    fn valid_schedule(&self, program: DeltaProgram) -> bool {
        let first = &self.prefix.delta[0];
        first.program() == program
            && first.position() == self.position()
            && self.prefix.delta[1].same_schedule(first)
            && self.tail.iter().all(|s| match s {
                History::Delta(d) => d.same_schedule(first),
                History::Sparse(s) => s.position() == self.position(),
            })
    }
    pub(crate) fn fork(&self) -> Result<Self> {
        let p = &self.prefix;
        let prefix = PrefixState {
            identity: p.identity,
            id: p.id,
            position: p.position,
            tokens: p.tokens.clone(),
            delta: [p.delta[0].fork()?, p.delta[1].fork()?],
            ple: p.ple.clone(),
        };
        let tail = self
            .tail
            .iter()
            .map(|s| {
                Ok(match s {
                    History::Delta(d) => History::Delta(d.fork()?),
                    History::Sparse(s) => History::Sparse(s.clone()),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            prefix,
            tail,
            hidden: self.hidden.clone(),
            greedy: None,
            mtp: self.mtp.clone(),
            routes: self.routes.clone(),
        })
    }
    pub(crate) fn forget_choice(&mut self) {
        self.greedy = None;
    }
    pub fn ready_token(&self) -> Option<u32> {
        self.greedy
    }
}

fn greedy(scores: &[f32]) -> Result<u32> {
    let mut best = 0;
    for (i, &value) in scores.iter().enumerate() {
        if !value.is_finite() {
            return Err(invalid("nonfinite text logit"));
        }
        if value > scores[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

impl<'a> TextModel<'a> {
    pub(crate) fn native(&self) -> bool {
        self.program != DeltaProgram::Legacy
    }
    pub(crate) fn state_budget(&self, positions: usize) -> usize {
        admission::host_budget(self.program, positions, !self.cuda.is_empty())
    }

    pub fn open(
        body: &'a [u8],
        table: &'a [u8],
        identity: ModelIdentity,
        lexical_slots: usize,
    ) -> Result<Self> {
        Self::open_on(
            body,
            table,
            identity,
            lexical_slots,
            None,
            None,
            DeltaProgram::Legacy,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_on(
        body: &'a [u8],
        table: &'a [u8],
        identity: ModelIdentity,
        lexical_slots: usize,
        device: Option<&'a crate::device::Device>,
        split: Option<(usize, &'a crate::device::Device)>,
        program: DeltaProgram,
        portable: Option<(&'a crate::vulkan::Experts, std::ops::Range<usize>)>,
    ) -> Result<Self> {
        if split.is_some_and(|(at, _)| !(LAYERS..DEPTH).contains(&at)) {
            return Err(invalid(
                "Qwen4 split must keep the two lexical layers together and both stages nonempty",
            ));
        }
        let mut weights = Weights::open(body)?.on_device(device);
        let mut prefix = Prefix::from_weights(body, table, identity, lexical_slots, &weights)?;
        for block in &mut prefix.blocks {
            block.attention.set_program(program);
        }
        let mut tail = Vec::with_capacity(DEPTH - LAYERS);
        for layer in LAYERS..DEPTH {
            // Bound tensor views keep their executor. Subsequent views, including
            // the output head, inherit the second stage's independent cache.
            if let Some((at, peer)) = split
                && layer == at
            {
                weights = weights.on_device(Some(peer));
            }
            let attention = if layer % 4 == 3 {
                Attention::Sparse(Box::new(if program == DeltaProgram::Legacy {
                    QsaLayer::open(&weights, layer)?
                } else {
                    QsaLayer::open_compact(&weights, layer)?
                }))
            } else {
                let mut attention = DeltaLayer::open(&weights, layer)?;
                attention.set_program(program);
                Attention::Delta(Box::new(attention))
            };
            tail.push(Block::open(&weights, layer, attention)?);
        }
        if let Some((device, layers)) = portable {
            if layers.is_empty() || layers.end > DEPTH {
                return Err(invalid("invalid Vulkan layer range"));
            }
            for layer in layers {
                let moe = if layer < LAYERS {
                    &mut prefix.blocks[layer].moe
                } else {
                    &mut tail[layer - LAYERS].moe
                };
                moe.on_vulkan(device)?;
            }
        }
        let mut output = tensor(
            &weights,
            "output.weight",
            &[HIDDEN, prefix.embedding.dims()[1]],
        )?;
        // A rescan of a few rows may fit when the full head does not.
        // Keep both on the same executor for oversized native heads.
        if let Some(cap) = output.device().and_then(|gpu| gpu.native_weight_limit())
            && output.bank().data.len() > cap
        {
            output = output.on_host();
        }
        let peak = admission::working_set(weights.layouts(), &(0..DEPTH)).peak;
        for block in &mut tail {
            block.moe.allow_pair(peak);
        }
        let cuda = admission::stages(&weights, device, split, program, output.dims()[1]);
        Ok(Self {
            program,
            cuda,
            host_working_set: admission::host_working_set(peak, output.dims()[1]),
            prefix,
            tail,
            head: Mixer::head(&weights, "output_hc")?,
            output,
            progressive: None,
            mtp: None,
        })
    }

    /// Reuse the target's immutable mapping and its bounded device cache.
    /// Keep the host execution path for host heads and small grants.
    pub(crate) fn enable_mtp(&mut self, body: &'a [u8]) -> Result<()> {
        if self.mtp.is_some() {
            return Ok(());
        }
        let weights = Weights::open(body)?;
        if !self.native()
            || self.prefix.vocab as usize != self.vocabulary()
            || !std::ptr::eq(
                weights.tensor("output.weight")?.bank().data,
                self.output.bank().data,
            )
        {
            return Err(invalid("MTP requires this native Qwen4 model's mapping"));
        }
        let device = self.output.device().filter(|gpu| {
            let peak = admission::working_set(weights.layouts(), &(DEPTH..DEPTH + 1)).peak;
            gpu.native_weight_limit().is_some()
                && gpu.cache_limit() >= peak + self.output.bank().data.len()
        });
        self.mtp = Some(Box::new(Mtp::open(&weights.on_device(device))?));
        Ok(())
    }

    /// A restored target has no private carry yet. The next actual target
    /// advance captures it, so the first proposal request can return empty.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn propose_mtp(
        &self,
        state: &mut TextRequest,
        anchor: u32,
        count: usize,
        policy: TopKPolicy,
        order: ExpertOrder,
        candidates: Option<&[u32]>,
        mut sampling: Option<crate::sampling::processed::DraftSampling<'_>>,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| invalid("MTP not enabled"))?;
        if state.prefix.identity != self.prefix.identity
            || count > 4
            || anchor as usize >= self.vocabulary()
        {
            return Err(invalid("invalid MTP request, depth or anchor"));
        }
        let head = super::mtp::DraftHead::new(mtp.output.on_host(), candidates, policy)?;
        let draft_policy = head.policy;
        let position = state.position();
        let Some(history) = state.mtp.history() else {
            return Ok(Vec::new());
        };
        mtp.propose(history, anchor, count, order, |hidden, step| {
            let pos = position + step as u64 + 1;
            if let Some(chat) = sampling.as_mut() {
                debug_assert!(candidates.is_none());
                let ranked = self.ranked_hidden(hidden, draft_policy.k())?;
                let proposal =
                    crate::sampling::processed::Proposal::new(&ranked, draft_policy, pos, chat.ops);
                let id = proposal.id;
                chat.laws.push(proposal);
                Ok((id, stop(id) || chat.markers.contains(&id)))
            } else {
                let id = head.sample(hidden, pos)?;
                Ok((id, stop(id)))
            }
        })
    }

    pub fn vocabulary(&self) -> usize {
        self.output.dims()[1]
    }

    pub fn request(&self, id: u128, journal: bool) -> TextRequest {
        let tail = self
            .tail
            .iter()
            .map(|b| match &b.attention {
                Attention::Delta(layer) => History::Delta(if journal {
                    layer.state_with_journal()
                } else {
                    layer.state()
                }),
                Attention::Sparse(layer) => History::Sparse(Box::new(layer.state())),
            })
            .collect();
        TextRequest {
            prefix: self.prefix.request(id, journal),
            tail,
            hidden: Vec::new(),
            greedy: None,
            mtp: Default::default(),
            routes: self.native().then(Default::default),
        }
    }

    /// A deferred request retains the last mixed hidden vector. A subsequent call to
    /// scores recovers the current distribution without replaying any decoder block.
    pub fn run(
        &mut self,
        state: &mut TextRequest,
        tokens: &[u32],
        rows: ScoreRows,
        out: &mut [f32],
        order: ExpertOrder,
        trace: Option<&mut Trace<'_>>,
    ) -> Result<Execution> {
        self.run_capturing(state, tokens, rows, out, order, trace, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn run_capturing(
        &mut self,
        state: &mut TextRequest,
        tokens: &[u32],
        rows: ScoreRows,
        out: &mut [f32],
        order: ExpertOrder,
        mut trace: Option<&mut Trace<'_>>,
        mut capture: Option<&mut Window>,
    ) -> Result<Execution> {
        let vocab = self.vocabulary();
        let count = match rows {
            ScoreRows::All => tokens.len(),
            ScoreRows::Last => usize::from(!tokens.is_empty()),
            ScoreRows::Deferred | ScoreRows::Greedy => 0,
        };
        if state.prefix.identity != self.prefix.identity
            || state.prefix.delta[0].program() != self.program
            || count.checked_mul(vocab) != Some(out.len())
            || capture
                .as_ref()
                .is_some_and(|_| !self.native() || !(1..=5).contains(&tokens.len()))
            || state
                .position()
                .checked_add(tokens.len() as u64)
                .is_none_or(|p| p > CONTEXT)
            || tokens.iter().any(|&id| id >= self.prefix.vocab)
        {
            return Err(invalid(
                "invalid text request, token, output extent or context",
            ));
        }
        // Report a recoverable KV capacity error before any layer advances this request.
        for history in &mut state.tail {
            if let History::Sparse(s) = history {
                s.reserve_tokens(tokens.len())?;
            }
        }
        let all = rows == ScoreRows::All || capture.is_some();
        // Every persistent attention write survives. The final block's
        // queries also serve the last PANEL router observations.
        let last_only = self.native() && !all && trace.is_none();
        let need_suffix = state.mtp.enabled(self.mtp.is_some());
        // Advance adjacent prompt panels through a layer before moving on.
        // The lexical pair and sparse attention still split at 16 rows.
        // DeltaNet keeps its absolute 64-row fold and 16-row CUDA tiles.
        // Scoring, verification, traces and cache-dependent routing keep
        // their old panel boundaries and observable order.
        let panel = if tokens.len() > PANEL
            && last_only
            && !self.cuda.is_empty()
            && order == ExpertOrder::Batched
            && state.prefix.delta[0].prompt_end().is_none()
            && self.prefix.blocks.iter().all(|b| b.moe.fixed_executor())
            && self.tail.iter().all(|b| b.moe.fixed_executor())
        {
            use crate::delta::native::GRID;
            if tokens.len().is_multiple_of(2 * GRID)
                && self.tail.iter().any(|b| b.moe.has_portable())
            {
                2 * GRID
            } else {
                GRID
            }
        } else {
            PANEL
        };
        let mut stats = Execution::default();
        let mut masks = if state.routes.is_some() {
            vec![Mask::EMPTY; tokens.len().min(panel)]
        } else {
            Vec::new()
        };
        for (i, ids) in tokens.chunks(panel).enumerate() {
            masks.truncate(ids.len());
            let start = i * panel;
            let last = start + ids.len() == tokens.len();
            let mut residual = vec![0.0; ids.len() * CHANNELS];
            let first = self.prefix.run_observed(
                &mut state.prefix,
                ids,
                &mut residual,
                order,
                trace.as_deref_mut(),
                &mut masks,
                capture.as_mut().map(|c| &mut c.cuts[..LAYERS]),
            )?;
            stats.routed_assignments += first.routed_assignments;
            stats.routed_calls += first.routed_calls;
            stats.embedding_reads += first.embedding_reads;
            stats.lexical_reads += first.lexical_reads;
            // The terminal block always restores the full host view before
            // producing a score or saving a speculative residual cut.
            let mut stored = if (ids.len() <= 5 || ids.len() >= crate::delta::native::GRID)
                && self.cuda.len() == 1
                && trace.is_none()
                && let Some(d) = self.tail[0].attn_mix.down_inject.device()
                && self
                    .tail
                    .iter()
                    .all(|b| b.attn_mix.supports_grid(d) && b.ffn_mix.supports_grid(d))
            {
                d.begin_residual(&residual)?
            } else {
                None
            };
            for (offset, (block, history)) in self.tail.iter().zip(&mut state.tail).enumerate() {
                let layer = LAYERS + offset;
                if layer + 1 == DEPTH
                    && let Some(device) = stored.take()
                {
                    device.finish(&mut residual)?;
                }
                observe(&mut trace, layer, "in", &residual);
                let terminal = last_only && layer + 1 == DEPTH && block.moe.fixed_executor();
                // The two GPUs may overlap consecutive 64-row grids.
                // All other blocks, including terminal queries, retain
                // their original projection and journal boundaries.
                let batch = if !terminal && block.moe.has_portable() {
                    panel
                } else {
                    crate::delta::native::GRID
                };
                let mut rest = residual.as_mut_slice();
                let mut pending = masks.as_mut_slice();
                while !rest.is_empty() {
                    let n = batch.min(rest.len() / CHANNELS);
                    let live = stored
                        .as_ref()
                        .map(|x| x.at(ids.len() - rest.len() / CHANNELS));
                    let (slice, remaining) = rest.split_at_mut(n * CHANNELS);
                    rest = remaining;
                    let (masks, remaining) = pending.split_at_mut(n.min(pending.len()));
                    pending = remaining;
                    let mut cut = capture.as_mut().map(|c| &mut c.cuts[layer]);
                    // The ring overwrites earlier masks before the caller can
                    // observe them. Keep the last full panel plus any partial
                    // one, with exactly the original matrix panel boundaries.
                    let router_only = if terminal {
                        // The predictor pairs each retained ID with its
                        // preceding residual, then carries the final one.
                        let keep = if need_suffix {
                            super::MTP_HISTORY_ROWS
                        } else {
                            usize::from(last)
                        };
                        let end = n - keep.saturating_sub(rest.len() / CHANNELS).min(n);
                        let dead = n.saturating_sub(PANEL).min(end) / PANEL * PANEL;
                        dead..end
                    } else {
                        0..0
                    };
                    let routed = n - router_only.start;
                    let calls = match (&block.attention, &mut *history) {
                        (Attention::Delta(a), History::Delta(s)) => block.run(
                            slice,
                            live,
                            order,
                            layer,
                            &mut trace,
                            masks,
                            0..0,
                            |x, y| a.prefill_capturing(s, x, y, cut.take()),
                        )?,
                        (Attention::Sparse(a), History::Sparse(s)) => block.run(
                            slice,
                            live,
                            order,
                            layer,
                            &mut trace,
                            masks,
                            router_only,
                            |x, y| match cut.take() {
                                Some(tails) => a.compact_panel(s, x, y, None, Some(tails)),
                                None if x.len() != y.len() => a.compact_panel(s, x, y, None, None),
                                None => a.prefill(s, x, y),
                            },
                        )?,
                        _ => return Err(invalid("incompatible attention state")),
                    };
                    stats.routed_calls += calls;
                    stats.routed_assignments += routed * 8;
                }
            }
            if capture.is_none() {
                let first = state.position() == ids.len() as u64;
                state.mtp.capture(self.mtp.is_some(), first, ids, &residual);
            }
            if all || last {
                let selected = if all {
                    &residual[..]
                } else {
                    &residual[residual.len() - CHANNELS..]
                };
                let mixed = self
                    .head
                    .mix(selected, &mut trace, DEPTH, "head_hc_norm")?
                    .input;
                observe(&mut trace, DEPTH, "head_hc", &mixed);
                if last && capture.is_none() {
                    state.hidden.clear();
                    state
                        .hidden
                        .extend_from_slice(&mixed[mixed.len() - HIDDEN..]);
                    state.greedy = None;
                }
                if rows == ScoreRows::Greedy {
                    self.choose(state)?;
                } else if rows != ScoreRows::Deferred {
                    let dest = if rows == ScoreRows::All {
                        &mut out[start * vocab..(start + ids.len()) * vocab]
                    } else {
                        &mut *out
                    };
                    self.output.project_many(&mixed, 0, vocab, dest)?;
                    observe(&mut trace, DEPTH, "logits", dest);
                    if last {
                        state.greedy = Some(greedy(&dest[dest.len() - vocab..])?);
                    }
                }
                if let Some(window) = &mut capture {
                    window.hidden = mixed;
                }
            }
            if let Some(window) = &mut capture {
                if state.mtp.enabled(self.mtp.is_some()) {
                    window.residual = residual;
                }
                window.masks = std::mem::take(&mut masks);
            } else if let Some(routes) = &mut state.routes {
                for batch in masks.chunks(PANEL) {
                    routes.append(batch);
                }
            }
        }
        Ok(stats)
    }

    /// Borrow the final post-mixing input to the vocabulary head, including after restoring a request.
    pub fn last_hidden<'s>(&self, state: &'s TextRequest) -> Result<&'s [f32]> {
        if state.prefix.identity != self.prefix.identity || state.hidden.len() != HIDDEN {
            return Err(invalid("no matching current text distribution"));
        }
        Ok(&state.hidden)
    }

    // The selected GGUF head keeps its existing executor. A short panel
    // can share the entire projection and reduce one key per live prefix.
    fn greedy_panel(&self, hidden: &[f32]) -> Result<Option<crate::device::Winners>> {
        let Some(gpu) = self.output.device().filter(|_| self.native()) else {
            return Ok(None);
        };
        let b = self.output.bank();
        gpu.greedy(b.kind, b.data, b.width, b.stride, hidden, None)
    }

    /// Return the saved decision or recover it from the last hidden vector after a deferral.
    pub fn choose(&self, state: &mut TextRequest) -> Result<u32> {
        let hidden = self.last_hidden(state)?;
        if let Some(token) = state.greedy {
            return Ok(token);
        }
        let token = if let Some(keys) = self.greedy_panel(hidden)? {
            keys.id(0, self.vocabulary())?
        } else {
            u32::try_from(exact_greedy(&self.output, hidden)?.row)
                .map_err(|_| invalid("vocabulary index exceeds token range"))?
        };
        state.greedy = Some(token);
        Ok(token)
    }

    pub fn scores(&self, state: &mut TextRequest, out: &mut [f32]) -> Result<()> {
        if out.len() != self.vocabulary() {
            return Err(invalid(
                "no matching current text distribution or wrong output extent",
            ));
        }
        self.output.project(self.last_hidden(state)?, 0, out)?;
        state.greedy = Some(greedy(out)?);
        Ok(())
    }

    /// Draw from the exact ordered top-k at this position without replaying decoder layers.
    pub fn sample_token(&self, state: &mut TextRequest, policy: TopKPolicy) -> Result<u32> {
        if policy.count(self.vocabulary())? == 1
            && let Some(id) = state.greedy
        {
            return Ok(id);
        }
        let id = self.sample_hidden(self.last_hidden(state)?, state.position(), policy)?;
        if policy.count(self.vocabulary())? == 1 {
            state.greedy = Some(id);
        }
        Ok(id)
    }
    pub(crate) fn device_rank(
        &self,
        hidden: &[f32],
        count: usize,
    ) -> Result<Option<Vec<(usize, f32)>>> {
        let Some(gpu) = self.output.device() else {
            return Ok(None);
        };
        let b = self.output.bank();
        gpu.rank(b.kind, b.data, b.width, b.stride, hidden, count)
    }
    fn ranked_hidden(&self, hidden: &[f32], count: usize) -> Result<Vec<(usize, f32)>> {
        if let Some(rows) = self.device_rank(hidden, count)? {
            return Ok(rows);
        }
        Ok(crate::greedy::exact_top_k(&self.output, hidden, count)?.ordered)
    }

    fn sample_hidden(&self, hidden: &[f32], position: u64, policy: TopKPolicy) -> Result<u32> {
        let count = policy.count(self.vocabulary())?;
        if count == 1
            && let Some(keys) = self.greedy_panel(hidden)?
        {
            return keys.id(0, self.vocabulary());
        }
        if self.native() && count == self.vocabulary() && policy.temperature() > 0. {
            let draw =
                crate::greedy::GumbelDraw::new(policy.seed(), position, policy.temperature())?;
            if let Some(head) = &self.progressive
                && let Some(id) = head.screen(hidden, draw)?
            {
                return Ok(id);
            }
            let mut logits = vec![0.; count];
            self.output.project(hidden, 0, &mut logits)?;
            return Ok(draw.from_scores(&logits)?.row as u32);
        }
        if let Some(ranked) = self.device_rank(hidden, count)? {
            return policy.select_ordered(self.vocabulary(), &ranked, position);
        }
        if count == 1 {
            return Ok(exact_greedy(&self.output, hidden)?.row as u32);
        }
        let rows = crate::greedy::exact_top_k(&self.output, hidden, count)?;
        Ok(policy.select_ranked(&rows.ordered, position))
    }

    /// Each recurrent solve can fold only the committed journal at its start.
    /// The base therefore survives every nonempty cut. Roll back the bounded
    /// side state, keeping the already evaluated causal prefix on every layer.
    fn retain_window(
        &self,
        candidate: &mut TextRequest,
        parent: &TextRequest,
        accepted: &[u32],
        window: &Window,
    ) -> Result<()> {
        let keep = accepted.len();
        let start = parent.position() as usize;
        let prefix = &mut candidate.prefix;
        self.prefix
            .ple
            .retain_window(&mut prefix.ple, &parent.prefix.ple, accepted)?;
        prefix.tokens = parent.prefix.tokens.clone();
        for token in accepted {
            prefix.tokens.update(token.to_le_bytes());
        }
        prefix.position = (start + keep) as u64;
        for (i, delta) in prefix.delta.iter_mut().enumerate() {
            delta.retain_window(&parent.prefix.delta[i], &window.cuts[i], keep)?;
        }
        for ((s, old), saved) in candidate
            .tail
            .iter_mut()
            .zip(&parent.tail)
            .zip(&window.cuts[LAYERS..])
        {
            match (s, old) {
                (History::Delta(s), History::Delta(old)) => s.retain_window(old, saved, keep)?,
                (History::Sparse(s), History::Sparse(_)) => s.retain_window(start, saved, keep)?,
                _ => return Err(invalid("verification history mismatch")),
            }
        }
        Ok(())
    }

    /// The candidate owns every provisional write. Publish once, after all
    /// layers, the lexical history and the hidden row agree on the same cut.
    pub(crate) fn verify(
        &mut self,
        state: &mut TextRequest,
        window: &[u32],
        policy: TopKPolicy,
        order: ExpertOrder,
        mut processed: Option<&mut crate::sampling::processed::Panel<'_>>,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if !self.native() || !(1..=5).contains(&window.len()) {
            return Err(invalid("expected a bounded native hybrid window"));
        }
        let mut candidate = state.fork()?;
        candidate.begin_decode();
        let mut saved = Window {
            cuts: std::array::from_fn(|_| Vec::new()),
            hidden: Vec::new(),
            residual: Vec::new(),
            masks: Vec::new(),
        };
        self.run_capturing(
            &mut candidate,
            window,
            ScoreRows::Deferred,
            &mut [],
            order,
            None,
            Some(&mut saved),
        )?;
        let winners = if processed.is_none() && policy.count(self.vocabulary())? == 1 {
            self.greedy_panel(&saved.hidden)?
        } else {
            None
        };
        // Evaluate the vocabulary once across all live prefixes. Selection
        // stays causal, including a rejection before an invalid later row.
        let ranks = if processed.as_ref().is_some_and(|p| p.ranked) {
            self.device_rank(&saved.hidden, policy.k())?
        } else {
            None
        };
        let mut chosen = Vec::with_capacity(window.len());
        for (i, row) in saved.hidden.chunks_exact(HIDDEN).enumerate() {
            let id = if let Some(panel) = processed.as_mut() {
                if panel.ranked {
                    let fallback;
                    let k = policy.k();
                    let rows = if let Some(ranks) = &ranks {
                        &ranks[i * k..(i + 1) * k]
                    } else {
                        fallback = self.ranked_hidden(row, k)?;
                        &fallback[..]
                    };
                    panel.ranked_choice(
                        policy,
                        self.vocabulary(),
                        state.position() + i as u64 + 1,
                        rows,
                    )?
                } else {
                    let mut logits = vec![0.; self.vocabulary()];
                    self.output.project(row, 0, &mut logits)?;
                    panel.select(policy, window[i], &logits)?
                }
            } else if let Some(keys) = &winners {
                keys.id(i, self.vocabulary())?
            } else {
                self.sample_hidden(row, state.position() + i as u64 + 1, policy)?
            };
            chosen.push(id);
            if stop(id) || window.get(i + 1) != Some(&id) {
                break;
            }
        }
        let keep = chosen.len();
        if keep < window.len() {
            self.retain_window(&mut candidate, state, &window[..keep], &saved)?;
        }
        if !candidate.valid_schedule(self.program) {
            return Err(invalid("inconsistent hybrid commit boundary"));
        }
        candidate.hidden.clear();
        candidate
            .hidden
            .extend_from_slice(&saved.hidden[(keep - 1) * HIDDEN..keep * HIDDEN]);
        candidate.greedy = None;
        if candidate.mtp.enabled(self.mtp.is_some()) {
            candidate.mtp.capture(
                self.mtp.is_some(),
                state.position() == 0,
                &window[..keep],
                &saved.residual[..keep * CHANNELS],
            );
        }
        if let Some(routes) = &mut candidate.routes {
            routes.commit(&saved.masks, keep);
        }
        *state = candidate;
        Ok(chosen)
    }
}
