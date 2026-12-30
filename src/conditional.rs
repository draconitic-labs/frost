//! Conditional decoding. Only the target verifier can publish IDs. The small
//! model keeps a bounded suffix and private page forks for the proposed path.
use crate::engine::{Claim, Model, Request, Result, reserve_pool};
use crate::sampling::{Processors, Sample, TopKPolicy};
use serde::Serialize;
use std::time::Instant;

const DEPTH: usize = 4;
const CONTEXT: usize = 256;

#[derive(Default, Serialize)]
pub struct Cost {
    pub rounds: usize,
    pub emitted: usize,
    /// Distinct (layer, expert) pairs per attempted panel plus any replay.
    pub expert_visits: usize,
    pub elapsed_ms: f64,
}

impl Cost {
    fn record(&mut self, emitted: usize, elapsed_ms: f64) {
        self.rounds += 1;
        self.emitted += emitted;
        self.elapsed_ms += elapsed_ms;
    }

    fn rate(&self) -> f64 {
        self.emitted as f64 / self.elapsed_ms.max(f64::EPSILON)
    }
}

/// Entries in lookup and draft are indexed by requested depth minus one.
/// Emitted excludes stop IDs. Target rows include speculative work.
/// Accepted counts consumed matches. A matching stop is never consumed.
#[derive(Default, Serialize)]
pub struct Stats {
    pub mtp: bool,
    pub reduced_rows: Option<usize>,
    pub direct: Cost,
    pub lookup: [Cost; DEPTH],
    pub draft: [Cost; DEPTH],
    pub target_rows: usize,
    pub replayed: usize,
    pub consumed: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub draft_inputs: usize,
    pub draft_resets: usize,
    pub draft_ms: f64,
    pub draft_cuda_mixer_rows: u64,
    pub draft_cuda_expert_gates: u64,
}

// Calibrate direct first, then each feasible depth from shortest to longest.
// Maximizing observed yield / cost solves max(Y - lambda C) = 0 at the
// winning rate lambda. Ties prefer the shorter action, including plain decode.
fn depth(direct: &Cost, candidates: &[Cost]) -> usize {
    if direct.rounds == 0 {
        return 0;
    }
    let mut best = (0, direct.rate());
    for (i, cost) in candidates.iter().enumerate() {
        if cost.rounds == 0 {
            return i + 1;
        }
        if cost.rate() > best.1 {
            best = (i + 1, cost.rate());
        }
    }
    best.0
}

pub(crate) fn repeated(tokens: &[u32], anchor: u32, limit: usize) -> &[u32] {
    suffix::<3>(tokens, anchor, limit)
}

fn suffix<const WIDTH: usize>(tokens: &[u32], anchor: u32, limit: usize) -> &[u32] {
    let n = tokens.len();
    if limit == 0 || n <= WIDTH {
        return &[];
    }
    let prefix = &tokens[n + 1 - WIDTH..];
    let Some(pos) = tokens[..n - 1]
        .windows(WIDTH)
        .rposition(|w| w[WIDTH - 1] == anchor && &w[..WIDTH - 1] == prefix)
    else {
        return &[];
    };
    let start = pos + WIDTH;
    &tokens[start..start.saturating_add(limit).min(n)]
}

struct Draft {
    model: Model,
    // Offset in target history and the exact already-consumed suffix.
    prefix: Option<(usize, Request)>,
}

// The draft's logical position restarts on a private suffix rebase. Include
// that suffix origin in its stream and keep it separate from the target.
fn stream(policy: TopKPolicy, offset: usize) -> Result<TopKPolicy> {
    Ok(TopKPolicy::new(
        policy.k(),
        policy.temperature(),
        policy.seed() ^ (1 << 63) ^ offset as u64,
    )?)
}

struct Branches {
    offset: usize,
    // Entry k has consumed the pending anchor and exactly k proposals.
    states: Vec<Request>,
}

impl Draft {
    fn limit(&self) -> usize {
        self.model.context_limit().min(CONTEXT)
    }

    fn propose(
        &mut self,
        target: &Model,
        request: &Request,
        anchor: u32,
        count: usize,
        candidates: Option<&[u32]>,
        stats: &mut Stats,
    ) -> Result<(Vec<u32>, Branches)> {
        let limit = self.limit();
        let history = request.tokens();
        let available = limit - count - 1;
        let (offset, mut state) = match self.prefix.take() {
            Some((offset, prior))
                if offset <= history.len()
                    && history.len() - offset <= available
                    && history[offset..].starts_with(prior.tokens())
                    && prior.policy() == stream(request.policy(), offset)? =>
            {
                (offset, prior)
            }
            _ => {
                // Retain room for subsequent rounds instead of rebasing every step.
                let offset = history.len().saturating_sub(available.min(limit / 2));
                stats.draft_resets += 1;
                (
                    offset,
                    self.model.request(stream(request.policy(), offset)?)?,
                )
            }
        };
        let mut inputs = history[offset + state.tokens().len()..].to_vec();
        inputs.push(anchor);
        self.model.push(&mut state, &inputs)?;
        stats.draft_inputs += inputs.len();
        let mut states = vec![state];
        let mut ids = Vec::with_capacity(count);
        for i in 0..count {
            let mut next = self.model.fork(&states[i], states[i].policy())?;
            let id = match candidates {
                Some(ids) => self.model.draft_select(&next, ids)?,
                None => self.model.decide(&mut next)?,
            };
            ids.push(id);
            if target.is_stop(id) {
                break;
            }
            // Charge the last advance too. A full match can retain this state
            // immediately, with no unaccounted catch-up in the next round.
            self.model.push(&mut next, &[id])?;
            stats.draft_inputs += 1;
            states.push(next);
        }
        Ok((ids, Branches { offset, states }))
    }
}

// Separate the first history build from recurring window cost. The public
// counters still charge the entire turn. Try short panels before going wider.
#[derive(Default)]
struct Sampled {
    warm: [Cost; DEPTH],
    slower: [u8; DEPTH],
    started: bool,
    stopped: bool,
}

impl Sampled {
    fn choose(&self, direct: &Cost, limit: usize) -> usize {
        // One cold direct step overprices every later token. Let short
        // replies finish while measuring a full panel of direct steps.
        if self.stopped || limit < 2 || direct.rounds < DEPTH {
            return 0;
        }
        for k in [2, 3] {
            if k <= limit && self.warm[k - 1].rounds == 0 {
                return k;
            }
        }
        let mut best = direct.rate();
        let mut depth = 0;
        for (i, c) in self.warm[..limit].iter().enumerate().skip(1) {
            let rate = c.rate();
            if self.slower[i] < 2 && rate > best {
                best = rate;
                depth = i + 1;
            }
        }
        if depth == 3 && limit == 4 && self.warm[3].rounds == 0 {
            let three = &self.warm[2];
            if three.expert_visits * direct.emitted <= direct.expert_visits * three.emitted {
                return 4;
            }
        }
        depth
    }
}

pub struct Conditional {
    key: [u8; 32],
    lookup: bool,
    boundaries: Option<[u32; 4]>,
    draft: Option<Draft>,
    candidates: Option<Vec<u32>>,
    stats: Stats,
    sampled: Option<Sampled>,
}

impl Conditional {
    pub fn new(target: &Model, lookup: bool, draft: Option<Model>) -> Result<Self> {
        if (lookup || draft.is_some()) && !(target.uses_bf16_kv() || target.native_hybrid()) {
            return Err(
                "conditional verification requires a compact, resident GGUF or native hybrid target".into(),
            );
        }
        if let Some(model) = &draft {
            let digest = target
                .tokenizer_digest()
                .ok_or("target lacks a dense tokenizer identity")?;
            if model.tokenizer_digest() != Some(digest) || model.vocabulary() != target.vocabulary()
            {
                return Err("draft tokenizer or vocabulary differs from target".into());
            }
            if model.context_limit() < 2 {
                return Err("draft context cannot hold an anchor and a proposal".into());
            }
        }
        Ok(Self {
            key: target.key(),
            lookup,
            boundaries: None,
            draft: draft.map(|model| Draft {
                model,
                prefix: None,
            }),
            candidates: None,
            stats: Stats::default(),
            sampled: None,
        })
    }

    /// A marker may be the verifier's last choice, never an accepted proposal.
    /// The caller also caps the current channel's remaining choice allowance.
    pub fn chat_lookup(target: &Model, boundaries: [u32; 4]) -> Result<Self> {
        let mut session = Self::new(target, true, None)?;
        session.boundaries = Some(boundaries);
        Ok(session)
    }

    pub fn with_mtp(target: &mut Model, lookup: bool) -> Result<Self> {
        target.enable_mtp()?;
        let mut session = Self::new(target, lookup, None)?;
        session.stats.mtp = true;
        Ok(session)
    }

    /// Only ordinary unseeded top-k chat opts into distribution-preserving draws.
    pub fn sampled_chat(target: &mut Model, lookup: bool, boundaries: [u32; 4]) -> Result<Self> {
        let mut session = Self::with_mtp(target, lookup)?;
        session.boundaries = Some(boundaries);
        session.sampled = Some(Sampled::default());
        Ok(session)
    }

    /// A shortlist contains original token IDs. Sorting restores the
    /// original tie order. The target always retains its entire head.
    pub fn reduce_head(&mut self, target: &Model, mut ids: Vec<u32>) -> Result<()> {
        if self.key != target.key() || (self.draft.is_none() && !self.stats.mtp) {
            return Err("a reduced head requires this target's drafter".into());
        }
        if self.sampled.is_some() {
            return Err("sampled chat requires the original draft ranking".into());
        }
        ids.sort_unstable();
        if ids.is_empty()
            || ids[ids.len() - 1] as usize >= target.vocabulary()
            || ids.windows(2).any(|w| w[0] == w[1])
        {
            return Err("draft IDs must be unique, nonempty and in range".into());
        }
        self.stats.reduced_rows = Some(ids.len());
        self.candidates = Some(ids);
        Ok(())
    }

    /// Account for private draft branches before the target publishes its
    /// first choice. A non-compact draft can copy its entire short history.
    pub fn check_extent(&self, target: &Model, positions: usize) -> Result<()> {
        if target.key() != self.key {
            return Err("conditional session belongs to another target".into());
        }
        let Some(draft) = &self.draft else {
            let extra = if self.stats.mtp { 4 << 20 } else { 0 };
            return target.check_extent_with_host(positions, extra);
        };
        Self::reserve_pair(target, draft, positions, crate::placement::host_limit()?)
    }

    fn reserve_pair(target: &Model, draft: &Draft, positions: usize, limit: usize) -> Result<()> {
        let claim = Claim {
            state: None,
            extent: positions,
            idle: false,
            host_extra: 0,
        };
        let anchor = Claim {
            extent: positions.min(draft.limit()),
            ..claim
        };
        let count = (DEPTH + 1).min(anchor.extent);
        let claims = [anchor; DEPTH + 1];
        reserve_pool(
            &[
                (target, target.allocation(&[claim], 0)?),
                (&draft.model, draft.model.allocation(&claims[..count], 0)?),
            ],
            limit,
        )
    }

    /// Skip prompt chunks whose residuals will all be overwritten.
    pub fn capture_prompt(&self, remaining: usize) -> bool {
        self.stats.mtp && remaining < crate::qwen::MTP_HISTORY_ROWS
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Advance a request that has already published its pending anchor.
    pub fn advance(
        &mut self,
        target: &mut Model,
        request: &mut Request,
        remaining: usize,
    ) -> Result<Vec<u32>> {
        Ok(self
            .advance_samples(target, request, remaining, &Processors::default())?
            .into_iter()
            .map(|s| s.token)
            .collect())
    }

    pub fn advance_samples(
        &mut self,
        target: &mut Model,
        request: &mut Request,
        remaining: usize,
        ops: &Processors,
    ) -> Result<Vec<Sample>> {
        if self.key != target.key() {
            return Err("conditional session belongs to another target".into());
        }
        // Validate before even a stop/empty return or any private draft work.
        target.check(request)?;
        if remaining == 0 {
            return Ok(Vec::new());
        }
        let anchor = request
            .ready()
            .ok_or("conditional step needs a pending token")?;
        if target.is_stop(anchor) {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let n = request.tokens().len();
        let room = target.context_limit().saturating_sub(n).min(remaining);
        if room == 0 {
            return Err("no target context remaining".into());
        }
        let limit = if ops.forced(target.vocabulary(), None)?.is_some() {
            0
        } else {
            request.automatic_proposals(DEPTH.min(room - 1))
        };
        let span = if !self.lookup {
            &[][..]
        } else if target.native_hybrid()
            && self.draft.is_none()
            && (!self.stats.mtp || self.boundaries.is_some())
        {
            // Native panels load the union of all routed experts. Avoid
            // paying four calibration rounds for common three-ID phrases.
            suffix::<6>(request.tokens(), anchor, limit)
        } else {
            repeated(request.tokens(), anchor, limit)
        };
        let matched = span
            .iter()
            .take_while(|&&id| {
                !target.is_stop(id) && !self.boundaries.as_ref().is_some_and(|m| m.contains(&id))
            })
            .count();
        let mut laws = Vec::new();
        let mut branch = None;
        let mut proposals = Vec::new();
        let requested = if matched > 0 {
            let k = depth(&self.stats.direct, &self.stats.lookup[..matched]);
            proposals.extend_from_slice(&span[..k]);
            k
        } else if self.stats.mtp {
            let k = if let Some(s) = &mut self.sampled {
                let k = s.choose(&self.stats.direct, limit);
                if k == 0
                    && !s.stopped
                    && limit >= 3
                    && s.warm[1].rounds > 0
                    && s.warm[2].rounds > 0
                {
                    s.stopped = true;
                    request.set_mtp_capture(false);
                }
                k
            } else {
                depth(&self.stats.direct, &self.stats.draft[..limit])
            };
            if k != 0 {
                let t = Instant::now();
                let cuda = target.second_stats().or_else(|| target.device_stats());
                proposals = target.mtp(
                    request,
                    anchor,
                    k,
                    self.candidates.as_deref(),
                    self.sampled
                        .as_ref()
                        .map(|_| crate::sampling::processed::DraftSampling {
                            ops,
                            markers: self.boundaries.expect("sampled chat has markers"),
                            laws: &mut laws,
                        }),
                )?;
                if let Some(before) = cuda
                    && let Some(after) = target.second_stats().or_else(|| target.device_stats())
                {
                    self.stats.draft_cuda_mixer_rows +=
                        after.device_mixer_rows - before.device_mixer_rows;
                    self.stats.draft_cuda_expert_gates +=
                        after.device_expert_gates - before.device_expert_gates;
                }
                self.stats.draft_ms += t.elapsed().as_secs_f64() * 1000.;
                self.stats.draft_inputs += proposals.len();
                if let Some(stop) = proposals.iter().position(|&id| target.is_stop(id)) {
                    proposals.truncate(stop + 1);
                }
            }
            k
        } else if let Some(draft) = &mut self.draft {
            let max = limit.min(draft.limit() - 1);
            let k = depth(&self.stats.direct, &self.stats.draft[..max]);
            if k != 0 {
                let t = Instant::now();
                let (ids, states) = draft.propose(
                    target,
                    request,
                    anchor,
                    k,
                    self.candidates.as_deref(),
                    &mut self.stats,
                )?;
                self.stats.draft_ms += t.elapsed().as_secs_f64() * 1000.;
                proposals = ids;
                branch = Some(states);
            }
            k
        } else {
            0
        };
        // Do not feed a proposed channel marker into the trunk. Still use
        // its proposal law for the final decision to avoid selection bias.
        if let Some(markers) = self.boundaries
            && let Some(i) = proposals.iter().position(|id| markers.contains(id))
        {
            proposals.truncate(i);
        }
        let output = target.verify_draft(request, &proposals, remaining, ops, &laws)?;
        // The last selected ID (mismatch, bonus or stop) is still pending.
        // Consume only the matching prefix before it, even for a matching stop.
        let consumed = request.tokens().len() - n;
        let accepted = consumed
            .checked_sub(1)
            .ok_or("verifier did not consume its anchor")?;
        if let (Some(draft), Some(mut states)) = (&mut self.draft, branch) {
            draft.prefix = Some((states.offset, states.states.swap_remove(accepted)));
        }
        let cost = match requested {
            0 => &mut self.stats.direct,
            k if matched > 0 => &mut self.stats.lookup[k - 1],
            k => &mut self.stats.draft[k - 1],
        };
        let emitted = output.iter().filter(|s| !target.is_stop(s.token)).count();
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        cost.record(emitted, elapsed);
        let before = cost.expert_visits;
        let evaluated = 1 + proposals
            .iter()
            .take_while(|&&id| !target.is_stop(id))
            .count();
        // Both verifiers truncate a private window. Keep the historical
        // replay field in the wire format and count only actual target work.
        if let Some(routes) = request.route_stats() {
            cost.expert_visits += if evaluated > 1 {
                routes.latest_verification.map_or(0, |v| v.union)
            } else {
                routes.latest_union
            };
        }
        if requested > 0
            && matched == 0
            && let Some(s) = &mut self.sampled
        {
            if s.started {
                let warm = &mut s.warm[requested - 1];
                warm.record(emitted, elapsed);
                warm.expert_visits += cost.expert_visits - before;
                // Two consecutive losses retire a depth even when an
                // earlier cheap window still dominates its lifetime mean.
                let slower = &mut s.slower[requested - 1];
                if emitted as f64 <= elapsed * self.stats.direct.rate() {
                    *slower = slower.saturating_add(1);
                } else {
                    *slower = 0;
                }
            }
            s.started = true;
        }
        self.stats.target_rows += evaluated;
        self.stats.consumed += consumed;
        self.stats.proposed += proposals.len();
        self.stats.accepted += accepted;
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
