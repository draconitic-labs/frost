//! Full-score sampling. A legal token is in both the static set and the current
//! grammar set. All rankings and random coordinates use original vocabulary IDs.
use super::{TopKPolicy, draw_word, invalid};
use crate::greedy::GumbelDraw;
use std::{collections::BTreeMap, io::Result};

/// Additional controls for a [TopKPolicy]. Both masks are sets of IDs.
/// Repeated IDs contribute only once.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Processors {
    pub allowed_ids: Option<Vec<u32>>,
    pub logit_bias: BTreeMap<u32, f64>,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub repetition_penalty: f64,
    /// Smallest ranked prefix reaching this fraction of the legal top-k mass.
    /// With k equal to the vocabulary size this is global nucleus sampling.
    pub top_p: f64,
    /// After nucleus truncation keep candidates with p >= min_p * p_max.
    pub min_p: f64,
    /// None skips probabilities. Some(0) requests the selected token only.
    pub top_logprobs: Option<usize>,
}

impl Default for Processors {
    fn default() -> Self {
        Self {
            allowed_ids: None,
            logit_bias: BTreeMap::new(),
            frequency_penalty: 0.,
            presence_penalty: 0.,
            repetition_penalty: 1.,
            top_p: 1.,
            min_p: 0.,
            top_logprobs: None,
        }
    }
}

/// Natural log probabilities over **all legal processed logits**, before
/// top-k or nucleus truncation. Use the sampling temperature, or 1 for greedy.
/// Values below the finite binary64 range saturate at -f64::MAX.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub token: u32,
    pub logprob: Option<f64>,
    pub top_logprobs: Vec<(u32, f64)>,
}

impl Sample {
    pub(crate) fn id(token: u32) -> Self {
        Self {
            token,
            logprob: None,
            top_logprobs: Vec::new(),
        }
    }
}

/// The law is recorded at the same prefix and in original token IDs.
/// A boundary proposal still needs its law even though it cannot be consumed.
pub(crate) struct Proposal {
    pub id: u32,
    law: Vec<(u32, f64)>,
}

pub(crate) struct DraftSampling<'a> {
    pub ops: &'a Processors,
    pub markers: [u32; 4],
    pub laws: &'a mut Vec<Proposal>,
}

fn unit(seed: u64, position: u64) -> f64 {
    (draw_word(seed, position) >> 11) as f64 * (1. / (1u64 << 53) as f64)
}

fn distribution(rows: &[(usize, f32)], temperature: f64, ops: &Processors) -> Vec<(u32, f64)> {
    debug_assert!(ops.cutoffs_only() && temperature > 0.);
    let best = f64::from(rows[0].1);
    let weights: Vec<_> = rows
        .iter()
        .map(|r| ((f64::from(r.1) - best) / temperature).exp())
        .collect();
    let mut keep = weights.len();
    if ops.top_p < 1. {
        keep = nucleus_len(&weights, ops.top_p);
    }
    if ops.min_p > 0. {
        keep = weights[..keep].partition_point(|&p| p >= ops.min_p);
    }
    let total = weights[..keep].iter().sum::<f64>();
    rows.iter()
        .zip(&weights[..keep])
        .map(|(r, p)| (r.0 as u32, p / total))
        .collect()
}

impl Proposal {
    pub(crate) fn new(
        rows: &[(usize, f32)],
        policy: TopKPolicy,
        position: u64,
        ops: &Processors,
    ) -> Self {
        // Apply the requested cutoffs to the draft's own scores. The
        // probability used for correction must describe this exact draw.
        let law = distribution(rows, policy.temperature(), ops);
        let id = policy.select_ranked(&rows[..law.len()], position);
        Self { id, law }
    }

    fn probability(&self, id: u32) -> f64 {
        self.law.iter().find(|r| r.0 == id).map_or(0., |r| r.1)
    }

    fn correct(&self, target: &mut [(u32, f64)], accept: f64, residual: f64) -> Result<u32> {
        let p = target.iter().find(|r| r.0 == self.id).map_or(0., |r| r.1);
        let q = self.probability(self.id);
        if q <= 0. {
            return Err(invalid("draft outside proposal support"));
        }
        if p >= q || accept < p / q {
            return Ok(self.id);
        }
        // Only the target support can have positive residual mass.
        let mut total = 0.;
        let mut last = None;
        for (id, w) in target.iter_mut() {
            *w = (*w - self.probability(*id)).max(0.);
            if *w > 0. {
                last = Some(*id);
                total += *w;
            }
        }
        let mut threshold = residual * total;
        for &(id, w) in target.iter() {
            if threshold < w {
                return Ok(id);
            }
            threshold -= w;
        }
        last.ok_or_else(|| invalid("empty speculative correction"))
    }
}

/// A provisional history only advances through rows already reached by
/// target ID comparison. Never apply future draft IDs to a penalty count.
pub(crate) struct Panel<'a> {
    ops: &'a Processors,
    history: Vec<u32>,
    pub ranked: bool,
    proposals: &'a [Proposal],
    full_gumbel: bool,
    pub draws: Vec<Sample>,
}

impl<'a> Panel<'a> {
    pub(crate) fn new(
        ops: &'a Processors,
        history: &[u32],
        full_gumbel: bool,
        ranked: bool,
        proposals: &'a [Proposal],
    ) -> Option<Self> {
        debug_assert!(proposals.is_empty() || ranked);
        (*ops != Processors::default() || !proposals.is_empty()).then(|| Self {
            ops,
            ranked,
            proposals,
            history: if ranked { Vec::new() } else { history.to_vec() },
            full_gumbel,
            draws: Vec::new(),
        })
    }
    pub(crate) fn ranked_choice(
        &mut self,
        policy: TopKPolicy,
        vocab: usize,
        pos: u64,
        rows: &[(usize, f32)],
    ) -> Result<u32> {
        let sample = if let Some(proposal) = self.proposals.get(self.draws.len()) {
            policy.check_ordered(vocab, rows)?;
            let mut p = distribution(rows, policy.temperature(), self.ops);
            // Separate coordinates for draft, acceptance, residual and bonus.
            let accept = unit(policy.seed() ^ u64::from_le_bytes(*b"q4-acc01"), pos);
            let residual = unit(policy.seed() ^ u64::from_le_bytes(*b"q4-res01"), pos);
            Sample::id(proposal.correct(&mut p, accept, residual)?)
        } else {
            self.ops.select_prefix(policy, vocab, pos, rows)?
        };
        let token = sample.token;
        self.draws.push(sample);
        Ok(token)
    }
    pub(crate) fn select(&mut self, policy: TopKPolicy, input: u32, logits: &[f32]) -> Result<u32> {
        self.history.push(input);
        let s = self.ops.select_with(
            policy,
            logits,
            &self.history,
            self.history.len() as u64,
            None,
            self.full_gumbel,
        )?;
        let id = s.token;
        self.draws.push(s);
        Ok(id)
    }
}

fn check_ids(vocab: usize, ids: &[u32]) -> Result<()> {
    if ids.iter().any(|&id| id as usize >= vocab) {
        return Err(invalid("token outside sampling vocabulary"));
    }
    Ok(())
}

impl Processors {
    pub fn validate(&self, vocab: usize) -> Result<()> {
        if vocab == 0 || vocab > u32::MAX as usize {
            return Err(invalid("invalid sampling vocabulary extent"));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(invalid("min_p must be in [0, 1]"));
        }
        if !(0. < self.top_p && self.top_p <= 1.) {
            return Err(invalid("top_p must be in (0, 1]"));
        }
        if !(-2.0..=2.0).contains(&self.frequency_penalty)
            || !(-2.0..=2.0).contains(&self.presence_penalty)
            || !self.repetition_penalty.is_finite()
            || self.repetition_penalty <= 0.
        {
            return Err(invalid("invalid frequency, presence or repetition penalty"));
        }
        if self.top_logprobs.is_some_and(|n| n > 20) {
            return Err(invalid("top_logprobs exceeds 20"));
        }
        if self
            .logit_bias
            .iter()
            .any(|(&id, v)| id as usize >= vocab || !(-100.0..=100.0).contains(v))
        {
            return Err(invalid(
                "invalid logit bias ID or value outside [-100, 100]",
            ));
        }
        if let Some(ids) = &self.allowed_ids {
            check_ids(vocab, ids)?;
            if ids.is_empty() {
                return Err(invalid("no legal token remains"));
            }
        }
        Ok(())
    }

    // None represents an unrestricted vocabulary without materializing every ID.
    fn legal(&self, vocab: usize, grammar: Option<&[u32]>) -> Result<Option<Vec<u32>>> {
        self.validate(vocab)?;
        if let Some(ids) = grammar {
            check_ids(vocab, ids)?;
        }
        let Some(ids) = self.allowed_ids.as_deref().or(grammar) else {
            return Ok(None);
        };
        let mut legal = ids.to_vec();
        legal.sort_unstable();
        legal.dedup();
        if self.allowed_ids.is_some()
            && let Some(step) = grammar
        {
            let mut step = step.to_vec();
            step.sort_unstable();
            legal.retain(|id| step.binary_search(id).is_ok());
        }
        if legal.is_empty() {
            return Err(invalid("no legal token remains"));
        }
        Ok(Some(legal))
    }

    /// Check whether the vocabulary head can be skipped for this boundary.
    /// An empty intersection is an error even when no probabilities are requested.
    pub fn forced(&self, vocab: usize, grammar: Option<&[u32]>) -> Result<Option<u32>> {
        let legal = self.legal(vocab, grammar)?;
        if self.top_logprobs.is_some() {
            return Ok(None);
        }
        Ok(match legal.as_deref() {
            Some([id]) => Some(*id),
            None if vocab == 1 => Some(0),
            _ => None,
        })
    }

    /// The caller supplies the committed penalty history, normally prompt and
    /// consumed output IDs, excluding pending draws and rejected proposals.
    /// Position is the absolute consumed length, independent of any history trim.
    /// On seen tokens apply sign-aware repetition first, then subtract presence
    /// and frequency times count. Add logit bias last, before temperature.
    pub fn select(
        &self,
        policy: TopKPolicy,
        logits: &[f32],
        history: &[u32],
        position: u64,
        grammar: Option<&[u32]>,
    ) -> Result<Sample> {
        self.select_with(policy, logits, history, position, grammar, true)
    }

    // Observing log probabilities alone must keep the original sampler, even
    // for a legacy full-vocabulary profile that uses one SplitMix draw.
    pub(crate) fn select_with(
        &self,
        policy: TopKPolicy,
        logits: &[f32],
        history: &[u32],
        position: u64,
        grammar: Option<&[u32]>,
        full_gumbel: bool,
    ) -> Result<Sample> {
        let vocab = logits.len();
        let k = policy.count(vocab)?;
        let gumbel = full_gumbel && policy.k() == vocab;
        let legal = self.legal(vocab, grammar)?;
        check_ids(vocab, history)?;
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite sampling logit"));
        }
        let counts = if self.frequency_penalty != 0.
            || self.presence_penalty != 0.
            || self.repetition_penalty != 1.
        {
            let mut counts = vec![0usize; vocab];
            for &id in history {
                counts[id as usize] += 1;
            }
            Some(counts)
        } else {
            None
        };
        let process = |id: u32, scale: f64| {
            let mut score = f64::from(logits[id as usize]) * scale;
            let count = counts.as_ref().map_or(0, |counts| counts[id as usize]);
            if count != 0 {
                score = if score < 0. {
                    score * self.repetition_penalty
                } else {
                    score / self.repetition_penalty
                };
                score -= scale * (self.presence_penalty + self.frequency_penalty * count as f64);
            }
            if let Some(&bias) = self.logit_bias.get(&id) {
                score += scale * bias;
            }
            score
        };
        // Greedy requests need only a winner. Scan again on exceptional
        // utilities so overflowing scores do not turn distinct values into ties.
        let ids = || {
            (0..legal.as_ref().map_or(vocab, Vec::len))
                .map(|i| legal.as_ref().map_or(i as u32, |ids| ids[i]))
        };
        if k == 1 && self.top_logprobs.is_none() {
            let mut best = (u32::MAX, f64::NEG_INFINITY);
            let mut exceptional = false;
            for id in ids() {
                let score = process(id, 1.);
                exceptional |= score.abs() > f64::MAX / 2.;
                if score > best.1 || (score == best.1 && id < best.0) {
                    best = (id, score);
                }
            }
            if exceptional {
                best = (u32::MAX, f64::NEG_INFINITY);
                for id in ids() {
                    let score = process(id, 2f64.powi(-256));
                    if score > best.1 || (score == best.1 && id < best.0) {
                        best = (id, score);
                    }
                }
            }
            return Ok(Sample::id(best.0));
        }
        let row = |id| (id, process(id, 1.));
        let mut rows: Vec<_> = match legal {
            Some(ids) => ids.into_iter().map(row).collect(),
            None => (0..vocab as u32).map(row).collect(),
        };
        // Exceptional repetition factors can overflow an individual score or
        // the gap between scores. Retry with a common power-of-two scaling of
        // utilities and temperature. Even MAX_FLOAT / min_subnormal then fits.
        let mut scale = 1.;
        if rows.iter().any(|r| r.1.abs() > f64::MAX / 2.) {
            scale = 2f64.powi(-256);
            for (id, score) in &mut rows {
                *score = process(*id, scale);
            }
        }
        let limit = k.min(rows.len());
        // Full-support Gumbel compares independent keys, without ranked masses.
        let ranked = self.top_logprobs.is_some() || !gumbel || self.top_p < 1. || self.min_p > 0.;
        if ranked {
            let order =
                |a: &(u32, f64), b: &(u32, f64)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
            // Reports need the original full ranking and summation order.
            // Otherwise only the retained top-k prefix can affect the draw.
            if self.top_logprobs.is_none() && limit < rows.len() {
                rows.select_nth_unstable_by(limit - 1, order);
                rows.truncate(limit);
            }
            rows.sort_unstable_by(order);
        }
        self.draw(policy, position, &rows, limit, scale, gumbel)
    }

    /// No per-ID adjustment, mask or full-support report can affect this draw.
    /// A grammar, if present, is checked independently by the caller.
    pub fn cutoffs_only(&self) -> bool {
        *self
            == Self {
                top_p: self.top_p,
                min_p: self.min_p,
                ..Self::default()
            }
    }

    /// The caller validated the cutoffs and excluded full-support Gumbel.
    /// f32 -> f64 is exact, including tied logits. Both paths truncate the
    /// same prefix BEFORE the first exp and use the same summation order.
    pub(crate) fn select_prefix(
        &self,
        policy: TopKPolicy,
        vocab: usize,
        position: u64,
        ranked: &[(usize, f32)],
    ) -> Result<Sample> {
        debug_assert!(self.cutoffs_only() && policy.k() < vocab);
        policy.check_ordered(vocab, ranked)?;
        let rows: Vec<_> = ranked
            .iter()
            .map(|&(id, v)| (id as u32, f64::from(v)))
            .collect();
        self.draw(policy, position, &rows, rows.len(), 1., false)
    }

    fn draw(
        &self,
        policy: TopKPolicy,
        position: u64,
        rows: &[(u32, f64)],
        limit: usize,
        scale: f64,
        gumbel: bool,
    ) -> Result<Sample> {
        let best = rows[0].1;
        let t = policy.temperature();
        let temperature = if t == 0. { scale } else { scale * t };
        let relative = |s: f64| {
            if s == best {
                0.
            } else {
                ((s - best) / temperature).max(-f64::MAX)
            }
        };
        let need_mass = self.top_p < 1. || self.min_p > 0. || !gumbel;
        let mass: Vec<_> = if need_mass && limit > 1 {
            rows[..limit].iter().map(|r| relative(r.1).exp()).collect()
        } else {
            Vec::new()
        };
        let candidates = if self.top_p < 1. && limit > 1 {
            nucleus_len(&mass, self.top_p)
        } else {
            limit
        };
        let candidates = if candidates > 1 && self.min_p > 0. {
            mass[..candidates].partition_point(|&p| p >= self.min_p)
        } else {
            candidates
        };
        let token = if candidates == 1 {
            rows[0].0
        } else if gumbel {
            // The Philox counter for an ID does not move when a mask changes.
            let draw = GumbelDraw::new(policy.seed(), position, temperature)?;
            let mut noise = [0.; 2];
            let mut noise_start = usize::MAX;
            let mut winner = (u32::MAX, f64::NEG_INFINITY);
            for &(id, score) in &rows[..candidates] {
                let start = id as usize & !1;
                if start != noise_start {
                    draw.noise(start, &mut noise);
                    noise_start = start;
                }
                let key = draw.key(score, noise[id as usize % 2]);
                if key > winner.1 || (key == winner.1 && id < winner.0) {
                    winner = (id, key);
                }
            }
            winner.0
        } else {
            // Match TopKPolicy::select_ranked's finite SplitMix draw, including
            // its summation order and fallback at a rounded upper endpoint.
            let u = (draw_word(policy.seed(), position) >> 11) as f64 * (1. / (1u64 << 53) as f64);
            let mass = &mass[..candidates];
            let threshold = u * mass.iter().sum::<f64>();
            let mut sum = 0.;
            let mut chosen = rows[0].0;
            for (&(id, _), &m) in rows.iter().zip(mass) {
                if m > 0. {
                    chosen = id;
                    sum += m;
                    if threshold < sum {
                        break;
                    }
                }
            }
            chosen
        };
        let mut sample = Sample {
            token,
            logprob: None,
            top_logprobs: Vec::new(),
        };
        if let Some(n) = self.top_logprobs {
            // Accumulate the smaller masses first, then use ln_1p for a
            // dominant winner whose remaining probability may be below 1 ulp.
            let tail = rows[1..]
                .iter()
                .rev()
                .map(|r| relative(r.1).exp())
                .sum::<f64>();
            let normalizer = tail.ln_1p();
            for (i, &(id, score)) in rows.iter().enumerate() {
                let logprob = relative(score) - normalizer;
                if i < n {
                    sample.top_logprobs.push((id, logprob));
                }
                if id == token {
                    sample.logprob = Some(logprob);
                }
                if i + 1 >= n && sample.logprob.is_some() {
                    break;
                }
            }
        }
        Ok(sample)
    }
}

// Form the total from the smallest masses first. Keep a carry when summing
// down the ranking so individually tiny probabilities still affect the cutoff.
fn nucleus_len(mass: &[f64], p: f64) -> usize {
    let target = p * mass.iter().rev().sum::<f64>();
    let (mut prefix, mut carry) = (0., 0.);
    for (i, &m) in mass.iter().enumerate() {
        let next = m - carry;
        let sum = prefix + next;
        carry = (sum - prefix) - next;
        prefix = sum;
        if prefix >= target {
            return i + 1;
        }
    }
    mass.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_cutoffs_accept_every_proposal_for_equal_distributions() -> Result<()> {
        let rows = [(3, 3.), (5, 2.9), (7, 2.), (8, -1.)];
        let ops = Processors {
            top_p: 0.93,
            min_p: 0.5,
            ..Default::default()
        };
        let policy = TopKPolicy::new(4, 1., 31)?;
        let mut p = distribution(&rows, 1., &ops);
        assert_eq!(p.len(), 2);
        for pos in 1..=8 {
            let d = Proposal::new(&rows, policy, pos, &ops);
            assert_eq!(d.law, p);
            assert_eq!(d.id, ops.select_prefix(policy, 10, pos, &rows)?.token);
            assert_eq!(d.correct(&mut p, 0.999999, 0.1)?, d.id);
        }
        Ok(())
    }

    #[test]
    fn sampled_acceptance_uses_overlap_and_only_positive_residual_mass() -> Result<()> {
        let rows = [(1, 1.), (3, 1.), (4, 1.), (9, 1.)];
        let policy = TopKPolicy::new(4, 1., 25)?;
        let draft = Proposal::new(&rows, policy, 8, &Processors::default());
        assert_eq!(draft.correct(&mut draft.law.clone(), 0.999, 0.)?, draft.id);
        let draft = Proposal {
            id: 3,
            law: vec![(3, 0.5), (7, 0.5)],
        };
        let target = [(3, 0.25), (7, 0.125), (2, 0.5), (9, 0.125)];
        assert_eq!(draft.correct(&mut target.clone(), 0.49, 0.)?, 3);
        assert_eq!(draft.correct(&mut target.clone(), 0.50, 0.79)?, 2);
        assert_eq!(draft.correct(&mut target.clone(), 0.80, 0.81)?, 9);
        let ops = Processors {
            top_p: 0.5,
            ..Default::default()
        };
        let truncated = distribution(&rows, 1., &ops);
        assert_eq!(truncated, [(1, 0.5), (3, 0.5)]);
        let marker = Proposal {
            id: 7,
            law: vec![(7, 1.)],
        };
        let mut panel =
            Panel::new(&ops, &[10, 11], true, true, std::slice::from_ref(&marker)).unwrap();
        assert!(matches!(panel.ranked_choice(policy, 12, 3, &rows)?, 1 | 3));
        assert!(panel.history.is_empty());
        assert_eq!(panel.draws.len(), 1);
        Ok(())
    }

    #[test]
    fn ranked_cutoffs_match_full_scores_and_reject_reordered_ties() {
        let logits = [-0., 1., 0., -18., 1., -2., -5., -7.];
        let ordered = [
            (1, 1.),
            (4, 1.),
            (0, -0.),
            (2, 0.),
            (5, -2.),
            (6, -5.),
            (7, -7.),
        ];
        for top_p in [0.01, 0.5, 0.95, 1.] {
            for min_p in [0., 0.1, 1.] {
                let ops = Processors {
                    top_p,
                    min_p,
                    ..Default::default()
                };
                assert!(ops.cutoffs_only());
                for k in 1..logits.len() {
                    for t in [0., f64::MIN_POSITIVE, 0.7, 1., f64::MAX] {
                        let policy = TopKPolicy::new(k, t, 41).unwrap();
                        let prefix = &ordered[..policy.count(logits.len()).unwrap()];
                        for i in 0..13 {
                            assert_eq!(
                                ops.select_prefix(policy, logits.len(), i, prefix).unwrap(),
                                ops.select(policy, &logits, &[1, 2, 1], i, None).unwrap()
                            );
                        }
                    }
                }
            }
        }
        let ops = Processors::default();
        let policy = TopKPolicy::new(2, 1., 1).unwrap();
        for bad in [
            [(4, 1.), (1, 1.)],
            [(0, 1.), (1, f32::NAN)],
            [(1, 1.), (1, 1.)],
        ] {
            assert!(ops.select_prefix(policy, logits.len(), 3, &bad).is_err());
        }
        for change in [
            Processors {
                top_logprobs: Some(0),
                ..Default::default()
            },
            Processors {
                presence_penalty: 0.1,
                ..Default::default()
            },
            Processors {
                frequency_penalty: -0.3,
                ..Default::default()
            },
            Processors {
                repetition_penalty: 1.2,
                ..Default::default()
            },
            Processors {
                allowed_ids: Some(vec![0, 1]),
                ..Default::default()
            },
            Processors {
                logit_bias: [(0, -1.)].into(),
                ..Default::default()
            },
        ] {
            assert!(!change.cutoffs_only());
        }
    }

    // Frozen pre-optimization sampler: differential checks must cover the old
    // processing, full ranking, random coordinates and normalization together.
    impl Processors {
        fn legacy_select_with(
            &self,
            policy: TopKPolicy,
            logits: &[f32],
            history: &[u32],
            position: u64,
            grammar: Option<&[u32]>,
            full_gumbel: bool,
        ) -> Result<Sample> {
            let vocab = logits.len();
            let k = policy.count(vocab)?;
            let gumbel = full_gumbel && policy.k() == vocab;
            let legal = self.legal(vocab, grammar)?;
            check_ids(vocab, history)?;
            if logits.iter().any(|x| !x.is_finite()) {
                return Err(invalid("nonfinite sampling logit"));
            }
            let mut counts = vec![0usize; vocab];
            for &id in history {
                counts[id as usize] += 1;
            }
            let process = |id: u32, scale: f64| {
                let mut score = f64::from(logits[id as usize]) * scale;
                let count = counts[id as usize];
                if count != 0 {
                    score = if score < 0. {
                        score * self.repetition_penalty
                    } else {
                        score / self.repetition_penalty
                    };
                    score -=
                        scale * (self.presence_penalty + self.frequency_penalty * count as f64);
                }
                if let Some(&bias) = self.logit_bias.get(&id) {
                    score += scale * bias;
                }
                score
            };
            let row = |id| (id, process(id, 1.));
            let mut rows: Vec<_> = match legal {
                Some(ids) => ids.into_iter().map(row).collect(),
                None => (0..vocab as u32).map(row).collect(),
            };
            // Exceptional repetition factors can overflow an individual score or
            // the gap between scores. Retry with a common power-of-two scaling of
            // utilities and temperature. Even MAX_FLOAT / min_subnormal then fits.
            let mut scale = 1.;
            if rows.iter().any(|r| r.1.abs() > f64::MAX / 2.) {
                scale = 2f64.powi(-256);
                for (id, score) in &mut rows {
                    *score = process(*id, scale);
                }
            }
            rows.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            let best = rows[0].1;
            let t = policy.temperature();
            let temperature = if t == 0. { scale } else { scale * t };
            let relative = |s: f64| {
                if s == best {
                    0.
                } else {
                    ((s - best) / temperature).max(-f64::MAX)
                }
            };
            let limit = k.min(rows.len());
            let need_mass = self.top_p < 1. || self.min_p > 0. || !gumbel;
            let mass: Vec<_> = if need_mass && limit > 1 {
                rows[..limit].iter().map(|r| relative(r.1).exp()).collect()
            } else {
                Vec::new()
            };
            let candidates = if self.top_p < 1. && limit > 1 {
                nucleus_len(&mass, self.top_p)
            } else {
                limit
            };
            let candidates = if candidates > 1 && self.min_p > 0. {
                mass[..candidates].partition_point(|&p| p >= self.min_p)
            } else {
                candidates
            };
            let token = if candidates == 1 {
                rows[0].0
            } else if gumbel {
                // The Philox counter for an ID does not move when a mask changes.
                let draw = GumbelDraw::new(policy.seed(), position, temperature)?;
                let mut noise = vec![0.; vocab];
                draw.noise(0, &mut noise);
                let mut winner = (u32::MAX, f64::NEG_INFINITY);
                for &(id, score) in &rows[..candidates] {
                    let key = draw.key(score, noise[id as usize]);
                    if key > winner.1 || (key == winner.1 && id < winner.0) {
                        winner = (id, key);
                    }
                }
                winner.0
            } else {
                // Match TopKPolicy::select_ranked's finite SplitMix draw, including
                // its summation order and fallback at a rounded upper endpoint.
                let u =
                    (draw_word(policy.seed(), position) >> 11) as f64 * (1. / (1u64 << 53) as f64);
                let mass = &mass[..candidates];
                let threshold = u * mass.iter().sum::<f64>();
                let mut sum = 0.;
                let mut chosen = rows[0].0;
                for (&(id, _), &m) in rows.iter().zip(mass) {
                    if m > 0. {
                        chosen = id;
                        sum += m;
                        if threshold < sum {
                            break;
                        }
                    }
                }
                chosen
            };
            let mut sample = Sample {
                token,
                logprob: None,
                top_logprobs: Vec::new(),
            };
            if let Some(n) = self.top_logprobs {
                // Accumulate the smaller masses first, then use ln_1p for a
                // dominant winner whose remaining probability may be below 1 ulp.
                let tail = rows[1..]
                    .iter()
                    .rev()
                    .map(|r| relative(r.1).exp())
                    .sum::<f64>();
                let normalizer = tail.ln_1p();
                for (i, &(id, score)) in rows.iter().enumerate() {
                    let logprob = relative(score) - normalizer;
                    if i < n {
                        sample.top_logprobs.push((id, logprob));
                    }
                    if id == token {
                        sample.logprob = Some(logprob);
                    }
                    if i + 1 >= n && sample.logprob.is_some() {
                        break;
                    }
                }
            }
            Ok(sample)
        }
    }

    fn policy(k: usize, t: f64) -> TopKPolicy {
        TopKPolicy::new(k, t, 0).unwrap()
    }

    fn assert_same_sample(actual: &Sample, expected: &Sample) {
        assert_eq!(actual.token, expected.token);
        assert_eq!(
            actual.logprob.map(f64::to_bits),
            expected.logprob.map(f64::to_bits)
        );
        assert_eq!(
            actual
                .top_logprobs
                .iter()
                .map(|&(id, p)| (id, p.to_bits()))
                .collect::<Vec<_>>(),
            expected
                .top_logprobs
                .iter()
                .map(|&(id, p)| (id, p.to_bits()))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn optimized_draws_match_original_full_sort_bit_for_bit() -> Result<()> {
        let mut state = 0x1729_5a3d_e102_8b67u64;
        let generated: Vec<f32> = (0..33)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state >> 32) % 19) as f32 - 9.
            })
            .collect();
        let tied: Vec<f32> = (0..33).map(|i| if i % 2 == 0 { -0. } else { 0. }).collect();
        let extremes: Vec<f32> = (0..33)
            .map(|i| {
                [
                    f32::MAX,
                    -f32::MAX,
                    f32::from_bits(1),
                    -f32::from_bits(1),
                    0.,
                    -0.,
                ][i % 6]
            })
            .collect();
        let profiles = [
            Processors::default(),
            Processors {
                allowed_ids: Some(vec![32, 4, 2, 0, 2]),
                ..Default::default()
            },
            Processors {
                logit_bias: BTreeMap::from([(0, -0.), (1, 100.), (32, -100.)]),
                ..Default::default()
            },
            Processors {
                frequency_penalty: -1.5,
                presence_penalty: 0.5,
                repetition_penalty: 2.,
                ..Default::default()
            },
            Processors {
                repetition_penalty: f64::from_bits(1),
                ..Default::default()
            },
            Processors {
                repetition_penalty: f64::MAX,
                ..Default::default()
            },
            Processors {
                top_p: 0.75f64.next_up(),
                min_p: 0.125,
                ..Default::default()
            },
            Processors {
                min_p: 1.,
                frequency_penalty: -0.,
                presence_penalty: -0.,
                ..Default::default()
            },
        ];
        for logits in [&generated, &tied, &extremes] {
            for profile in &profiles {
                for top_logprobs in [None, Some(0), Some(5)] {
                    let mut ops = profile.clone();
                    ops.top_logprobs = top_logprobs;
                    for t in [0., f64::from_bits(1), 0.7, 1., f64::MAX] {
                        for k in [1, 3, logits.len()] {
                            for full_gumbel in [false, true] {
                                for (seed, position, history, grammar) in [
                                    (0, 0, &[][..], None),
                                    (7123, 17, &[0, 1, 1, 2, 32][..], Some(&[32, 4, 3, 1, 4][..])),
                                    (
                                        u64::MAX,
                                        u64::MAX,
                                        &[0, 0, 1, 1, 2, 2, 4, 4, 32][..],
                                        Some(&[32][..]),
                                    ),
                                ] {
                                    let p = TopKPolicy::new(k, t, seed)?;
                                    let expected = ops.legacy_select_with(
                                        p,
                                        logits,
                                        history,
                                        position,
                                        grammar,
                                        full_gumbel,
                                    )?;
                                    let actual = ops.select_with(
                                        p,
                                        logits,
                                        history,
                                        position,
                                        grammar,
                                        full_gumbel,
                                    )?;
                                    assert_same_sample(&actual, &expected);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn optimized_validation_matches_original_errors() {
        let opts = Processors::default();
        for (logits, history, grammar) in [
            (&[][..], &[][..], None),
            (&[0., 1.][..], &[2][..], None),
            (&[0., f32::NAN][..], &[][..], Some(&[0][..])),
            (&[0., f32::INFINITY][..], &[][..], None),
            (&[0., f32::NEG_INFINITY][..], &[][..], None),
            (&[0., 1.][..], &[][..], Some(&[][..])),
            (&[0., 1.][..], &[][..], Some(&[2][..])),
        ] {
            let p = policy(1, 0.);
            let expected = opts
                .legacy_select_with(p, logits, history, 0, grammar, true)
                .unwrap_err();
            let actual = opts
                .select_with(p, logits, history, 0, grammar, true)
                .unwrap_err();
            assert_eq!(
                (actual.kind(), actual.to_string()),
                (expected.kind(), expected.to_string())
            );
        }
    }

    #[test]
    fn relative_probability_floor_preserves_ties_and_full_probabilities() -> Result<()> {
        let logits = [2., 0., 2., 1.];
        let mut p = Processors {
            min_p: 1.,
            top_logprobs: Some(4),
            ..Default::default()
        };
        let mut seen = [false; 4];
        for i in 0..80 {
            let s = p.select(policy(4, 1.), &logits, &[], i, None)?;
            seen[s.token as usize] = true;
            assert_eq!(s.top_logprobs.len(), 4);
            assert!(s.logprob.unwrap() < -2f64.ln());
        }
        assert_eq!(seen, [true, false, true, false]);
        p.min_p = 0.5;
        // The threshold applies to the temperature-scaled mass, including
        // when the legal distribution is restricted by a grammar.
        for t in [0.1, 1.] {
            for i in 0..20 {
                assert_eq!(
                    p.select(policy(3, t), &logits, &[], i, Some(&[1, 3]))?
                        .token,
                    3
                );
            }
        }
        p.min_p = 1.01;
        assert!(p.validate(4).is_err());
        Ok(())
    }

    #[test]
    fn unchanged_seeded_paths_with_and_without_reporting() -> Result<()> {
        for (scores, k) in [
            (&[0f32, -0., 0., 5., 2.][..], 2),
            (&[-1., 2., 2., 1., -3.], 4),
            (&[-0., 0., -0., 0., -0.], 5),
            (&[f32::MAX, -f32::MAX, 0.], 3),
        ] {
            for t in [0., f64::from_bits(1), 0.1, 1., 3., f64::MAX] {
                let p = TopKPolicy::new(k, t, 7123)?;
                for pos in [0, 1, 2, 12, 1 << 40, u64::MAX] {
                    let expected = if k == scores.len() {
                        GumbelDraw::new(p.seed(), pos, t)?.from_scores(scores)?.row as u32
                    } else {
                        p.select_logits(scores, pos)?
                    };
                    for top_logprobs in [None, Some(0), Some(3)] {
                        let options = Processors {
                            top_logprobs,
                            ..Default::default()
                        };
                        let sample = options.select(p, scores, &[1, 2], pos, None)?;
                        assert_eq!(sample.token, expected);
                        assert_eq!(sample, options.select(p, scores, &[], pos, None)?);
                        assert_eq!(sample.logprob.is_some(), top_logprobs.is_some());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn intersection_forced_only_without_probabilities_and_empty_is_error() -> Result<()> {
        let mut settings = Processors {
            allowed_ids: Some(vec![3, 1, 3]),
            ..Default::default()
        };
        assert_eq!(settings.forced(4, None)?, None);
        assert_eq!(settings.forced(4, Some(&[2, 3, 3]))?, Some(3));
        assert!(settings.forced(4, Some(&[2, 0])).is_err());
        assert!(settings.forced(4, Some(&[3, 4])).is_err());
        assert!(settings.forced(4, Some(&[])).is_err());
        settings.top_logprobs = Some(0);
        assert_eq!(settings.forced(4, Some(&[3]))?, None);
        let only = settings.select(policy(4, 1.), &[0.; 4], &[], 4, Some(&[3]))?;
        assert_eq!(
            only,
            Sample {
                token: 3,
                logprob: Some(0.),
                top_logprobs: vec![]
            }
        );
        assert!(
            settings
                .select(policy(4, 1.), &[0.; 4], &[], 4, Some(&[0]))
                .is_err()
        );
        assert_eq!(Processors::default().forced(1, None)?, Some(0));
        Ok(())
    }

    #[test]
    fn nucleus_is_global_or_inside_top_k_and_logprobs_stay_unfiltered() -> Result<()> {
        let settings = Processors {
            top_p: 0.5,
            top_logprobs: Some(5),
            ..Default::default()
        };
        let scores = [-0., 0., 0., -0.];
        let mut seen = [false; 4];
        for pos in 0..64 {
            let a = settings.select(policy(4, 1.), &scores, &[], pos, None)?;
            let b = settings.select(policy(2, 1.), &scores, &[], pos, None)?;
            seen[a.token as usize] = true;
            assert_eq!(b.token, 0);
            assert_eq!(a.top_logprobs, b.top_logprobs);
            for (i, (id, l)) in a.top_logprobs.iter().enumerate() {
                assert_eq!(*id, i as u32);
                assert!((l.exp() - 0.25).abs() < 1e-15);
            }
        }
        assert_eq!(seen, [true, true, false, false]);
        assert_eq!(nucleus_len(&[1., 0.5, 0.25, 0.25], 0.75), 2);
        assert_eq!(nucleus_len(&[1., 0.5, 0.25, 0.25], 0.75f64.next_up()), 3);
        assert!(nucleus_len(&[1., 1e-16, 1e-16, 1e-16, 1e-16], 1f64.next_down()) > 1);
        Ok(())
    }

    #[test]
    fn original_ids_keep_their_noise_and_selected_logprob_can_be_outside_top_list() -> Result<()> {
        let options = Processors {
            allowed_ids: Some(vec![4, 2, 1]),
            top_logprobs: Some(1),
            ..Default::default()
        };
        let s = options.select(policy(2, 1.), &[0.; 5], &[], 1, None)?;
        assert_eq!(s.token, 2);
        assert_eq!(s.top_logprobs.len(), 1);
        assert_eq!(s.top_logprobs[0].0, 1);
        assert_eq!(s.logprob, Some(s.top_logprobs[0].1));
        for pos in 1..30 {
            let mut noise = [0.; 5];
            GumbelDraw::new(0, pos, 1.)?.noise(0, &mut noise);
            let id = if noise[2] > noise[4] { 2 } else { 4 };
            let a = options.select(policy(5, 1.), &[0.; 5], &[], pos, Some(&[4, 2]))?;
            assert_eq!(a.token, id);
        }
        Ok(())
    }

    #[test]
    fn penalties_bias_and_greedy_temperature_use_the_supplied_history() -> Result<()> {
        let options: Processors = serde_json::from_str(
            r#"{
            "frequency_penalty":0.5, "presence_penalty":0.25, "repetition_penalty":2,
            "logit_bias":{"0":0.5,"1":1}, "top_logprobs":20, "top_p":0.01
        }"#,
        )
        .unwrap();
        let scores = [2., -2., 0., 1000.];
        for (t, denominator) in [(0., 1.), (0.5, 0.5)] {
            let sample = options.select(policy(1, t), &scores, &[0, 0, 1], 7, Some(&[0, 1, 2]))?;
            assert_eq!(sample.token, 0);
            // Repetition gives [1,-4,0]. Counts, presence and bias give [0.25,-3.75,0].
            assert_eq!(
                sample.top_logprobs.iter().map(|v| v.0).collect::<Vec<_>>(),
                [0, 2, 1]
            );
            let logs = sample.top_logprobs;
            assert!((logs.iter().map(|r| r.1.exp()).sum::<f64>() - 1.).abs() < 1e-14);
            assert!((logs[0].1 - logs[1].1 - 0.25 / denominator).abs() < 1e-14);
            assert!((logs[0].1 - logs[2].1 - 4. / denominator).abs() < 1e-14);
        }
        Ok(())
    }

    #[test]
    fn finite_extremes_and_dominant_winner_keep_finite_reports() -> Result<()> {
        for repetition_penalty in [f64::from_bits(1), 1., f64::MAX] {
            let opts = Processors {
                repetition_penalty,
                top_logprobs: Some(3),
                ..Default::default()
            };
            for t in [0., f64::from_bits(1), 1., f64::MAX] {
                let s = opts.select(policy(3, t), &[f32::MAX, -f32::MAX, 1.], &[0, 1], 32, None)?;
                assert!(s.top_logprobs.iter().all(|r| r.1.is_finite() && r.1 <= 0.));
                assert!((s.top_logprobs.iter().map(|r| r.1.exp()).sum::<f64>() - 1.).abs() < 1e-14);
            }
        }
        let opts = Processors {
            top_logprobs: Some(0),
            ..Default::default()
        };
        let s = opts.select(policy(1, 0.), &[0., -50.], &[], 0, None)?;
        assert_eq!(s.logprob, Some(-(-50f64).exp().ln_1p()));
        Ok(())
    }

    #[test]
    fn reject_bad_extents_and_nonfinite_inputs() {
        for opts in [
            Processors {
                allowed_ids: Some(vec![]),
                ..Default::default()
            },
            Processors {
                allowed_ids: Some(vec![3]),
                ..Default::default()
            },
            Processors {
                top_logprobs: Some(21),
                ..Default::default()
            },
            Processors {
                top_p: f64::NAN,
                ..Default::default()
            },
            Processors {
                top_p: 0.,
                ..Default::default()
            },
            Processors {
                frequency_penalty: 2.1,
                ..Default::default()
            },
            Processors {
                presence_penalty: f64::INFINITY,
                ..Default::default()
            },
            Processors {
                repetition_penalty: 0.,
                ..Default::default()
            },
            Processors {
                logit_bias: BTreeMap::from([(0, f64::NAN)]),
                ..Default::default()
            },
            Processors {
                logit_bias: BTreeMap::from([(4, 0.)]),
                ..Default::default()
            },
        ] {
            assert!(opts.validate(3).is_err());
        }
        let opts = Processors::default();
        assert!(opts.validate(0).is_err());
        assert!(opts.select(policy(2, 1.), &[0.], &[], 0, None).is_err());
        assert!(opts.select(policy(1, 0.), &[0.], &[1], 0, None).is_err());
        assert!(
            opts.select(policy(1, 0.), &[0., f32::NAN], &[], 0, None)
                .is_err()
        );
    }
}
