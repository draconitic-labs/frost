use super::{Checkpoint, ExpertOrder, ScoreRows, TextModel, TextRequest};
use crate::format::invalid;
use crate::sampling::TopKPolicy;
use sha2::{Digest, Sha256};
use std::io::Result;

const MAGIC: &[u8; 8] = b"DRQSMPL1";
const EMPTY: u32 = u32::MAX;

/// A numerical request and its pending sampled token. The token enters the model only on advance.
pub struct SampledText {
    state: TextRequest,
    policy: TopKPolicy,
    pending: Option<u32>,
}

impl SampledText {
    pub fn new(model: &TextModel<'_>, id: u128, journal: bool, policy: TopKPolicy) -> Result<Self> {
        policy.count(model.vocabulary())?;
        Ok(Self {
            state: model.request(id, journal),
            policy,
            pending: None,
        })
    }

    pub fn policy(&self) -> TopKPolicy {
        self.policy
    }
    pub fn position(&self) -> u64 {
        self.state.position()
    }
    pub fn ready_token(&self) -> Option<u32> {
        self.pending
    }

    /// Extend the prefix with supplied tokens and prepare one decision for its last position.
    /// An empty slice reads or retries the current decision.
    pub fn push(&mut self, model: &mut TextModel<'_>, tokens: &[u32]) -> Result<u32> {
        self.push_with(model, tokens, |m, s, p| m.sample_token(s, p))
    }

    /// Use a prepared output head to choose from the same numerical request and sampling policy.
    /// If selection fails after the forward pass, retry with an empty token slice on any matching head.
    pub fn push_with(
        &mut self,
        model: &mut TextModel<'_>,
        tokens: &[u32],
        select: impl FnOnce(&TextModel<'_>, &mut TextRequest, TopKPolicy) -> Result<u32>,
    ) -> Result<u32> {
        if tokens.is_empty() {
            model.last_hidden(&self.state)?;
            if let Some(id) = self.pending {
                return Ok(id);
            }
        } else {
            let before = self.position();
            let result = model.run(
                &mut self.state,
                tokens,
                ScoreRows::Deferred,
                &mut [],
                ExpertOrder::Grouped,
                None,
            );
            if result.is_ok() || self.position() != before {
                self.pending = None;
            }
            result?;
        }
        let id = select(model, &mut self.state, self.policy)?;
        if id as usize >= model.vocabulary() {
            return Err(invalid("output head returned an invalid sampled token"));
        }
        self.pending = Some(id);
        Ok(id)
    }

    pub fn advance(&mut self, model: &mut TextModel<'_>) -> Result<u32> {
        self.advance_with(model, |m, s, p| m.sample_token(s, p))
    }

    pub fn advance_with(
        &mut self,
        model: &mut TextModel<'_>,
        select: impl FnOnce(&TextModel<'_>, &mut TextRequest, TopKPolicy) -> Result<u32>,
    ) -> Result<u32> {
        let id = self
            .pending
            .ok_or_else(|| invalid("no sampled token to consume"))?;
        self.push_with(model, &[id], select)
    }

    /// Materialize the current exact logits without consuming or replacing the sampled token.
    pub fn scores(&mut self, model: &TextModel<'_>, out: &mut [f32]) -> Result<()> {
        model.scores(&mut self.state, out)
    }

    pub fn snapshot(&self, model: &TextModel<'_>, mode: Checkpoint) -> Result<Vec<u8>> {
        if self.pending.is_some() != (self.position() != 0) {
            return Err(invalid("sample the current position before parking"));
        }
        let mut image = model.snapshot(&self.state, mode)?;
        let hash_start = image.len() - 32;
        image.extend_from_slice(MAGIC);
        image.extend_from_slice(&(self.policy.k() as u32).to_le_bytes());
        image.extend_from_slice(&self.pending.unwrap_or(EMPTY).to_le_bytes());
        image.extend_from_slice(&self.policy.seed().to_le_bytes());
        image.extend_from_slice(&self.policy.temperature().to_bits().to_le_bytes());
        // Bind the numerical checksum and sampling trailer. Restore verifies the numerical image itself.
        let checksum = Sha256::digest(&image[hash_start..]);
        image.extend_from_slice(&checksum);
        Ok(image)
    }

    pub fn restore(model: &TextModel<'_>, id: u128, tokens: &[u32], image: &[u8]) -> Result<Self> {
        if image.len() < 96 {
            return Err(invalid("truncated sampled request"));
        }
        let (body, trailer) = image.split_at(image.len() - 64);
        let mut hash = Sha256::new();
        hash.update(&body[body.len() - 32..]);
        hash.update(&trailer[..32]);
        if &trailer[..8] != MAGIC || hash.finalize()[..] != trailer[32..] {
            return Err(invalid("invalid sampled request checksum or version"));
        }
        let k = u32::from_le_bytes(trailer[8..12].try_into().unwrap()) as usize;
        let next = u32::from_le_bytes(trailer[12..16].try_into().unwrap());
        let seed = u64::from_le_bytes(trailer[16..24].try_into().unwrap());
        let temperature = f64::from_le_bytes(trailer[24..32].try_into().unwrap());
        let policy = TopKPolicy::new(k, temperature, seed)?;
        policy.count(model.vocabulary())?;
        let pending = match next {
            EMPTY if tokens.is_empty() => None,
            row if !tokens.is_empty() && (row as usize) < model.vocabulary() => Some(row),
            _ => return Err(invalid("sampled token and prefix disagree")),
        };
        Ok(Self {
            state: model.restore(id, tokens, body)?,
            policy,
            pending,
        })
    }
}
