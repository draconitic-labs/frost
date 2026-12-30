use super::{LAYERS, Prefix};
use crate::delta::{DeltaProgram, DeltaState};
use crate::format::invalid;
use crate::ple::{ModelIdentity, Request};
use sha2::{Digest, Sha256};
use std::io::Result;

const MAGIC: &[u8; 8] = b"DRQWP201";
const HEADER: usize = 8 + 64 + 16 + 8 + 32 + (LAYERS + 1) * 8;

/// The dense option explicitly carries every accumulator. The other modes
/// allow the recurrent layer to choose its shorter exact representation.
#[derive(Clone, Copy)]
pub enum Checkpoint {
    Dense,
    SelfContained,
    LexicalReferences,
}

pub struct PrefixState {
    pub(super) identity: ModelIdentity,
    pub(super) id: u128,
    pub(super) position: u64,
    pub(super) tokens: Sha256,
    pub(super) delta: [DeltaState; LAYERS],
    pub(super) ple: Request,
}

impl PrefixState {
    pub fn position(&self) -> u64 {
        self.position
    }

    pub(super) fn native_snapshot_bytes(&self) -> Option<usize> {
        let mut bytes = HEADER + 32 + self.ple.snapshot_bytes();
        for d in &self.delta {
            bytes += d.native_snapshot_bytes()?;
        }
        Some(bytes)
    }

    pub(super) fn native_image_bound(n: usize, program: DeltaProgram) -> usize {
        HEADER
            + 32
            + Request::snapshot_bound(n)
            + LAYERS * DeltaState::native_image_bound(n, program)
    }
}

impl Prefix<'_> {
    pub fn snapshot(&self, state: &PrefixState, mode: Checkpoint) -> Result<Vec<u8>> {
        if state.identity != self.identity
            || state.ple.position() != state.position
            || state.delta.iter().any(|d| d.position() != state.position)
        {
            return Err(invalid("inconsistent model or prefix state position"));
        }
        let recurrent = |index: usize| match mode {
            Checkpoint::Dense => self.blocks[index]
                .attention
                .snapshot_dense(&state.delta[index]),
            _ => self.blocks[index].attention.snapshot(&state.delta[index]),
        };
        let sections = [
            recurrent(0)?,
            recurrent(1)?,
            match mode {
                Checkpoint::Dense | Checkpoint::SelfContained => state.ple.snapshot(),
                Checkpoint::LexicalReferences => state.ple.snapshot_with_references().1,
            },
        ];
        let mut out =
            Vec::with_capacity(HEADER + sections.iter().map(Vec::len).sum::<usize>() + 32);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&state.identity.body_sha256);
        out.extend_from_slice(&state.identity.table_sha256);
        out.extend_from_slice(&state.id.to_le_bytes());
        out.extend_from_slice(&state.position.to_le_bytes());
        out.extend_from_slice(&state.tokens.clone().finalize());
        for section in &sections {
            out.extend_from_slice(&(section.len() as u64).to_le_bytes());
        }
        for section in sections {
            out.extend_from_slice(&section);
        }
        let sha = Sha256::digest(&out);
        out.extend_from_slice(&sha);
        Ok(out)
    }

    pub fn restore(&self, id: u128, prefix: &[u32], bytes: &[u8]) -> Result<PrefixState> {
        if bytes.len() < HEADER + 32
            || &bytes[..8] != MAGIC
            || bytes[8..40] != self.identity.body_sha256
            || bytes[40..72] != self.identity.table_sha256
            || bytes[72..88] != id.to_le_bytes()
            || bytes[88..96] != (prefix.len() as u64).to_le_bytes()
            || prefix.iter().any(|t| *t >= self.vocab)
        {
            return Err(invalid(
                "invalid prefix checkpoint or model/request/position mismatch",
            ));
        }
        let mut tokens = Sha256::new();
        for t in prefix {
            tokens.update(t.to_le_bytes());
        }
        let (data, sum) = bytes.split_at(bytes.len() - 32);
        if tokens.clone().finalize()[..] != bytes[96..128] || Sha256::digest(data)[..] != *sum {
            return Err(invalid("token prefix or checkpoint digest mismatch"));
        }
        let mut sections = [&[][..]; LAYERS + 1];
        let mut body = &data[HEADER..];
        for (word, section) in data[128..HEADER].chunks_exact(8).zip(&mut sections) {
            let n = usize::try_from(u64::from_le_bytes(word.try_into().unwrap()))
                .map_err(|_| invalid("prefix section too large"))?;
            (*section, body) = body
                .split_at_checked(n)
                .ok_or_else(|| invalid("truncated prefix section"))?;
        }
        if !body.is_empty() {
            return Err(invalid("unexpected trailing prefix checkpoint data"));
        }
        let position = prefix.len() as u64;
        let delta = [
            self.blocks[0].attention.restore(sections[0])?,
            self.blocks[1].attention.restore(sections[1])?,
        ];
        if delta.iter().any(|s| s.position() != position) {
            return Err(invalid(
                "recurrent position disagrees with prefix checkpoint",
            ));
        }
        let ple = self.ple.restore(id, position, sections[2])?;
        Ok(PrefixState {
            identity: self.identity,
            id,
            position,
            tokens,
            delta,
            ple,
        })
    }
}
