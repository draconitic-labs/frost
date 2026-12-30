//! The native self-contained format has known section sizes before any
//! download. Keep DRQTEXT1 compatible while streaming one layer at a time.
use super::*;
use sha2::Sha256;

const MAGIC: &[u8; 8] = b"DRQTEXT1";
const SECTIONS: usize = 1 + (DEPTH - LAYERS) + 1;
const HEADER: usize = 16 + SECTIONS * 8;

impl TextRequest {
    fn native_lengths(&self) -> Option<[usize; SECTIONS]> {
        let mut lengths = [0; SECTIONS];
        lengths[0] = self.prefix.native_snapshot_bytes()?;
        for (size, layer) in lengths[1..].iter_mut().zip(&self.tail) {
            *size = match layer {
                History::Delta(d) => d.native_snapshot_bytes()?,
                History::Sparse(s) => QsaState::compact_image_bytes(s.position() as usize),
            };
        }
        lengths[SECTIONS - 1] = self.hidden.len() * 4;
        Some(lengths)
    }

    /// Encoded bytes, then auxiliary host bytes. The prefix builder holds
    /// its components and the concatenation. Delta may stage one download.
    pub(crate) fn native_image_cost(&self) -> Option<(usize, usize)> {
        let lengths = self.native_lengths()?;
        let scratch = 2 * lengths[0] + HEADER + 4096;
        Some((
            HEADER + lengths.iter().sum::<usize>() + 32,
            scratch.max(*lengths.iter().max()? + 4096),
        ))
    }

    fn header(&self) -> [u8; HEADER] {
        let mut header = [0; HEADER];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&u32::from(self.greedy.is_some()).to_le_bytes());
        header[12..16].copy_from_slice(&self.greedy.unwrap_or(0).to_le_bytes());
        header
    }
}

impl TextModel<'_> {
    fn visit_sections(
        &self,
        state: &TextRequest,
        mode: Checkpoint,
        mut append: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        if state.prefix.identity != self.prefix.identity || !state.valid_schedule(self.program) {
            return Err(invalid("text state positions or model mismatch"));
        }
        append(0, &self.prefix.snapshot(&state.prefix, mode)?)?;
        for (i, (block, history)) in self.tail.iter().zip(&state.tail).enumerate() {
            let section = match (&block.attention, history) {
                (Attention::Delta(a), History::Delta(s)) => match mode {
                    Checkpoint::Dense => a.snapshot_dense(s)?,
                    _ => a.snapshot(s)?,
                },
                (Attention::Sparse(a), History::Sparse(s)) => a.snapshot(s)?,
                _ => return Err(invalid("incompatible attention state")),
            };
            append(1 + i, &section)?;
        }
        let hidden: Vec<u8> = state.hidden.iter().flat_map(|v| v.to_le_bytes()).collect();
        append(SECTIONS - 1, &hidden)
    }

    pub fn snapshot(&self, state: &TextRequest, mode: Checkpoint) -> Result<Vec<u8>> {
        if self.native() && matches!(mode, Checkpoint::SelfContained) {
            let mut out = Vec::with_capacity(
                state
                    .native_image_cost()
                    .ok_or_else(|| invalid("expected native state"))?
                    .0,
            );
            self.write_native(state, |bytes| {
                out.extend_from_slice(bytes);
                Ok(())
            })?;
            return Ok(out);
        }
        let mut out = state.header().to_vec();
        self.visit_sections(state, mode, |index, bytes| {
            out[16 + index * 8..24 + index * 8]
                .copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(bytes);
            Ok(())
        })?;
        out.extend_from_slice(&Sha256::digest(&out));
        Ok(out)
    }

    pub(crate) fn write_native(
        &self,
        state: &TextRequest,
        mut write: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let sizes = state
            .native_lengths()
            .ok_or_else(|| invalid("expected native state"))?;
        let mut header = state.header();
        for (dst, len) in header[16..].chunks_exact_mut(8).zip(sizes) {
            dst.copy_from_slice(&(len as u64).to_le_bytes());
        }
        let mut hash = Sha256::new();
        hash.update(header);
        write(&header)?;
        self.visit_sections(state, Checkpoint::SelfContained, |i, bytes| {
            if bytes.len() != sizes[i] {
                return Err(invalid("unexpected native section size"));
            }
            hash.update(bytes);
            write(bytes)
        })?;
        write(&hash.finalize())
    }

    /// The largest possible single section for a trusted, bounded position.
    /// A bad directory cannot trigger allocations based on an untrusted u64.
    pub(crate) fn native_read_bound(&self, n: usize) -> usize {
        PrefixState::native_image_bound(n, self.program).max(QsaState::compact_image_bytes(n))
    }

    pub(crate) fn read_native(
        &self,
        id: u128,
        tokens: &[u32],
        size: usize,
        mut read: impl FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<TextRequest> {
        if !self.native() || size < HEADER + 32 || tokens.len() as u64 > CONTEXT {
            return Err(invalid("invalid native checkpoint size or program"));
        }
        let mut header = [0; HEADER];
        read(&mut header)?;
        let mut hash = Sha256::new();
        hash.update(header);
        let bound = self.native_read_bound(tokens.len());
        let request = self.restore_parts(id, tokens, &header, size - HEADER - 32, |len| {
            if len > bound {
                return Err(invalid("native text section exceeds bound"));
            }
            let mut bytes = vec![0; len];
            read(&mut bytes)?;
            hash.update(&bytes);
            Ok(bytes)
        })?;
        let mut digest = [0; 32];
        read(&mut digest)?;
        if hash.finalize()[..] != digest {
            return Err(invalid("whole-text snapshot checksum mismatch"));
        }
        Ok(request)
    }

    pub fn restore(&self, id: u128, tokens: &[u32], bytes: &[u8]) -> Result<TextRequest> {
        if bytes.len() < HEADER + 32 {
            return Err(invalid("truncated whole-text snapshot"));
        }
        let (data, sum) = bytes.split_at(bytes.len() - 32);
        if Sha256::digest(data)[..] != *sum {
            return Err(invalid("whole-text snapshot checksum mismatch"));
        }
        let (header, mut rest) = data.split_at(HEADER);
        self.restore_parts(id, tokens, header, rest.len(), |len| {
            let (part, tail) = rest
                .split_at_checked(len)
                .ok_or_else(|| invalid("truncated text section"))?;
            rest = tail;
            Ok(part)
        })
    }

    fn restore_parts<B: AsRef<[u8]>>(
        &self,
        id: u128,
        tokens: &[u32],
        header: &[u8],
        payload: usize,
        mut take: impl FnMut(usize) -> Result<B>,
    ) -> Result<TextRequest> {
        if &header[..8] != MAGIC || tokens.len() as u64 > CONTEXT {
            return Err(invalid("invalid whole-text snapshot header or position"));
        }
        let flag = u32::from_le_bytes(header[8..12].try_into().unwrap());
        let choice = u32::from_le_bytes(header[12..16].try_into().unwrap());
        let greedy = match flag {
            0 if choice == 0 => None,
            1 if !tokens.is_empty() && (choice as usize) < self.vocabulary() => Some(choice),
            _ => return Err(invalid("invalid saved greedy choice")),
        };
        let mut sizes = [0; SECTIONS];
        let mut left = payload;
        for (word, size) in header[16..].chunks_exact(8).zip(&mut sizes) {
            *size = usize::try_from(u64::from_le_bytes(word.try_into().unwrap()))
                .map_err(|_| invalid("text section too large"))?;
            left = left
                .checked_sub(*size)
                .ok_or_else(|| invalid("truncated text section"))?;
        }
        if left != 0 || sizes[SECTIONS - 1] != usize::from(!tokens.is_empty()) * HIDDEN * 4 {
            return Err(invalid("unexpected text section extent"));
        }
        // The nested prefix binds both shards, request ID, position and token history.
        let prefix = self.prefix.restore(id, tokens, take(sizes[0])?.as_ref())?;
        let tail = self
            .tail
            .iter()
            .zip(&sizes[1..SECTIONS - 1])
            .map(|(block, &len)| {
                let bytes = take(len)?;
                let state = match &block.attention {
                    Attention::Delta(a) => History::Delta(a.restore(bytes.as_ref())?),
                    Attention::Sparse(a) => History::Sparse(Box::new(a.restore(bytes.as_ref())?)),
                };
                if state.position() != prefix.position() {
                    return Err(invalid("attention position differs from text request"));
                }
                Ok(state)
            })
            .collect::<Result<Vec<_>>>()?;
        let hidden = take(sizes[SECTIONS - 1])?
            .as_ref()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        let state = TextRequest {
            prefix,
            tail,
            hidden,
            greedy,
            mtp: Default::default(),
            routes: self.native().then(Default::default),
        };
        if !state.valid_schedule(self.program) || state.hidden.iter().any(|x| !x.is_finite()) {
            return Err(invalid(
                "incompatible hybrid phase, merge history or hidden values",
            ));
        }
        Ok(state)
    }
}
