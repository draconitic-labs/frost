//! Stream complete native hybrid sections (DRREQ001) or resident dense
//! pages. DRREQ002 keeps
//! the original request header and final SHA-256. Only KV traversal changes
//! from layer-major to [stage, bundle, layer, K/V, valid row, coordinate].
//! The stage plan is already part of the model key. Never export page slack.
use super::{LoadPool, Model, Numerical, Prepared, Request, Result};
use crate::{
    checkpoint,
    decoder::{Decoder, History, State},
};
use sha2::{Digest, Sha256};
use std::io::{self, Read, Seek, SeekFrom, Write};

impl Model {
    fn resident(&self) -> Option<&Decoder<'_>> {
        match self.inner.borrow_dependent() {
            Prepared::Dense { model, .. } if !model.stages.is_empty() => Some(model),
            _ => None,
        }
    }

    /// Exact encoded length and bounded writer scratch for an HTTP image.
    /// Existing state and promised growth remain separate admission charges.
    pub fn native_image_cost(&self, r: &Request) -> Result<(usize, usize)> {
        self.check(r)?;
        let Numerical::Qwen4(s) = &r.state else {
            return Err("expected a native hybrid request".into());
        };
        let (payload, scratch) = s
            .native_image_cost()
            .ok_or("expected a native hybrid request")?;
        let header = checkpoint::HEADER + 4 * r.tokens.len();
        Ok((header + payload + 32, scratch.max(header + 4096)))
    }

    /// Additional host memory above the existing state claim.
    pub fn park_staging(&self, request: &Request) -> Result<usize> {
        self.check(request)?;
        if self.native_hybrid() {
            return Ok(self.native_image_cost(request)?.1);
        }
        let n = request.tokens.len();
        Ok(match self.resident() {
            Some(model) => staging(model, n),
            None => self.state_budget(n).saturating_mul(3),
        })
    }

    /// Check identity, context and page layout before granting any device
    /// space or allocating buffers based on a file's declared extent.
    pub fn resume_staging(&self, header: &[u8; 48], size: usize) -> Result<(usize, usize)> {
        let n = self.checkpoint_extent(header)?;
        let paged = &header[..8] == checkpoint::PAGED;
        if !paged
            && let Prepared::Qwen4 { model, .. } = self.inner.borrow_dependent()
            && model.native()
        {
            let bound = model.native_read_bound(n).max(checkpoint::HEADER + 4 * n);
            return Ok((n, bound + 4096));
        }
        if !paged && self.resident().is_none() {
            return Ok((n, size));
        }
        let model = self
            .resident()
            .ok_or("page checkpoint requires resident CUDA")?;
        let c = &model.cfg;
        let bytes = c
            .kv_width()
            .checked_mul(c.num_hidden_layers)
            .and_then(|w| w.checked_mul(n))
            .and_then(|w| w.checked_add(n + c.hidden_size))
            .and_then(|w| w.checked_mul(4))
            .and_then(|b| b.checked_add(checkpoint::HEADER + 32));
        if bytes != Some(size) {
            return Err("invalid page checkpoint length".into());
        }
        let scratch = staging(model, n);
        Ok((
            n,
            if paged {
                scratch
            } else {
                size.saturating_add(scratch)
            },
        ))
    }

    /// The caller publishes the destination only after this returns successfully.
    pub fn write_snapshot(&self, r: &Request, mut output: impl Write) -> Result<()> {
        self.check(r)?;
        if r.tokens.is_empty() {
            return Err("cannot park an empty request".into());
        }
        if !self.native_hybrid() && self.resident().is_none() {
            output.write_all(&self.snapshot(r)?)?;
            return Ok(());
        }
        let mut hash = Sha256::new();
        let mut write = |bytes: &[u8]| {
            hash.update(bytes);
            output.write_all(bytes)
        };
        match (self.inner.borrow_dependent(), &r.state) {
            (Prepared::Qwen4 { model, .. }, Numerical::Qwen4(s)) => {
                write(&checkpoint::header(r, b"DRREQ001", 0))?;
                model.write_native(s, &mut write)?;
            }
            (
                Prepared::Dense { .. },
                Numerical::Dense(State {
                    past: History::Cuda(stages),
                    hidden,
                    len,
                }),
            ) if *len == r.tokens.len() => {
                let mut prefix = checkpoint::header(r, checkpoint::PAGED, hidden.len() * 4);
                prefix.extend(hidden.iter().flat_map(|v| v.to_le_bytes()));
                write(&prefix)?;
                drop(prefix);
                for stage in stages {
                    stage.stream(*len, &mut write)?;
                }
            }
            _ => return Err("inconsistent native checkpoint state".into()),
        }
        output.write_all(&hash.finalize())?;
        Ok(())
    }

    /// Restore under the worker's staged admission. Only resident dense state
    /// needs device space during decoding. If it would displace a live peer,
    /// validate the whole file first, using the same bounded staging grant.
    pub fn read_snapshot_in(
        &self,
        header: &[u8; 48],
        size: usize,
        mut rest: impl Read + Seek,
        admission: &LoadPool<'_>,
    ) -> Result<Request> {
        let Some(model) = self.resident() else {
            let request = self.read_snapshot(header, size, rest)?;
            debug_assert_eq!(request.device_bytes(), 0);
            admission.try_commit()?;
            return Ok(request);
        };
        if admission.would_evict() {
            let (n, _) = self.resume_staging(header, size)?;
            let start = rest.stream_position()?;
            // Both dense layouts have the same prefix and BF16 payload type.
            // Their only difference is the order of the KV words.
            let mut prefix = vec![0; checkpoint::HEADER + 4 * (n + model.cfg.hidden_size)];
            prefix[..header.len()].copy_from_slice(header);
            rest.read_exact(&mut prefix[header.len()..])?;
            let (_, _, _, hidden) = checkpoint::decode_header(&prefix, n, self.vocabulary())?;
            if !checkpoint::finite_fp32(hidden) {
                return Err("nonfinite terminal hidden row".into());
            }
            let mut hash = Sha256::new();
            hash.update(&prefix);
            let mut left = size - prefix.len() - 32;
            drop(prefix);
            let mut buffer = [0; 4096];
            while left > 0 {
                let len = left.min(buffer.len());
                let chunk = &mut buffer[..len];
                rest.read_exact(chunk)?;
                checkpoint::check_dense_kv(chunk, true)?;
                hash.update(chunk);
                left -= len;
            }
            let mut digest = [0; 32];
            rest.read_exact(&mut digest)?;
            if hash.finalize()[..] != digest {
                return Err("checkpoint checksum mismatch".into());
            }
            // The ordinary decoder still validates the bytes it actually uses.
            rest.seek(SeekFrom::Start(start))?;
        }
        admission.try_commit()?;
        self.read_snapshot(header, size, rest)
    }

    /// Restore into private pages. Every failure (including the final hash)
    /// drops them before a new request can be published.
    pub fn read_snapshot(
        &self,
        header: &[u8; 48],
        size: usize,
        mut rest: impl Read,
    ) -> Result<Request> {
        let (n, _) = self.resume_staging(header, size)?;
        if &header[..8] != checkpoint::PAGED && !self.native_hybrid() {
            if size < checkpoint::HEADER + 32 {
                return Err("truncated request checkpoint".into());
            }
            let mut data = Vec::new();
            data.try_reserve_exact(size)?;
            data.extend_from_slice(header);
            data.resize(size, 0);
            rest.read_exact(&mut data[header.len()..])?;
            return self.restore(&data);
        }
        let mut hash = Sha256::new();
        hash.update(header);
        let mut read = |dst: &mut [u8]| -> io::Result<()> {
            rest.read_exact(dst)?;
            hash.update(&*dst);
            Ok(())
        };
        let width = self.resident().map_or(0, |m| m.cfg.hidden_size);
        let mut prefix = vec![0; checkpoint::HEADER + 4 * (n + width)];
        prefix[..header.len()].copy_from_slice(header);
        read(&mut prefix[header.len()..])?;
        let (tokens, policy, pending, hidden) =
            checkpoint::decode_header(&prefix, n, self.vocabulary())?;
        let state = match self.inner.borrow_dependent() {
            Prepared::Qwen4 { model, .. } => {
                let payload = size
                    .checked_sub(prefix.len() + 32)
                    .ok_or("truncated native request")?;
                drop(prefix);
                Numerical::Qwen4(Box::new(model.read_native(0, &tokens, payload, &mut read)?))
            }
            Prepared::Dense { model, .. } => {
                if !checkpoint::finite_fp32(hidden) {
                    return Err("nonfinite terminal hidden row".into());
                }
                let hidden: Vec<_> = hidden
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| f32::from_le_bytes(*x))
                    .collect();
                drop(prefix);
                let mut stages = Vec::with_capacity(model.stages.len());
                for stage in &model.stages {
                    stages.push(stage.read_bundles(n, |_, _, dst| {
                        read(dst)?;
                        checkpoint::check_dense_kv(dst, true)
                    })?);
                }
                Numerical::Dense(State {
                    len: n,
                    hidden,
                    past: History::Cuda(stages),
                })
            }
        };
        let mut digest = [0; 32];
        rest.read_exact(&mut digest)?;
        if hash.finalize()[..] != digest {
            return Err("checkpoint checksum mismatch".into());
        }
        Ok(Request {
            key: self.key(),
            tokens,
            policy,
            pending,
            state,
            valid: true,
        })
    }
}

fn staging(model: &Decoder<'_>, positions: usize) -> usize {
    let bundle = model
        .stages
        .iter()
        .map(|s| s.capacity().1)
        .max()
        .unwrap_or(0);
    bundle.max(checkpoint::HEADER + 8 * (positions + model.cfg.hidden_size)) + 4096
}
