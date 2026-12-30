//! Read the required metadata from a Qwen4 GGUF pair or a BF16 SafeTensors embedding.
use super::{HEADS, HashSpec, Table};
use std::io::{Error, ErrorKind, Result};

pub(crate) fn invalid(msg: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, msg)
}

#[derive(Clone, Copy)]
pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid("offset overflow"))?;
        let data = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| invalid("truncated header"))?;
        self.pos = end;
        Ok(data)
    }
    pub(crate) fn boolean(&mut self) -> Result<bool> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("invalid GGUF boolean")),
        }
    }
    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub(crate) fn count(&mut self) -> Result<usize> {
        self.u64()?
            .try_into()
            .map_err(|_| invalid("unsupported count"))
    }
    pub(crate) fn string(&mut self) -> Result<&'a str> {
        let n = self.count()?;
        std::str::from_utf8(self.take(n)?).map_err(|_| invalid("metadata string encoding"))
    }
    fn skip_array(&mut self, kind: u32, n: usize) -> Result<()> {
        let size = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..n {
                    let len = self.count()?;
                    self.take(len)?;
                }
                return Ok(());
            }
            _ => return Err(invalid("unsupported GGUF array type")),
        };
        self.take(
            n.checked_mul(size)
                .ok_or_else(|| invalid("array too large"))?,
        )?;
        Ok(())
    }
    pub(crate) fn skip(&mut self, kind: u32) -> Result<()> {
        if kind == 9 {
            let k = self.u32()?;
            let n = self.count()?;
            self.skip_array(k, n)
        } else {
            self.skip_array(kind, 1)
        }
    }
    fn numbers<const N: usize>(&mut self, kind: u32) -> Result<[u64; N]> {
        if kind != 9 {
            return Err(invalid("expected numeric array"));
        }
        let ty = self.u32()?;
        if self.count()? != N {
            return Err(invalid("unexpected hash array size"));
        }
        let mut result = [0; N];
        for x in &mut result {
            *x = match ty {
                4 | 5 => u64::from(self.u32()?),
                10 | 11 => self.u64()?,
                _ => return Err(invalid("hash element type")),
            };
        }
        Ok(result)
    }
}

pub(crate) fn header(bytes: &[u8]) -> Result<(Cursor<'_>, usize, usize)> {
    let mut c = Cursor { bytes, pos: 0 };
    if c.take(4)? != b"GGUF" || c.u32()? != 3 {
        return Err(invalid("expected GGUF v3"));
    }
    let nt = c.count()?;
    let nk = c.count()?;
    Ok((c, nt, nk))
}

/// Validate the two lexical consumer layouts against the same checked
/// tensor directory used for the rest of the body.
pub(crate) fn ple_tensors(body: &[u8]) -> Result<([crate::weights::Tensor<'_>; 6], f32)> {
    let (mut c, _, metadata) = header(body)?;
    let (mut eps, mut kernel) = (None, None);
    for _ in 0..metadata {
        match (c.string()?, c.u32()?) {
            ("qwen4exp.attention.layer_norm_rms_epsilon", 6) if eps.is_none() => {
                eps = Some(f32::from_bits(c.u32()?))
            }
            ("qwen4exp.ple.conv_kernel", 4) if kernel.is_none() => kernel = Some(c.u32()?),
            (_, kind) => c.skip(kind)?,
        }
    }
    if kernel != Some(4) {
        return Err(invalid("unsupported PLE kernel"));
    }
    let eps = eps
        .filter(|e| e.is_finite() && *e > 0.0)
        .ok_or_else(|| invalid("invalid PLE epsilon"))?;
    let weights = crate::weights::Weights::open(body)?;
    let tensor = |name, shape: &[usize], kinds: &[u32]| {
        let t = weights.tensor(name)?;
        if t.dims() != shape || !kinds.contains(&t.bank().kind) {
            return Err(invalid("unexpected PLE tensor in directory"));
        }
        Ok(t)
    };
    Ok((
        [
            tensor("blk.1.ple_key.weight", &[2048, 8192], &[30, 8])?,
            tensor("blk.1.ple_value.weight", &[2048, 2048], &[30, 8])?,
            tensor("blk.1.ple_norm_key.weight", &[8192], &[0])?,
            tensor("blk.1.ple_norm_query.weight", &[8192], &[0])?,
            tensor("blk.1.ple_norm_conv.weight", &[8192], &[0])?,
            tensor("blk.1.ple_conv1d.weight", &[4, 8192], &[1, 30])?,
        ],
        eps,
    ))
}

/// The stock 16-head Qwen4 PLE hash is fully specified by the weight metadata.
pub fn qwen_hash(main: &[u8]) -> Result<HashSpec> {
    let (mut c, _, nk) = header(main)?;
    let (mut eos, mut vocab, mut multipliers, mut offsets, mut sizes) =
        (None, None, None, None, None);
    let (mut order, mut heads) = (None, None);
    for _ in 0..nk {
        let key = c.string()?;
        let ty = c.u32()?;
        match key {
            "qwen4exp.ple.eos_token_id" if ty == 4 => eos = Some(c.u32()?),
            "qwen4exp.ple.ngram_size" if ty == 4 => order = Some(c.u32()?),
            "qwen4exp.ple.heads_per_ngram" if ty == 4 => heads = Some(c.u32()?),
            "qwen4exp.ple.layer_multipliers" => multipliers = Some(c.numbers::<3>(ty)?),
            "qwen4exp.ple.head_offsets" => offsets = Some(c.numbers::<HEADS>(ty)?),
            "qwen4exp.ple.head_vocab_sizes" => sizes = Some(c.numbers::<HEADS>(ty)?),
            "tokenizer.ggml.tokens" if ty == 9 => {
                if c.u32()? != 8 {
                    return Err(invalid("invalid GGUF vocabulary"));
                }
                let n = c.count()?;
                vocab = Some(u32::try_from(n).map_err(|_| invalid("oversized vocabulary"))?);
                if eos.is_some()
                    && order.is_some()
                    && heads.is_some()
                    && multipliers.is_some()
                    && offsets.is_some()
                    && sizes.is_some()
                {
                    break;
                }
                c.skip_array(8, n)?;
            }
            _ => c.skip(ty)?,
        }
    }
    if order != Some(3) || heads != Some(8) {
        return Err(invalid("expected bigram/trigram with eight heads each"));
    }
    let missing = || invalid("incomplete PLE metadata");
    HashSpec::new(
        eos.ok_or_else(missing)?,
        vocab.ok_or_else(missing)?,
        multipliers.ok_or_else(missing)?,
        offsets.ok_or_else(missing)?,
        sizes.ok_or_else(missing)?,
    )
}

/// One contiguous Q8_0 or BF16 n-gram table. Both contain 128 values per row.
/// Keep the encoded bytes mapped and decode only the requested lexical rows.
pub fn qwen_rows(shard: &[u8]) -> Result<Table<'_>> {
    let (mut c, nt, nk) = header(shard)?;
    if nt != 1 {
        return Err(invalid("expected a single n-gram embedding tensor"));
    }
    let mut align = 32u32;
    for _ in 0..nk {
        let key = c.string()?;
        let ty = c.u32()?;
        if key == "general.alignment" && ty == 4 {
            align = c.u32()?;
        } else {
            c.skip(ty)?;
        }
    }
    if !align.is_power_of_two() {
        return Err(invalid("invalid tensor alignment"));
    }
    if c.string()? != "per_layer_token_embd.weight" || c.u32()? != 2 || c.u64()? != 128 {
        return Err(invalid("expected 128-element n-gram rows"));
    }
    let rows = c.count()?;
    let stride = match c.u32()? {
        8 => crate::ROW_BYTES,
        30 => 128 * 2,
        _ => return Err(invalid("expected Q8_0 or BF16 n-gram tensor")),
    };
    let at = c.count()?;
    let start = c
        .pos
        .checked_next_multiple_of(align as usize)
        .and_then(|x| x.checked_add(at))
        .ok_or_else(|| invalid("tensor offset overflow"))?;
    Table::new(shard, start, rows, stride)
}

/// Read a rank-two BF16 tensor without materializing the rest of a SafeTensors file.
pub fn bf16_rows<'a>(file: &'a [u8], name: &str) -> Result<Table<'a>> {
    let mut c = Cursor {
        bytes: file,
        pos: 0,
    };
    let n = c.count()?;
    let meta: serde_json::Value = serde_json::from_slice(c.take(n)?).map_err(Error::other)?;
    let tensor = &meta[name];
    let dims = tensor["shape"]
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| invalid("matrix shape"))?;
    let offsets = tensor["data_offsets"]
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| invalid("matrix offsets"))?;
    let nat = |v: &serde_json::Value| {
        v.as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| invalid("matrix size"))
    };
    let rows = nat(&dims[0])?;
    let size = nat(&dims[1])?
        .checked_mul(2)
        .ok_or_else(|| invalid("row size overflow"))?;
    let start = nat(&offsets[0])?;
    let end = nat(&offsets[1])?;
    if tensor["dtype"] != "BF16"
        || size == 0
        || end.checked_sub(start)
            != Some(
                rows.checked_mul(size)
                    .ok_or_else(|| invalid("matrix size overflow"))?,
            )
    {
        return Err(invalid("expected contiguous BF16 rows"));
    }
    Table::new(
        file,
        c.pos
            .checked_add(start)
            .ok_or_else(|| invalid("matrix offset overflow"))?,
        rows,
        size,
    )
}
