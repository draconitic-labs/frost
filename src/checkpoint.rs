use crate::{
    decoder::{Decoder, History, LayerState, Rows, State},
    engine::{Request, Result},
    sampling::TopKPolicy,
};
use sha2::{Digest, Sha256};

pub(crate) const PAGED: &[u8; 8] = b"DRREQ002";
pub(crate) const HEADER: usize = 72;

pub fn encode(r: &Request, payload: &[u8]) -> Vec<u8> {
    let mut out = header(r, b"DRREQ001", payload.len() + 32);
    out.extend_from_slice(payload);
    let sum = Sha256::digest(&out);
    out.extend_from_slice(&sum);
    out
}

pub(crate) fn header(r: &Request, magic: &[u8; 8], extra: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER + 4 * r.tokens.len() + extra);
    out.extend_from_slice(magic);
    out.extend_from_slice(&r.key);
    out.extend_from_slice(&(r.tokens.len() as u64).to_le_bytes());
    out.extend_from_slice(&(r.policy.k() as u32).to_le_bytes());
    out.extend_from_slice(&r.policy.temperature().to_le_bytes());
    out.extend_from_slice(&r.policy.seed().to_le_bytes());
    out.extend_from_slice(&r.pending.unwrap_or(u32::MAX).to_le_bytes());
    for id in &r.tokens {
        out.extend_from_slice(&id.to_le_bytes())
    }
    out
}
type Restored<'a> = (Vec<u32>, TopKPolicy, Option<u32>, &'a [u8]);
/// Inspect the fixed header before allocating the declared history or reading
/// a large restore image. This grants no trust until decode checks the digest.
pub fn extent(bytes: &[u8], key: [u8; 32], context: usize) -> Result<usize> {
    if bytes.len() < 48
        || (&bytes[..8] != b"DRREQ001" && &bytes[..8] != PAGED)
        || bytes[8..40] != key
    {
        return Err("wrong checkpoint version or weight identity".into());
    }
    let count = usize::try_from(u64::from_le_bytes(bytes[40..48].try_into()?))?;
    if count == 0 || count > context {
        return Err("invalid checkpoint context extent".into());
    }
    Ok(count)
}

pub fn decode(bytes: &[u8], key: [u8; 32], vocab: usize, context: usize) -> Result<Restored<'_>> {
    let count = extent(bytes, key, context)?;
    if bytes.len() < HEADER + 32 || &bytes[..8] != b"DRREQ001" {
        return Err("truncated request checkpoint".into());
    }
    let (data, sum) = bytes.split_at(bytes.len() - 32);
    if &Sha256::digest(data)[..] != sum {
        return Err("checkpoint checksum mismatch".into());
    }
    decode_header(data, count, vocab)
}

pub(crate) fn decode_header(data: &[u8], count: usize, vocab: usize) -> Result<Restored<'_>> {
    let k = u32::from_le_bytes(data[48..52].try_into()?) as usize;
    let policy = TopKPolicy::new(
        k,
        f64::from_le_bytes(data[52..60].try_into()?),
        u64::from_le_bytes(data[60..68].try_into()?),
    )?;
    policy.count(vocab)?;
    let next = u32::from_le_bytes(data[68..72].try_into()?);
    let (prefix, body) = data[72..]
        .split_at_checked(count.checked_mul(4).ok_or("prefix too long")?)
        .ok_or("truncated token history")?;
    let tokens: Vec<_> = prefix
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| u32::from_le_bytes(*p))
        .collect();
    if tokens.is_empty()
        || tokens.iter().any(|&t| t as usize >= vocab)
        || (next != u32::MAX && next as usize >= vocab)
    {
        return Err("invalid checkpoint token".into());
    }
    Ok((tokens, policy, (next != u32::MAX).then_some(next), body))
}
pub fn dense_bytes(s: &State) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for x in &s.hidden {
        out.extend_from_slice(&x.to_le_bytes());
    }
    let past = match &s.past {
        History::Cuda(stages) => {
            for stage in stages {
                stage.write(s.len, &mut out)?;
            }
            return Ok(out);
        }
        History::Host(past) => past,
    };
    for rows in past.iter().flat_map(|l| [&l.keys, &l.values]) {
        match rows {
            Rows::Source(v) => {
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Rows::Packed(pages) => {
                for page in pages {
                    for x in page.iter() {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(out)
}
pub(crate) fn finite_fp32(bytes: &[u8]) -> bool {
    let (words, tail) = bytes.as_chunks::<4>();
    tail.is_empty() && words.iter().all(|&b| f32::from_le_bytes(b).is_finite())
}

pub(crate) fn check_dense_kv(bytes: &[u8], packed: bool) -> std::io::Result<()> {
    let valid = if packed {
        let (words, tail) = bytes.as_chunks::<2>();
        tail.is_empty()
            && words
                .iter()
                .all(|&b| half::bf16::from_le_bytes(b).is_finite())
    } else {
        finite_fp32(bytes)
    };
    if !valid {
        return Err(crate::invalid("nonfinite dense checkpoint KV"));
    }
    Ok(())
}

pub fn dense_state(model: &Decoder<'_>, len: usize, bytes: &[u8]) -> Result<State> {
    let cfg = &model.cfg;
    let packed = model.uses_bf16_kv();
    let n = (0..cfg.num_hidden_layers)
        .try_fold(0usize, |n, i| {
            let (k, v) = cfg.state_widths(i, len);
            n.checked_add(k)?.checked_add(v)
        })
        .and_then(|n| n.checked_mul(if packed { 2 } else { 4 }))
        .and_then(|n| n.checked_add(4 * cfg.hidden_size));
    if len == 0 || len > cfg.max_position_embeddings || n != Some(bytes.len()) {
        return Err("invalid dense request extent".into());
    }
    let (head, tail) = bytes.split_at(4 * cfg.hidden_size);
    let fp32 = |b: &[u8]| {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect::<Vec<_>>()
    };
    if !finite_fp32(head) {
        return Err("nonfinite terminal hidden row".into());
    }
    check_dense_kv(tail, packed)?;
    let hidden = fp32(head);
    if !model.stages.is_empty() {
        let mut source = tail;
        let pages = model
            .stages
            .iter()
            .map(|stage| stage.restore(len, &mut source))
            .collect::<std::io::Result<_>>()?;
        if !source.is_empty() {
            return Err("trailing CUDA state".into());
        }
        return Ok(State {
            len,
            hidden,
            past: History::Cuda(pages),
        });
    }
    let mut remaining = tail;
    let mut read = |size: usize| {
        let (b, rest) = remaining.split_at(size * if packed { 2 } else { 4 });
        remaining = rest;
        if !packed {
            return Rows::Source(fp32(b));
        }
        Rows::Packed(
            b.chunks(32 * cfg.kv_width())
                .map(|page| {
                    std::sync::Arc::new(
                        page.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|x| half::bf16::from_le_bytes(*x))
                            .collect(),
                    )
                })
                .collect(),
        )
    };
    let past = (0..cfg.num_hidden_layers)
        .map(|i| {
            let (k, v) = cfg.state_widths(i, len);
            LayerState {
                keys: read(k),
                values: read(v),
            }
        })
        .collect();
    Ok(State {
        len,
        hidden,
        past: History::Host(past),
    })
}
