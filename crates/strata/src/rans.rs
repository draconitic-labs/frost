//! Static-model rANS entropy coder for many short streams sharing one model: 64-bit state,
//! 32-bit renormalisation, 12-bit probabilities, alphabets up to 128 symbols (after Giesen's
//! rans64). A stream's only fixed cost is its 8-byte final state, so a chunk can be cut into
//! independently decodable segments cheaply; `decode_many` interleaves four streams for
//! instruction-level parallelism. (A 32-bit state with 16-bit renormalisation halves the flush
//! but renormalises twice as often, on an unpredictable branch: 40% slower to decode here.)
//!
//! Model layout: [alphabet size - 1: u8][freq: u16 x alphabet]. Stream: little-endian u32 words.

pub const SCALE_BITS: u32 = 12;
pub const SCALE: u32 = 1 << SCALE_BITS;
const L: u64 = 1 << 31;
/// Normalise counts to frequencies summing to SCALE, every present symbol at least 1.
pub fn normalize(counts: &[u64]) -> Vec<u32> {
    let total: u64 = counts.iter().sum();
    let mut f = vec![0u32; counts.len()];
    if total == 0 {
        return f;
    }
    let mut sum = 0i64;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            f[i] = ((c as u128 * SCALE as u128 / total as u128) as u32).max(1);
            sum += f[i] as i64;
        }
    }
    // Fix the sum by adjusting symbols, largest first, keeping each >= 1.
    let mut diff = SCALE as i64 - sum;
    while diff != 0 {
        let mut order: Vec<usize> = (0..f.len()).filter(|&i| f[i] > 0).collect();
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]));
        let mut changed = false;
        for &i in &order {
            if diff > 0 {
                f[i] += 1;
                diff -= 1;
                changed = true;
            } else if diff < 0 && f[i] > 1 {
                f[i] -= 1;
                diff += 1;
                changed = true;
            }
            if diff == 0 {
                break;
            }
        }
        assert!(changed, "cannot normalise");
    }
    f
}

/// Symbol frequencies shared by several streams, with the decoding table.
pub struct Model {
    pub freq: Vec<u32>,
    start: Vec<u32>,
    /// slot -> freq (13 bits) | bias (12 bits) << 13 | symbol (7 bits) << 25
    tab: Box<[u32; SCALE as usize]>,
}

impl Model {
    pub fn from_counts(counts: &[u64]) -> Model {
        Model::from_freq(normalize(counts))
    }

    pub fn from_freq(freq: Vec<u32>) -> Model {
        assert!(!freq.is_empty() && freq.len() <= 128);
        let mut start = vec![0u32; freq.len()];
        let mut tab = Box::new([0u32; SCALE as usize]);
        let mut c = 0u32;
        for (s, &f) in freq.iter().enumerate() {
            start[s] = c;
            for k in 0..f {
                tab[(c + k) as usize] = f | (k << 13) | ((s as u32) << 25);
            }
            c += f;
        }
        Model { freq, start, tab }
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        out.push((self.freq.len() - 1) as u8);
        for &f in &self.freq {
            out.extend_from_slice(&(f as u16).to_le_bytes());
        }
    }

    /// Parse a model; returns it and the bytes it used.
    pub fn read(buf: &[u8]) -> (Model, usize) {
        let a = buf[0] as usize + 1;
        let freq = (0..a).map(|s| u16::from_le_bytes([buf[1 + 2 * s], buf[2 + 2 * s]]) as u32).collect();
        (Model::from_freq(freq), 1 + 2 * a)
    }

    /// Append one stream holding `syms` (each with a nonzero frequency).
    pub fn encode(&self, syms: &[u8], out: &mut Vec<u8>) {
        let mut units: Vec<u32> = Vec::with_capacity(syms.len() / 8 + 2);
        let mut x = L;
        for &s in syms.iter().rev() {
            let f = self.freq[s as usize] as u64;
            debug_assert!(f > 0);
            if x >= ((L >> SCALE_BITS) << 32) * f {
                units.push(x as u32);
                x >>= 32;
            }
            x = ((x / f) << SCALE_BITS) + (x % f) + self.start[s as usize] as u64;
        }
        // the decoder reads the final state high half first
        units.push(x as u32);
        units.push((x >> 32) as u32);
        out.reserve(units.len() * 4);
        for u in units.iter().rev() {
            out.extend_from_slice(&u.to_le_bytes());
        }
    }
}

#[inline(always)]
fn unit(buf: &[u8], pos: usize) -> u64 {
    match buf.get(pos..pos + 4) {
        Some(b) => u32::from_le_bytes(b.try_into().unwrap()) as u64,
        None => 0,
    }
}

#[inline(always)]
fn step(tab: &[u32; SCALE as usize], x: &mut u64, buf: &[u8], pos: &mut usize) -> usize {
    let e = tab[(*x & (SCALE as u64 - 1)) as usize];
    let mut y = (e & 0x1FFF) as u64 * (*x >> SCALE_BITS) + ((e >> 13) & 0xFFF) as u64;
    if y < L {
        y = (y << 32) | unit(buf, *pos);
        *pos += 4;
    }
    *x = y;
    (e >> 25) as usize
}

/// Decode several streams: each `(stream, out)` yields `out.len() / W` symbols, written as
/// `map[symbol]`. Streams are decoded four at a time, interleaved.
pub fn decode_many<const W: usize>(model: &Model, jobs: &mut [(&[u8], &mut [u8])], map: &[[u8; W]]) {
    let tab = &*model.tab;
    let one = |buf: &[u8], out: &mut [u8]| {
        let (mut x, mut p) = ((unit(buf, 0) << 32) | unit(buf, 4), 8);
        for o in out.chunks_exact_mut(W) {
            o.copy_from_slice(&map[step(tab, &mut x, buf, &mut p)]);
        }
    };
    for quad in jobs.chunks_mut(4) {
        let [a, b, c, d] = quad else {
            for (buf, out) in quad.iter_mut() {
                one(buf, out);
            }
            continue;
        };
        let n = [&a.1, &b.1, &c.1, &d.1].iter().map(|o| o.len() / W).min().unwrap();
        let (ba, bb, bc, bd) = (a.0, b.0, c.0, d.0);
        let init = |buf: &[u8]| (unit(buf, 0) << 32) | unit(buf, 4);
        let (mut xa, mut xb, mut xc, mut xd) = (init(ba), init(bb), init(bc), init(bd));
        let (mut pa, mut pb, mut pc, mut pd) = (8, 8, 8, 8);
        let quads = a.1[..n * W].chunks_exact_mut(W).zip(b.1[..n * W].chunks_exact_mut(W)).zip(c.1[..n * W].chunks_exact_mut(W).zip(d.1[..n * W].chunks_exact_mut(W)));
        for ((oa, ob), (oc, od)) in quads {
            oa.copy_from_slice(&map[step(tab, &mut xa, ba, &mut pa)]);
            ob.copy_from_slice(&map[step(tab, &mut xb, bb, &mut pb)]);
            oc.copy_from_slice(&map[step(tab, &mut xc, bc, &mut pc)]);
            od.copy_from_slice(&map[step(tab, &mut xd, bd, &mut pd)]);
        }
        for (buf, out, x, p) in [(ba, &mut a.1, &mut xa, &mut pa), (bb, &mut b.1, &mut xb, &mut pb), (bc, &mut c.1, &mut xc, &mut pc), (bd, &mut d.1, &mut xd, &mut pd)] {
            for o in out[n * W..].chunks_exact_mut(W) {
                o.copy_from_slice(&map[step(tab, x, buf, p)]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skewed(n: usize) -> Vec<u8> {
        let mut s = 99u64;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (s >> 33) as u32 % 1000;
                if r < 600 { 0 } else if r < 900 { 1 } else if r < 990 { 2 } else { 3 + (r % 20) as u8 }
            })
            .collect()
    }

    #[test]
    fn roundtrip_many_streams() {
        let syms = skewed(100_000);
        let mut counts = vec![0u64; 23];
        for &s in &syms {
            counts[s as usize] += 1;
        }
        let m = Model::from_counts(&counts);
        let mut hdr = Vec::new();
        m.write(&mut hdr);
        let (m, used) = Model::read(&hdr);
        assert_eq!(used, hdr.len());
        // streams of different lengths, decoded in groups of four with leftovers
        let lens = [0usize, 1, 2, 3, 17, 4000, 5, 99_000 - 4027 - 1, 1];
        let mut streams = Vec::new();
        let mut at = 0;
        for &n in &lens {
            let mut out = Vec::new();
            m.encode(&syms[at..at + n], &mut out);
            streams.push(out);
            at += n;
        }
        let map: Vec<[u8; 1]> = (0..=127u8).map(|v| [v]).collect();
        let mut got: Vec<Vec<u8>> = lens.iter().map(|&n| vec![0u8; n]).collect();
        let mut jobs: Vec<(&[u8], &mut [u8])> = streams.iter().map(|s| s.as_slice()).zip(got.iter_mut().map(|g| g.as_mut_slice())).collect();
        decode_many(&m, &mut jobs, &map);
        let mut at = 0;
        for (n, g) in lens.iter().zip(&got) {
            assert_eq!(g[..], syms[at..at + n], "stream of {n}");
            at += n;
        }
        let bits = streams.iter().map(|s| s.len()).sum::<usize>() * 8;
        let ent: f64 = counts.iter().filter(|&&c| c > 0).map(|&c| -(c as f64) * (c as f64 / 1e5).log2()).sum();
        assert!((bits as f64) < ent * 1.01 + 64.0 * lens.len() as f64, "{bits} bits vs entropy {ent:.0}");
    }

    #[test]
    fn single_symbol() {
        let m = Model::from_freq(vec![0, 0, 0, 0, 0, SCALE]);
        let mut out = Vec::new();
        m.encode(&[5u8; 1000], &mut out);
        assert_eq!(out.len(), 8);
        let mut got = vec![0u8; 1000];
        let map: Vec<[u8; 1]> = (0..6u8).map(|v| [v]).collect();
        decode_many(&m, &mut [(&out[..], &mut got[..])], &map);
        assert!(got.iter().all(|&s| s == 5));
    }
}
