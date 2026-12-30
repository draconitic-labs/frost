//! Embedded block bit-plane (EBP) codec for IEEE-style floats (BF16, F16, F32).
//!
//! Within a block of `block` values, let E be the largest exponent field. Value i "becomes
//! significant" at plane d_i = E - e_i: its leading one has weight 2^(E - d_i). Each later plane
//! carries one more of its mantissa bits. Reading planes 0..=b gives every value to within
//! 2^(E-b), a uniform dead-zone quantiser whose step is fixed relative to the block maximum. The
//! planes are grouped into layers and a reader decodes a prefix of layers. The final layer completes
//! every value exactly, including zeros, subnormals and values more than `dmax` planes below their
//! block maximum ("exceptions"). Blocks holding Inf or NaN are stored verbatim in layer 0.
//!
//! Physical coding (measured on real checkpoints to cost < 0.01 bit/value over the entropy of d):
//! * one symbol per value in layer 0: d for d < 3, "3 or more", or "exception", rANS-coded in
//!   pairs (25-letter alphabet), so each decoder step yields two values;
//! * every later significance decision, every refinement bit and every sign is a raw bit. Values
//!   are processed in groups of 64; for each plane the bits of the group's active values (not yet
//!   significant, or refining) are packed together, followed by the signs of values that became
//!   significant at that plane. A decoder deposits them with PDEP, so decoding is mostly mask
//!   arithmetic, not per-value branching.
//!
//! A chunk is cut into segments of `Plan::seg` values that decode independently (one GPU thread
//! each): every segment has its own rANS stream (sharing the chunk's model) and a recorded start
//! in every layer's bit stream.
//!
//! Layer payload of a chunk: layer 0 = [block maxima][verbatim-block bitmap][verbatim values]
//! [u32 R][R bytes: rANS model, table of segment stream lengths, segment streams][bit table]
//! [bit stream]; other layers = [bit table][bit stream]. A bit table holds the segments' bit
//! lengths in that layer (see `put_table`; empty for one segment). Bit streams are segment- then
//! group-major: for each group, the planes of that layer in order.

use crate::bits::{BitReader, BitWriter};
use crate::num::DType;
use crate::rans;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatFmt {
    pub width: u32,
    pub mbits: u32,
    pub ebits: u32,
}

impl FloatFmt {
    pub fn of(dt: DType) -> Option<FloatFmt> {
        match dt {
            DType::BF16 => Some(FloatFmt { width: 16, mbits: 7, ebits: 8 }),
            DType::F16 => Some(FloatFmt { width: 16, mbits: 10, ebits: 5 }),
            DType::F32 => Some(FloatFmt { width: 32, mbits: 23, ebits: 8 }),
            _ => None,
        }
    }
    #[inline]
    fn emask(&self) -> u32 {
        (1 << self.ebits) - 1
    }
    #[inline]
    fn mmask(&self) -> u32 {
        (1 << self.mbits) - 1
    }
    #[inline]
    pub fn to_f64(&self, w: u32) -> f64 {
        match (self.width, self.mbits) {
            (16, 7) => f32::from_bits(w << 16) as f64,
            (16, 10) => crate::num::f16_to_f32(w as u16) as f64,
            _ => f32::from_bits(w) as f64,
        }
    }
}

/// Planes whose significance is entropy-coded in layer 0.
pub const SIG0: u32 = 3;
const SYM_DEEP: u8 = SIG0 as u8; // d >= SIG0
const SYM_EXC: u8 = SIG0 as u8 + 1;
const NSYM: u8 = SYM_EXC + 1;
const GROUP: usize = 64;

/// How planes are grouped into layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub block: usize,
    pub chunk: usize,
    /// Values per segment: the unit that decodes independently of the rest of its chunk (own
    /// rANS stream, recorded bit offset in every layer). A multiple of block dividing chunk.
    pub seg: usize,
    /// Last plane (inclusive) of each layer except the final, completing one. Non-decreasing (a
    /// repeated bound leaves that layer empty); the first is at least SIG0 - 1.
    pub bounds: Vec<u32>,
    /// Deepest plane at which a value may become significant; smaller values are exceptions.
    pub dmax: u32,
}

impl Plan {
    pub fn default_for(fmt: FloatFmt) -> Plan {
        let (bounds, dmax) = match fmt.mbits {
            7 => (vec![2, 3, 4, 5, 6, 7, 9], 30),
            10 => (vec![2, 3, 4, 5, 6, 7, 9, 12], 30),
            _ => (vec![2, 3, 4, 5, 6, 7, 9, 12, 16, 22], 36),
        };
        Plan { block: 256, chunk: 1 << 16, seg: 2048, bounds, dmax }
    }

    pub fn layers(&self) -> usize {
        self.bounds.len() + 1
    }

    /// Last plane of layer l (u32::MAX for the final layer).
    pub fn last_plane(&self, l: usize) -> u32 {
        if l < self.bounds.len() {
            self.bounds[l]
        } else {
            u32::MAX
        }
    }

    pub fn validate(&self, fmt: FloatFmt) -> Result<(), String> {
        if self.block == 0 || self.block % GROUP != 0 || self.chunk % self.block != 0 {
            return Err("block must be a multiple of 64 and chunk a multiple of block".into());
        }
        if self.block > 1 << 16 {
            return Err("block too large".into());
        }
        if self.seg == 0 || self.seg % self.block != 0 || self.chunk % self.seg != 0 {
            return Err("segment must be a multiple of block and divide chunk".into());
        }
        if self.bounds.windows(2).any(|w| w[0] > w[1]) {
            return Err("layer bounds must not decrease".into());
        }
        if self.bounds.first().map_or(false, |&b| b < SIG0 - 1) {
            return Err(format!("first layer must include planes 0..{}", SIG0 - 1));
        }
        if self.bounds.last().map_or(false, |&b| b >= self.dmax + fmt.mbits) {
            return Err("last bound must be below dmax + mantissa bits".into());
        }
        if self.dmax + fmt.mbits > 63 || self.dmax < SIG0 {
            return Err("dmax + mantissa bits must be at most 63".into());
        }
        Ok(())
    }

    fn layer_map(&self) -> [u8; 64] {
        let mut m = [0u8; 64];
        for p in 0..64u32 {
            m[p as usize] = self.bounds.iter().position(|&b| p <= b).unwrap_or(self.bounds.len()) as u8;
        }
        m
    }
}

/// A table of per-segment lengths: nothing for a single segment, otherwise a bit width byte and
/// the lengths packed LSB-first at that width.
fn put_table(out: &mut Vec<u8>, lens: &[u32]) {
    if lens.len() < 2 {
        return;
    }
    let w = 32 - lens.iter().max().unwrap().leading_zeros();
    out.push(w as u8);
    let mut bw = BitWriter::new();
    for &x in lens {
        bw.put(x as u64, w);
    }
    out.extend_from_slice(&bw.finish());
}

/// Bytes taken by a table of `nseg` lengths at the start of `buf`.
pub fn table_len(buf: &[u8], nseg: usize) -> usize {
    if nseg < 2 { 0 } else { 1 + (nseg * buf[0] as usize).div_ceil(8) }
}

/// Read a table of `nseg` lengths (`total` when there is a single segment).
pub fn read_table(buf: &[u8], nseg: usize, total: usize) -> Vec<u32> {
    if nseg < 2 {
        return vec![total as u32];
    }
    let w = buf[0] as u32;
    let mut r = BitReader::new(&buf[1..]);
    (0..nseg).map(|_| r.get(w) as u32).collect()
}

#[inline]
fn pdep(v: u64, mask: u64) -> u64 {
    #[cfg(target_feature = "bmi2")]
    unsafe {
        std::arch::x86_64::_pdep_u64(v, mask)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let (mut r, mut m, mut b) = (0u64, mask, 1u64);
        while m != 0 {
            let low = m & m.wrapping_neg();
            if v & b != 0 {
                r |= low;
            }
            m ^= low;
            b <<= 1;
        }
        r
    }
}

#[inline]
fn pext(v: u64, mask: u64) -> u64 {
    #[cfg(target_feature = "bmi2")]
    unsafe {
        std::arch::x86_64::_pext_u64(v, mask)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let (mut r, mut m, mut b) = (0u64, mask, 1u64);
        while m != 0 {
            let low = m & m.wrapping_neg();
            if v & low != 0 {
                r |= b;
            }
            m ^= low;
            b <<= 1;
        }
        r
    }
}

#[inline]
fn put64(bw: &mut BitWriter, v: u64, k: u32) {
    if k > 32 {
        bw.put(v & 0xFFFF_FFFF, 32);
        bw.put(v >> 32, k - 32);
    } else if k > 0 {
        bw.put(v, k);
    }
}

/// Transpose a 64x64 bit matrix in place: afterwards bit j of a[i] is the old bit i of a[j].
pub fn transpose64(a: &mut [u64; 64]) {
    let mut j = 32;
    let mut m: u64 = 0x0000_0000_FFFF_FFFF;
    while j != 0 {
        let mut k = 0;
        while k < 64 {
            let t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

struct Classified {
    emax: Vec<u8>,
    raw_block: Vec<bool>,
    d: Vec<u8>, // plane of the leading one, or EXC / RAW
}

const EXC: u8 = 0xFE;
const RAW: u8 = 0xFD;

fn classify(fmt: FloatFmt, plan: &Plan, words: &[u32]) -> Classified {
    let (mb, emask) = (fmt.mbits, fmt.emask());
    let nblocks = words.len().div_ceil(plan.block);
    let mut emax = vec![0u8; nblocks];
    let mut raw_block = vec![false; nblocks];
    let mut d = vec![0u8; words.len()];
    for (bi, blk) in words.chunks(plan.block).enumerate() {
        let mut mx = 0u32;
        let mut raw = false;
        for &w in blk {
            let e = (w >> mb) & emask;
            raw |= e == emask;
            mx = mx.max(e);
        }
        raw_block[bi] = raw;
        emax[bi] = if raw { 0 } else { mx as u8 };
        let base = bi * plan.block;
        for (k, &w) in blk.iter().enumerate() {
            let e = (w >> mb) & emask;
            d[base + k] = if raw {
                RAW
            } else if e == 0 || mx - e > plan.dmax {
                EXC
            } else {
                (mx - e) as u8
            };
        }
    }
    Classified { emax, raw_block, d }
}

/// Encode one chunk of words (low `width` bits used). Returns one payload per layer, and the
/// squared reconstruction error after each layer prefix.
pub fn encode_chunk(fmt: FloatFmt, plan: &Plan, words: &[u32]) -> (Vec<Vec<u8>>, Vec<f64>) {
    let n = words.len();
    let mb = fmt.mbits;
    let c = classify(fmt, plan, words);
    let nblocks = c.emax.len();
    let nl = plan.layers();
    let lmap = plan.layer_map();

    // Layer 0 header.
    let mut hdr = Vec::with_capacity(nblocks + nblocks / 8 + 8);
    hdr.extend_from_slice(&c.emax);
    let mut bm = vec![0u8; nblocks.div_ceil(8)];
    for (bi, &r) in c.raw_block.iter().enumerate() {
        if r {
            bm[bi / 8] |= 1 << (bi % 8);
        }
    }
    hdr.extend_from_slice(&bm);
    let wb = (fmt.width / 8) as usize;
    for (bi, blk) in words.chunks(plan.block).enumerate() {
        if c.raw_block[bi] {
            for &w in blk {
                hdr.extend_from_slice(&w.to_le_bytes()[..wb]);
            }
        }
    }
    // Layer 0 symbols, per segment.
    let nseg = n.div_ceil(plan.seg);
    let mut seg_syms: Vec<Vec<u8>> = vec![Vec::new(); nseg];
    for (i, &d) in c.d.iter().enumerate() {
        if d != RAW {
            seg_syms[i / plan.seg].push(if d == EXC { SYM_EXC } else { d.min(SYM_DEEP) });
        }
    }

    let mut bw: Vec<BitWriter> = (0..nl).map(|_| BitWriter::new()).collect();
    // seg_bits[l][s]: bits of segment s in layer l
    let mut seg_bits: Vec<Vec<u32>> = vec![Vec::with_capacity(nseg); nl];
    let mut seg_start = vec![0usize; nl];
    let sign_shift = fmt.width - 1;
    for g0 in (0..n).step_by(GROUP) {
        if g0 > 0 && g0 % plan.seg == 0 {
            for l in 0..nl {
                seg_bits[l].push((bw[l].bit_len() - seg_start[l]) as u32);
                seg_start[l] = bw[l].bit_len();
            }
        }
        if c.raw_block[g0 / plan.block] {
            continue;
        }
        let g1 = (g0 + GROUP).min(n);
        let gd = &c.d[g0..g1];
        let gw = &words[g0..g1];
        let mut ns_by = [0u64; 64]; // values whose leading one is at plane p
        let mut exc = 0u64;
        let mut sign = 0u64;
        for (i, (&d, &w)) in gd.iter().zip(gw).enumerate() {
            if d == EXC {
                exc |= 1 << i;
            } else {
                ns_by[d as usize] |= 1 << i;
            }
            sign |= (((w >> sign_shift) & 1) as u64) << i;
        }
        // mantissa bit planes: mbit[p] has bit i set if value i's bit at plane p is 1
        let mut planes = [0u64; 64];
        for (i, (&d, &w)) in gd.iter().zip(gw).enumerate() {
            if d == EXC {
                continue;
            }
            let m = w & fmt.mmask();
            for j in 1..=mb {
                if (m >> (mb - j)) & 1 == 1 {
                    planes[d as usize + j as usize] |= 1 << i;
                }
            }
        }
        let mut notsig: u64 = (0..SIG0 as usize).fold(!0u64 >> (64 - gd.len()), |acc, p| acc & !ns_by[p]) & !exc;
        let mut ref_m = 0u64;
        // values whose significance at a plane < SIG0 (known from the symbol) is still ahead
        let mut early: u64 = ns_by[..SIG0 as usize].iter().fold(0, |a, &m| a | m);
        let mut p = 0u32;
        loop {
            if p > 0 {
                ref_m |= ns_by[p as usize - 1];
                if p > mb {
                    ref_m &= !ns_by[(p - 1 - mb) as usize];
                }
            }
            if notsig == 0 && ref_m == 0 && early == 0 {
                break;
            }
            if p < SIG0 {
                early &= !ns_by[p as usize];
            }
            let w = &mut bw[lmap[p as usize] as usize];
            let ns;
            if p < SIG0 {
                put64(w, pext(planes[p as usize], ref_m), ref_m.count_ones());
                ns = ns_by[p as usize];
            } else {
                let active = notsig | ref_m;
                let bits = (ns_by[p as usize] & notsig) | (planes[p as usize] & ref_m);
                put64(w, pext(bits, active), active.count_ones());
                ns = ns_by[p as usize] & notsig;
                notsig &= !ns;
            }
            put64(w, pext(sign, ns), ns.count_ones());
            p += 1;
        }
        // Exceptions, exactly, in the final layer.
        let w = &mut bw[nl - 1];
        let mut x = exc;
        while x != 0 {
            let i = x.trailing_zeros() as usize;
            x &= x - 1;
            let v = gw[i];
            if v & !(1 << sign_shift) == 0 {
                w.put(1, 1);
                w.put((v >> sign_shift) as u64 & 1, 1);
            } else {
                w.put(0, 1);
                w.put(v as u64, fmt.width);
            }
        }
    }

    for l in 0..nl {
        seg_bits[l].push((bw[l].bit_len() - seg_start[l]) as u32);
    }
    let mut out = Vec::with_capacity(nl);
    for (l, w) in bw.into_iter().enumerate() {
        let mut payload = Vec::new();
        if l == 0 {
            payload = std::mem::take(&mut hdr);
            // [model][table of stream bytes][one stream per segment], two symbols per rANS step
            // (halves the decoder's serial work); a segment's odd last symbol is paired with 0
            let pairs: Vec<Vec<u8>> = seg_syms.iter().map(|ss| ss.chunks(2).map(|c| c[0] * NSYM + c.get(1).copied().unwrap_or(0)).collect()).collect();
            let mut rs = Vec::new();
            if pairs.iter().any(|p| !p.is_empty()) {
                let mut counts = vec![0u64; (NSYM * NSYM) as usize];
                for &p in pairs.iter().flatten() {
                    counts[p as usize] += 1;
                }
                let model = rans::Model::from_counts(&counts);
                model.write(&mut rs);
                let streams: Vec<Vec<u8>> = pairs
                    .iter()
                    .map(|p| {
                        let mut st = Vec::new();
                        model.encode(p, &mut st);
                        st
                    })
                    .collect();
                put_table(&mut rs, &streams.iter().map(|st| st.len() as u32).collect::<Vec<_>>());
                for st in streams {
                    rs.extend_from_slice(&st);
                }
            }
            payload.extend_from_slice(&(rs.len() as u32).to_le_bytes());
            payload.extend_from_slice(&rs);
        }
        put_table(&mut payload, &seg_bits[l]);
        payload.extend_from_slice(&w.finish());
        out.push(payload);
    }

    // Squared error after each prefix (exact arithmetic on the reconstruction rule).
    let mut sq_err = vec![0f64; nl];
    for i in 0..n {
        let d = c.d[i];
        if d == RAW {
            continue;
        }
        let v = fmt.to_f64(words[i]);
        if !v.is_finite() {
            continue;
        }
        for l in 0..nl - 1 {
            let b = plan.bounds[l];
            let r = if d == EXC || d as u32 > b { 0.0 } else { fmt.to_f64(recon(fmt, words[i], d as u32, b)) };
            sq_err[l] += (v - r) * (v - r);
        }
    }
    (out, sq_err)
}

/// Reconstruction of a significant value whose planes up to `b` are known.
#[inline]
fn recon(fmt: FloatFmt, w: u32, d: u32, b: u32) -> u32 {
    let mb = fmt.mbits;
    let known = (b - d).min(mb);
    let keep = !((1u32 << (mb - known)) - 1);
    let mut r = w & (keep | !fmt.mmask());
    if known < mb {
        r |= 1 << (mb - known - 1);
    }
    r
}

/// Masks of the positions of each layer-0 symbol in a group of up to 64 values.
#[inline]
fn symbol_masks(syms: &[u8]) -> [u64; 5] {
    let mut m = [0u64; 5];
    #[cfg(target_feature = "avx2")]
    if syms.len() == 64 {
        use std::arch::x86_64::*;
        unsafe {
            let lo = _mm256_loadu_si256(syms.as_ptr() as *const __m256i);
            let hi = _mm256_loadu_si256(syms.as_ptr().add(32) as *const __m256i);
            for (s, mk) in m.iter_mut().enumerate() {
                let v = _mm256_set1_epi8(s as i8);
                let a = _mm256_movemask_epi8(_mm256_cmpeq_epi8(lo, v)) as u32 as u64;
                let b = _mm256_movemask_epi8(_mm256_cmpeq_epi8(hi, v)) as u32 as u64;
                *mk = a | (b << 32);
            }
        }
        return m;
    }
    for (i, &s) in syms.iter().enumerate() {
        m[s as usize] |= 1 << i;
    }
    m
}

/// Decode a prefix of `layers.len()` layers of one chunk of `n` values into `out` (words).
pub fn decode_chunk(fmt: FloatFmt, plan: &Plan, layers: &[&[u8]], n: usize, out: &mut [u32]) {
    let wb = (fmt.width / 8) as usize;
    let mut bytes = vec![0u8; n * wb];
    decode_chunk_bytes(fmt, plan, layers, n, &mut bytes);
    for (o, c) in out.iter_mut().zip(bytes.chunks_exact(wb)) {
        let mut b4 = [0u8; 4];
        b4[..wb].copy_from_slice(c);
        *o = u32::from_le_bytes(b4);
    }
}

#[inline]
fn put_word(out: &mut [u8], wb: usize, i: usize, w: u32) {
    if wb == 2 {
        out[2 * i..2 * i + 2].copy_from_slice(&(w as u16).to_le_bytes());
    } else {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// Fast reconstruction of a group whose planes all lie in 0..=30: `rows[63 - p]` holds plane p.
/// Writes `gn` (= 64) little-endian words of width `wb` to `out`. Returns false if not applicable.
#[inline]
fn recon_fast(fmt: FloatFmt, rows: &[u64; 64], p_top: u32, sign: u64, e_blk: u32, gn: usize, out: &mut [u8]) -> bool {
    #[cfg(target_feature = "avx2")]
    {
        use std::arch::x86_64::*;
        let wb = (fmt.width / 8) as usize;
        if p_top > 30 || gn != GROUP || wb != 2 {
            return false;
        }
        // cols[c][j] = byte c of plane 31 - j, so movemask bit j = plane 31 - j
        let mut cols = [[0u8; 32]; 8];
        let lo = 31 - p_top as usize;
        for j in lo..32 {
            let b = rows[32 + j].to_le_bytes();
            for c in 0..8 {
                cols[c][j] = b[c];
            }
        }
        let mb = fmt.mbits as i32;
        unsafe {
            let lanebits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let vsign = _mm256_set1_epi32(1 << (fmt.width - 1));
            let ve = _mm256_set1_epi32(e_blk as i32);
            let v157 = _mm256_set1_epi32(157);
            let one = _mm256_set1_epi32(1);
            let vsr = _mm256_set1_epi32(32 - mb);
            let zero = _mm256_setzero_si256();
            for c in 0..8 {
                let mut v = _mm256_loadu_si256(cols[c].as_ptr() as *const __m256i);
                let mut w8 = [0u32; 8];
                for b in (0..8).rev() {
                    w8[b] = _mm256_movemask_epi8(v) as u32;
                    v = _mm256_add_epi8(v, v);
                }
                // word bit 31 - p = plane p; leading one at plane d: floor(log2(x >> 1)) = 30 - d
                let x = _mm256_loadu_si256(w8.as_ptr() as *const __m256i);
                let f = _mm256_cvtepi32_ps(_mm256_srli_epi32(x, 1));
                let e = _mm256_srli_epi32(_mm256_castps_si256(f), 23);
                let d = _mm256_sub_epi32(v157, e);
                let m = _mm256_srlv_epi32(_mm256_sllv_epi32(x, _mm256_add_epi32(d, one)), vsr);
                let ex = _mm256_sllv_epi32(_mm256_sub_epi32(ve, d), _mm256_set1_epi32(mb));
                let sb = _mm256_set1_epi32(((sign >> (8 * c)) & 0xFF) as i32);
                let sl = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(sb, lanebits), lanebits), vsign);
                let w = _mm256_or_si256(_mm256_or_si256(sl, ex), m);
                let w = _mm256_andnot_si256(_mm256_cmpeq_epi32(x, zero), w);
                let packed = _mm_packus_epi32(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
                _mm_storeu_si128(out.as_mut_ptr().add(16 * c) as *mut __m128i, packed);
            }
        }
        true
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        let _ = (fmt, rows, p_top, sign, e_blk, gn, out);
        false
    }
}

/// Decode a prefix of `layers.len()` layers of one chunk of `n` values into `out`, as
/// little-endian words of the format's width.
pub fn decode_chunk_bytes(fmt: FloatFmt, plan: &Plan, layers: &[&[u8]], n: usize, out: &mut [u8]) {
    let k = layers.len();
    assert!(k >= 1 && k <= plan.layers());
    let nl = plan.layers();
    let full = k == nl;
    let mb = fmt.mbits;
    let sign_shift = fmt.width - 1;
    let wb = (fmt.width / 8) as usize;
    assert!(out.len() >= n * wb);
    let nblocks = n.div_ceil(plan.block);
    let l0 = layers[0];
    let emax = &l0[..nblocks];
    let bm = &l0[nblocks..nblocks + nblocks.div_ceil(8)];
    let mut p0 = nblocks + nblocks.div_ceil(8);
    let is_raw = |bi: usize| bm[bi / 8] >> (bi % 8) & 1 == 1;
    let mut nraw = 0usize;
    for bi in 0..nblocks {
        if is_raw(bi) {
            let lo = bi * plan.block;
            let hi = (lo + plan.block).min(n);
            out[lo * wb..hi * wb].copy_from_slice(&l0[p0..p0 + (hi - lo) * wb]);
            p0 += (hi - lo) * wb;
            nraw += hi - lo;
        }
    }
    let rl = u32::from_le_bytes(l0[p0..p0 + 4].try_into().unwrap()) as usize;
    let nseg = n.div_ceil(plan.seg);
    let mut syms = vec![0u8; (n - nraw).div_ceil(2) * 2];
    if rl > 0 {
        let rs = &l0[p0 + 4..p0 + 4 + rl];
        let (model, ml) = rans::Model::read(rs);
        let tl = table_len(&rs[ml..], nseg);
        let lens = read_table(&rs[ml..], nseg, rl - ml);
        // segment s's symbols land after those of earlier segments (even counts except the last)
        let mut jobs: Vec<(&[u8], &mut [u8])> = Vec::with_capacity(nseg);
        let mut rest = &mut syms[..];
        let mut sp = ml + tl;
        for (s, &len) in lens.iter().enumerate() {
            let (lo, hi) = (s * plan.seg, ((s + 1) * plan.seg).min(n));
            let cnt: usize = (lo..hi).step_by(plan.block).filter(|&b| !is_raw(b / plan.block)).map(|b| (b + plan.block).min(hi) - b).sum();
            let (mine, tail) = std::mem::take(&mut rest).split_at_mut(cnt.div_ceil(2) * 2);
            rest = tail;
            jobs.push((&rs[sp..sp + len as usize], mine));
            sp += len as usize;
        }
        let map: Vec<[u8; 2]> = (0..NSYM * NSYM).map(|p| [p / NSYM, p % NSYM]).collect();
        rans::decode_many(&model, &mut jobs, &map);
    }
    let mut readers: Vec<BitReader> = layers
        .iter()
        .enumerate()
        .map(|(l, lay)| {
            let bits = if l == 0 { &lay[p0 + 4 + rl..] } else { lay };
            BitReader::new(&bits[table_len(bits, nseg)..])
        })
        .collect();
    let last_plane: Vec<u32> = (0..k).map(|l| plan.last_plane(l).min(63)).collect();

    let mut si = 0usize;
    for g0 in (0..n).step_by(GROUP) {
        let bi = g0 / plan.block;
        if is_raw(bi) {
            continue;
        }
        let g1 = (g0 + GROUP).min(n);
        let gn = g1 - g0;
        let sm = symbol_masks(&syms[si..si + gn]);
        si += gn;
        let exc = sm[SYM_EXC as usize];
        // ns_by[p]: values whose leading one is at plane p (known so far)
        let mut ns_by = [0u64; 64];
        ns_by[..SIG0 as usize].copy_from_slice(&sm[..SIG0 as usize]);
        let mut notsig = sm[SYM_DEEP as usize];
        let mut early = sm[0] | sm[1] | sm[2];
        let mut ref_m = 0u64;
        let mut sign = 0u64;
        // rows[63 - p] = values with a one at plane p
        let mut rows = [0u64; 64];
        let mut p = 0u32;
        let mut fin = false;
        for l in 0..k {
            let mut r = readers[l];
            while p <= last_plane[l] {
                if p > 0 {
                    ref_m |= ns_by[p as usize - 1];
                    if p > mb {
                        ref_m &= !ns_by[(p - 1 - mb) as usize];
                    }
                }
                if notsig == 0 && ref_m == 0 && early == 0 {
                    fin = true;
                    break;
                }
                let (ns, bits);
                if p < SIG0 {
                    ns = ns_by[p as usize];
                    early &= !ns;
                    bits = ns | pdep(r.get64(ref_m.count_ones()), ref_m);
                } else {
                    let active = notsig | ref_m;
                    bits = pdep(r.get64(active.count_ones()), active);
                    ns = bits & notsig;
                    notsig &= !ns;
                    ns_by[p as usize] = ns;
                }
                sign |= pdep(r.get64(ns.count_ones()), ns);
                rows[63 - p as usize] = bits;
                p += 1;
            }
            readers[l] = r;
            if fin {
                break;
            }
        }
        let p_top = if !fin && !full {
            // midpoint reconstruction: a one at the first unread plane of every unfinished value
            ref_m |= ns_by[p as usize - 1];
            if p > mb {
                ref_m &= !ns_by[(p - 1 - mb) as usize];
            }
            rows[63 - p as usize] = ref_m;
            p
        } else {
            p.saturating_sub(1)
        };
        let e_blk = emax[bi] as u32;
        let o = &mut out[g0 * wb..g1 * wb];
        if !recon_fast(fmt, &rows, p_top, sign, e_blk, gn, o) {
            transpose64(&mut rows);
            for i in 0..gn {
                let a = rows[i];
                let d = a.leading_zeros();
                let m = ((a.wrapping_shl(d) << 1) >> (64 - mb)) as u32;
                let w = ((((sign >> i) & 1) as u32) << sign_shift) | (e_blk.wrapping_sub(d) << mb) | m;
                put_word(o, wb, i, if a != 0 { w } else { 0 });
            }
        }
        if full && exc != 0 {
            let r = &mut readers[nl - 1];
            let mut x = exc;
            while x != 0 {
                let i = x.trailing_zeros() as usize;
                x &= x - 1;
                let w = if r.get(1) == 1 { (r.get(1) as u32) << sign_shift } else { r.get(fmt.width) as u32 };
                put_word(o, wb, i, w);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 11
    }

    fn gauss(s: &mut u64) -> f64 {
        let u1 = (lcg(s) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = lcg(s) as f64 / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[test]
    fn transpose_works() {
        let mut s = 3u64;
        let mut a = [0u64; 64];
        for x in a.iter_mut() {
            *x = lcg(&mut s) ^ (lcg(&mut s) << 21);
        }
        let orig = a;
        transpose64(&mut a);
        for i in 0..64 {
            for j in 0..64 {
                assert_eq!((a[i] >> j) & 1, (orig[j] >> i) & 1);
            }
        }
    }

    fn check(dt: DType, words: &[u32], plan: &Plan) {
        let fmt = FloatFmt::of(dt).unwrap();
        plan.validate(fmt).unwrap();
        let (layers, err) = encode_chunk(fmt, plan, words);
        let mut out = vec![0u32; words.len()];
        let refs: Vec<&[u8]> = layers.iter().map(|v| v.as_slice()).collect();
        decode_chunk(fmt, plan, &refs, words.len(), &mut out);
        let bad = words.iter().zip(&out).position(|(a, b)| a != b);
        assert!(bad.is_none(), "{dt:?} {plan:?} lossless: first mismatch {bad:?}");
        let mut prev = f64::INFINITY;
        for k in 1..layers.len() {
            decode_chunk(fmt, plan, &refs[..k], words.len(), &mut out);
            let e: f64 = words
                .iter()
                .zip(&out)
                .map(|(&w, &o)| {
                    let (a, b) = (fmt.to_f64(w), fmt.to_f64(o));
                    if a.is_finite() { (a - b) * (a - b) } else { 0.0 }
                })
                .sum();
            assert!((e - err[k - 1]).abs() <= 1e-9 * e.max(1e-30), "{dt:?} k={k} {e} {}", err[k - 1]);
            assert!(e <= prev * 1.5 + 1e-30, "{dt:?} k={k} error rose {prev} -> {e}");
            prev = e;
        }
    }

    #[test]
    fn roundtrip_formats() {
        let mut s = 7u64;
        for dt in [DType::BF16, DType::F16, DType::F32] {
            let mut words: Vec<u32> = (0..70_000)
                .map(|i| {
                    let v = gauss(&mut s) * 0.02 * if i % 1000 < 3 { 300.0 } else { 1.0 };
                    match dt {
                        DType::BF16 => crate::num::f32_to_bf16(v as f32) as u32,
                        DType::F16 => crate::num::f32_to_f16(v as f32) as u32,
                        _ => (v as f32).to_bits(),
                    }
                })
                .collect();
            let (inf, nan, negz, sub) = match dt {
                DType::F32 => (0x7F80_0000u32, 0x7FC0_0001u32, 0x8000_0000u32, 1u32),
                DType::F16 => (0x7C00, 0x7E01, 0x8000, 1),
                _ => (0x7F80, 0x7FC1, 0x8000, 1),
            };
            words[10] = 0;
            words[11] = negz;
            words[12] = sub;
            words[13] = sub | negz;
            words[600] = inf;
            words[601] = nan;
            for k in 0..300 {
                words[2000 + k] = 0;
            }
            let fmt = FloatFmt::of(dt).unwrap();
            for plan in [
                Plan::default_for(fmt),
                Plan { block: 64, chunk: 1 << 16, seg: 64, bounds: vec![2, 5], dmax: 9 },
                Plan { block: 1024, chunk: 1 << 16, seg: 1 << 16, bounds: vec![], dmax: 30 },
                Plan { block: 256, chunk: 1 << 16, seg: 512, bounds: vec![3, 3, 6, 6, 36], dmax: 30 },
            ] {
                check(dt, &words, &plan);
                check(dt, &words[..777], &plan);
            }
        }
    }
}

#[cfg(test)]
mod dbg {
    use super::*;
    #[test]
    fn dbg_exc_group() {
        let fmt = FloatFmt::of(DType::BF16).unwrap();
        let plan = Plan::default_for(fmt);
        let mut words = vec![0u32; 64];
        for i in 60..64 { words[i] = crate::num::f32_to_bf16(0.01 * (i as f32 - 58.0)) as u32; }
        let (layers, _) = encode_chunk(fmt, &plan, &words);
        let refs: Vec<&[u8]> = layers.iter().map(|v| v.as_slice()).collect();
        let mut out = vec![0u32; 64];
        decode_chunk(fmt, &plan, &refs, 64, &mut out);
        eprintln!("want {:x?}\n got {:x?}", &words[56..], &out[56..]);
        assert_eq!(out, words);
    }
}
