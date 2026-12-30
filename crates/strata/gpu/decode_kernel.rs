//! GPU (PTX) decoder for strata EBP chunks: one thread per segment.
//!
//! Built by scripts/build_ptx.sh with rustc's NVPTX back end into gpu/decode.ptx, which the
//! host side (src/gpu.rs) loads through the CUDA driver. The layout is the one written by
//! src/ebp.rs `encode_chunk` (layout version 3): a chunk's segments decode independently, each
//! with its own rANS stream and a recorded bit offset in every layer.
//!
//! One block decodes one chunk and builds its rANS lookup table in shared memory; thread t
//! decodes segment t. The plane walk is the one of `decode_chunk_bytes` (64-bit masks, software
//! PDEP), but reconstruction is bit-sliced instead of transposed: while the planes are read, the
//! output words are assembled as bit-planes across the group's 64 values, in registers -
//!   mantissa bit j  = OR over d of (values leading at plane d) & (bits at plane d + j)
//!   exponent bit b  = OR over d with bit b of (e_blk - d) set, of (values leading at plane d)
//! using a sliding window of the last mb significance masks. Only the final word bit-planes are
//! transposed, as 8x8 bit blocks inside one u64. No per-thread array is indexed by value: such an
//! index differs across the threads of a warp and splits every access into 32 transactions.
//!
//! No panicking path may remain (a bare PTX module cannot link core's panic functions), so
//! indexing is unchecked and divisions use non-panicking forms.
#![no_std]
#![feature(abi_ptx, stdarch_nvptx, asm_experimental_arch)]
#![allow(clippy::missing_safety_doc)]

use core::arch::asm;
use core::arch::nvptx::{_block_dim_x, _block_idx_x, _thread_idx_x};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

pub const MAXL: usize = 12;
const SIG0: u32 = 3;
const SYM_DEEP: u32 = 3;
const SYM_EXC: u32 = 4;
const NSYM: u32 = 5;
const GROUP: u32 = 64;
const SCALE_BITS: u32 = 12;
const RANS_L: u64 = 1 << 31;
const TAB_SHIFT: u32 = 4;

/// Shared memory per block (must match `SMEM_PER_BLOCK` in src/gpu.rs): cumulative frequencies
/// (26 x u32, padded) and the first pair symbol of each 16-slot rANS bucket.
pub const SMEM_PER_BLOCK: u32 = 384;
const S_CUM: u32 = 0;
const S_TAB: u32 = 128;

core::arch::global_asm!(".extern .shared .align 16 .b8 strata_smem[];");

/// Must match `GpuJob` in src/gpu.rs.
#[repr(C)]
pub struct Job {
    pub out_off: u64,
    pub lay_off: [u64; MAXL],
    pub lay_len: [u32; MAXL],
    pub n: u32,
    pub k: u32,
    pub nl: u32,
    pub block: u32,
    pub mbits: u32,
    pub width: u32,
    pub bounds: [u8; MAXL],
    pub raw: u32,
    pub seg: u32,
}

macro_rules! ix {
    ($a:expr, $i:expr) => {
        *$a.get_unchecked($i as usize)
    };
}
macro_rules! ixm {
    ($a:expr, $i:expr) => {
        *$a.get_unchecked_mut($i as usize)
    };
}

#[inline(always)]
fn div(a: u32, b: u32) -> u32 {
    a.checked_div(b).unwrap_or(0)
}
/// Block barrier. Not `_syncthreads` (`bar.sync` = `barrier.sync.aligned`): LLVM may duplicate
/// it into divergent branches, and an aligned barrier reached from two instructions in one warp
/// deadlocks. The non-aligned form counts threads and is legal in divergent code (sm_70+).
#[inline(always)]
unsafe fn sync() {
    asm!("barrier.sync 0;");
}
#[inline(always)]
unsafe fn sbase() -> u32 {
    let r: u32;
    asm!("mov.u32 {0}, strata_smem;", out(reg32) r);
    r
}
#[inline(always)]
unsafe fn st8(a: u32, v: u32) {
    asm!("st.shared.u8 [{0}], {1};", in(reg32) a, in(reg32) v);
}
#[inline(always)]
unsafe fn ld8(a: u32) -> u32 {
    let r: u32;
    asm!("ld.shared.u8 {0}, [{1}];", out(reg32) r, in(reg32) a);
    r
}
#[inline(always)]
unsafe fn st32(a: u32, v: u32) {
    asm!("st.shared.u32 [{0}], {1};", in(reg32) a, in(reg32) v);
}
#[inline(always)]
unsafe fn ld32(a: u32) -> u32 {
    let r: u32;
    asm!("ld.shared.u32 {0}, [{1}];", out(reg32) r, in(reg32) a);
    r
}
#[inline(always)]
fn clock() -> u64 {
    let r: u64;
    unsafe { asm!("mov.u64 {0}, %clock64;", out(reg64) r) };
    r
}

/// Unaligned little-endian u32.
#[inline(always)]
unsafe fn rd32(p: *const u8) -> u32 {
    (*p as u32) | (*p.add(1) as u32) << 8 | (*p.add(2) as u32) << 16 | (*p.add(3) as u32) << 24
}

/// Buffered LSB-first bit reader: aligned 32-bit loads, up to 63 bits held. Reads up to 8 bytes
/// past the stream (the host pads the device buffer).
#[derive(Clone, Copy)]
struct Bits {
    p: *const u32,
    buf: u64,
    n: u32,
}

impl Bits {
    #[inline(always)]
    unsafe fn at(ptr: *const u8, bit: u32) -> Bits {
        let a = ptr as usize;
        let off = bit + 8 * (a & 3) as u32;
        let p = ((a & !3) as *const u32).add((off >> 5) as usize);
        Bits { p: p.add(1), buf: (*p >> (off & 31)) as u64, n: 32 - (off & 31) }
    }
    /// The next `k` (<= 32) bits.
    #[inline(always)]
    unsafe fn get(&mut self, k: u32) -> u32 {
        if self.n < k {
            self.buf |= (*self.p as u64) << self.n;
            self.p = self.p.add(1);
            self.n += 32;
        }
        let v = (self.buf as u32) & (((1u64 << k) - 1) as u32);
        self.buf >>= k;
        self.n -= k;
        v
    }
    /// The next `k` (<= 64) bits.
    #[inline(always)]
    unsafe fn get64(&mut self, k: u32) -> u64 {
        if k <= 32 {
            self.get(k) as u64
        } else {
            let lo = self.get(32) as u64;
            lo | (self.get(k - 32) as u64) << 32
        }
    }
}

/// Bytes of the segment table at `p` (0 for a single segment).
#[inline(always)]
unsafe fn table_bytes(p: *const u8, nseg: u32) -> u32 {
    if nseg < 2 { 0 } else { 1 + (nseg * *p as u32).div_ceil(8) }
}

/// The table of `nseg` packed lengths at `p` (see ebp::put_table): returns the sum of the first
/// `s` entries and the table's bytes.
#[inline(always)]
unsafe fn seg_offset(p: *const u8, nseg: u32, s: u32) -> (u32, u32) {
    if nseg < 2 {
        return (0, 0);
    }
    let w = *p as u32;
    let mut r = Bits::at(p.add(1), 0);
    let mut sum = 0;
    for _ in 0..s {
        sum += r.get(w);
    }
    (sum, table_bytes(p, nseg))
}

/// Software PDEP: the low bits of `v` deposited at the set bits of `mask`, in order. Done in
/// 32-bit halves (64-bit integer operations are pairs of 32-bit ones on the GPU).
#[inline(always)]
fn scatter(v: u64, mask: u64) -> u64 {
    let lo = mask as u32;
    let hi = (mask >> 32) as u32;
    let r_lo = scatter32(v as u32, lo);
    let r_hi = scatter32((v >> lo.count_ones()) as u32, hi);
    r_lo as u64 | (r_hi as u64) << 32
}
#[inline(always)]
fn scatter32(mut v: u32, mut m: u32) -> u32 {
    let mut r = 0u32;
    while m != 0 {
        let low = m & m.wrapping_neg();
        r |= low & 0u32.wrapping_sub(v & 1);
        v >>= 1;
        m ^= low;
    }
    r
}

/// Transpose the 8x8 bit matrix held in a u64 (row r = byte r, column c = bit c).
#[inline(always)]
fn transpose8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^= t ^ (t << 28);
    x
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn strata_decode(blob: *const u8, jobs: *const Job, njobs: u32, out: *mut u8, prof: *mut u64) {
    let jid = _block_idx_x() as u32;
    let t = _thread_idx_x() as u32;
    let nt = _block_dim_x() as u32;
    if jid >= njobs {
        return;
    }
    let job = &*jobs.add(jid as usize);
    let dst = out.add(job.out_off as usize);
    if job.raw != 0 {
        let src = blob.add(job.lay_off[0] as usize);
        let mut i = t;
        while i < job.lay_len[0] {
            *dst.add(i as usize) = *src.add(i as usize);
            i += nt;
        }
        return;
    }
    let n = job.n;
    let block = job.block;
    let wb = job.width / 8;
    let nseg = div(n + job.seg - 1, job.seg);
    let nblocks = div(n + block - 1, block);
    let l0 = blob.add(job.lay_off[0] as usize);
    let raw_start = nblocks + (nblocks + 7) / 8;
    let p0 = raw_start + raw_before(l0, n, block, wb, nblocks);
    let rl = rd32(l0.add(p0 as usize));
    let rp = l0.add(p0 as usize + 4);

    // the chunk's rANS model -> shared lookup table
    let sm = sbase();
    let mut a = 0u32;
    if rl > 0 {
        a = (*rp as u32 + 1).min(NSYM * NSYM);
        if t < 26 {
            let mut c = 0u32;
            for s in 0..t.min(a) {
                c += (*rp.add(1 + 2 * s as usize) as u32) | (*rp.add(2 + 2 * s as usize) as u32) << 8;
            }
            st32(sm + S_CUM + 4 * t, if t >= a { 1 << SCALE_BITS } else { c });
        }
    }
    sync();
    if rl > 0 {
        let mut bucket = t;
        while bucket < 1 << (SCALE_BITS - TAB_SHIFT) {
            let slot = bucket << TAB_SHIFT;
            let (mut lo, mut hi) = (0u32, 25u32);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if ld32(sm + S_CUM + 4 * mid) <= slot {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            st8(sm + S_TAB + bucket, lo);
            bucket += nt;
        }
    }
    sync();
    if t >= nseg {
        return;
    }
    let s = Seg { blob, job, dst, l0, sm, t, nseg, raw_start, p0, rl, rp, a, prof };
    match (job.mbits, job.width) {
        (7, 16) => s.run::<7, 8, 16>(),
        (10, 16) => s.run::<10, 5, 16>(),
        (23, 32) => s.run::<23, 8, 32>(),
        _ => {}
    }
}

/// Bytes of raw blocks before block `b` (all but the chunk's last block are full).
#[inline(always)]
unsafe fn raw_before(l0: *const u8, n: u32, block: u32, wb: u32, b: u32) -> u32 {
    let nblocks = div(n + block - 1, block);
    let bm = l0.add(nblocks as usize);
    let mut c = 0;
    for bi in 0..b {
        if (*bm.add((bi / 8) as usize) >> (bi % 8)) & 1 == 1 {
            c += if bi + 1 == nblocks { n - bi * block } else { block };
        }
    }
    c * wb
}

/// One thread's segment of a chunk.
struct Seg {
    blob: *const u8,
    job: *const Job,
    dst: *mut u8,
    l0: *const u8,
    sm: u32,
    t: u32,
    nseg: u32,
    raw_start: u32,
    p0: u32,
    rl: u32,
    rp: *const u8,
    a: u32,
    prof: *mut u64,
}

impl Seg {
    /// Decode the segment; MB mantissa bits, EB exponent bits, W bits per value.
    #[inline(always)]
    unsafe fn run<const MB: u32, const EB: u32, const W: u32>(&self) {
        let job = &*self.job;
        let (l0, sm, t, nseg) = (self.l0, self.sm, self.t, self.nseg);
        let mut t0 = clock();
        let mut cyc = [0u64; 4]; // setup, symbols, planes, output
        let n = job.n;
        let k = job.k;
        let nl = job.nl;
        let full = k == nl;
        const { assert!(MB < 24 && EB <= 8) };
        let wb = W / 8;
        let block = job.block;
        let seg = job.seg;
        let nblocks = div(n + block - 1, block);
        let emax = l0;
        let bm = l0.add(nblocks as usize);
        let is_raw = |bi: u32| (*bm.add((bi / 8) as usize) >> (bi % 8)) & 1 == 1;

        // my rANS stream
        let ml = 1 + 2 * self.a;
        let mut sp = self.rp;
        let mut x: u64 = 0;
        if self.rl > 0 {
            let (before, tl) = seg_offset(self.rp.add(ml as usize), nseg, t);
            sp = self.rp.add((ml + tl + before) as usize);
            x = (rd32(sp) as u64) << 32 | rd32(sp.add(4)) as u64;
            sp = sp.add(8);
        }
        // my position in every layer read
        let mut rd: [Bits; MAXL] = core::mem::zeroed();
        for l in 0..k {
            let p = if l == 0 { l0.add((self.p0 + 4 + self.rl) as usize) } else { self.blob.add(ix!(job.lay_off, l) as usize) };
            let (before, tl) = seg_offset(p, nseg, t);
            ixm!(rd, l) = Bits::at(p.add(tl as usize), before);
        }
        let last_plane = |l: u32| -> u32 { if l + 1 < nl { ix!(job.bounds, l) as u32 } else { 63 } };

        let g_lo = t * seg;
        let g_hi = if g_lo + seg < n { g_lo + seg } else { n };
        // raw blocks of my segment
        let mut ro = self.raw_start + raw_before(l0, n, block, wb, div(g_lo, block));
        let mut b0 = g_lo;
        while b0 < g_hi {
            if is_raw(div(b0, block)) {
                let bytes = ((if b0 + block < n { b0 + block } else { n }) - b0) * wb;
                for i in 0..bytes {
                    *self.dst.add((b0 * wb + i) as usize) = *l0.add((ro + i) as usize);
                }
                ro += bytes;
            }
            b0 += block;
        }
        let lap = |c: &mut [u64; 4], i: usize, t0: &mut u64| {
            let now = clock();
            *c.get_unchecked_mut(i) += now - *t0;
            *t0 = now;
        };
        lap(&mut cyc, 0, &mut t0);

        let mut g0 = g_lo;
        while g0 < g_hi {
            if is_raw(div(g0, block)) {
                g0 += GROUP;
                continue;
            }
            let gn = if g_hi - g0 < GROUP { g_hi - g0 } else { GROUP };
            // symbols -> masks
            let (mut m0, mut m1, mut m2, mut deep, mut exc) = (0u64, 0u64, 0u64, 0u64, 0u64);
            let mut i = 0u32;
            while i < gn {
                let slot = (x & ((1 << SCALE_BITS) - 1)) as u32;
                let mut s = ld8(sm + S_TAB + (slot >> TAB_SHIFT));
                let mut c1 = ld32(sm + S_CUM + 4 * s + 4);
                while c1 <= slot {
                    s += 1;
                    c1 = ld32(sm + S_CUM + 4 * s + 4);
                }
                let c = ld32(sm + S_CUM + 4 * s);
                x = (c1 - c) as u64 * (x >> SCALE_BITS) + (slot - c) as u64;
                if x < RANS_L {
                    x = (x << 32) | rd32(sp) as u64;
                    sp = sp.add(4);
                }
                for (j, sym) in [(i, s / NSYM), (i + 1, s % NSYM)] {
                    let bit = if j < gn { 1u64 << j } else { 0 };
                    m0 |= if sym == 0 { bit } else { 0 };
                    m1 |= if sym == 1 { bit } else { 0 };
                    m2 |= if sym == 2 { bit } else { 0 };
                    deep |= if sym == SYM_DEEP { bit } else { 0 };
                    exc |= if sym == SYM_EXC { bit } else { 0 };
                }
                i += 2;
            }
            lap(&mut cyc, 1, &mut t0);

            let e_blk = *emax.add(div(g0, block) as usize) as u32;
            // win[j]: values leading at plane p - 1 - j; man[j]: mantissa bit j + 1 (from the
            // top); ex[b]: exponent bit b
            let mut win = [0u64; 24];
            let mut man = [0u64; 24];
            let mut ex = [0u64; 8];
            let mut notsig = deep;
            let mut early = m0 | m1 | m2;
            let mut ref_m = 0u64;
            let mut sign = 0u64;
            let mut p = 0u32;
            let mut fin = false;
            for l in 0..k {
                let mut r = ix!(rd, l);
                let lp = last_plane(l);
                while p <= lp {
                    ref_m = (ref_m | ix!(win, 0)) & !ix!(win, MB);
                    if notsig == 0 && ref_m == 0 && early == 0 {
                        fin = true;
                        break;
                    }
                    let (ns, bits);
                    if p < SIG0 {
                        ns = if p == 0 { m0 } else if p == 1 { m1 } else { m2 };
                        early &= !ns;
                        bits = ns | scatter(r.get64(ref_m.count_ones()), ref_m);
                    } else {
                        let active = notsig | ref_m;
                        bits = scatter(r.get64(active.count_ones()), active);
                        ns = bits & notsig;
                        notsig &= !ns;
                    }
                    sign |= scatter(r.get64(ns.count_ones()), ns);
                    // bits at plane p are mantissa bit p - d of the values leading at plane d
                    for j in 0..MB {
                        ixm!(man, j) |= ix!(win, j) & bits;
                    }
                    let e = e_blk.wrapping_sub(p);
                    for b in 0..EB {
                        ixm!(ex, b) |= ns & 0u64.wrapping_sub(((e >> b) & 1) as u64);
                    }
                    for j in (1..MB + 1).rev() {
                        ixm!(win, j) = ix!(win, j - 1);
                    }
                    ixm!(win, 0) = ns;
                    p += 1;
                }
                ixm!(rd, l) = r;
                if fin {
                    break;
                }
            }
            if !fin && !full {
                // midpoint reconstruction: a one at the first unread plane of every unfinished value
                ref_m = (ref_m | ix!(win, 0)) & !ix!(win, MB);
                for j in 0..MB {
                    ixm!(man, j) |= ix!(win, j) & ref_m;
                }
            }
            lap(&mut cyc, 2, &mut t0);

            // word bit-plane b: mantissa below MB, exponent above, sign on top
            let plane = |b: u32| -> u64 {
                if b < MB {
                    ix!(man, MB - 1 - b)
                } else if b < MB + EB {
                    ix!(ex, b - MB)
                } else if b == W - 1 {
                    sign
                } else {
                    0
                }
            };
            let mut er = ix!(rd, nl - 1);
            let o = self.dst.add((g0 * wb) as usize);
            for c in 0..8u32 {
                if 8 * c >= gn {
                    break;
                }
                let mut wv = [0u32; 8];
                for set in 0..W / 8 {
                    let mut x8 = 0u64;
                    for r in 0..8 {
                        x8 |= ((plane(8 * set + r) >> (8 * c)) & 0xFF) << (8 * r);
                    }
                    let x8 = transpose8(x8);
                    for (i, w) in wv.iter_mut().enumerate() {
                        *w |= (((x8 >> (8 * i)) & 0xFF) as u32) << (8 * set);
                    }
                }
                if full {
                    let mut em = (exc >> (8 * c)) & 0xFF;
                    while em != 0 {
                        let i = em.trailing_zeros();
                        em &= em - 1;
                        let w = if er.get(1) == 1 { er.get(1) << (W - 1) } else { er.get(W) };
                        for (j, v) in wv.iter_mut().enumerate() {
                            if j as u32 == i {
                                *v = w;
                            }
                        }
                    }
                }
                let oc = o.add((8 * c * wb) as usize);
                if 8 * c + 8 <= gn {
                    let oq = oc as *mut u64;
                    if W == 16 {
                        *oq = wv[0] as u64 | (wv[1] as u64) << 16 | (wv[2] as u64) << 32 | (wv[3] as u64) << 48;
                        *oq.add(1) = wv[4] as u64 | (wv[5] as u64) << 16 | (wv[6] as u64) << 32 | (wv[7] as u64) << 48;
                    } else {
                        for q in 0..4 {
                            *oq.add(q) = wv[2 * q] as u64 | (wv[2 * q + 1] as u64) << 32;
                        }
                    }
                } else {
                    for (i, &w) in wv.iter().enumerate() {
                        if 8 * c + (i as u32) < gn {
                            for b in 0..wb {
                                *oc.add((i as u32 * wb + b) as usize) = (w >> (8 * b)) as u8;
                            }
                        }
                    }
                }
            }
            if full {
                ixm!(rd, nl - 1) = er;
            }
            lap(&mut cyc, 3, &mut t0);
            g0 += GROUP;
        }
        if !self.prof.is_null() {
            for (i, &c) in cyc.iter().enumerate() {
                asm!("red.global.add.u64 [{0}], {1};", in(reg64) self.prof.add(i), in(reg64) c);
            }
        }
    }
}
