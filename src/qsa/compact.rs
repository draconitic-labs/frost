//! Indexed KV target v1. Pages are append-only below the published length.
//! The snapshot image is canonical. Sealed CUDA pages can own their packed rows.
use super::*;
use crate::device::indexed::{IndexedPages, PAGE, ROW, Window, exclusive_pages};
use half::f16;
use std::fs::File;
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

const GROUP: usize = 64;
const POOLS: usize = PAGE / POOL;
const BLOCK: usize = GROUP + 2;
const QG: usize = 2 * QUERY_HEADS * HEAD;
const IQ: usize = INDEX_HEADS * INDEX;
const FIRST_SPARSE: usize = (KEEP + 1) * POOL;
const HOST: &[u8; 8] = b"DRCQ8H01";
const CUDA: &[u8; 8] = b"DRCQ8C01";
const _: () = assert!(ROW == 2 * KV / GROUP * BLOCK && PAGE.is_multiple_of(POOL));

// Only a streamed CUDA history can keep immutable cold rows on local disk.
// The writable tail, complete FP32 index, and a working set of cold pages
// stay in the host grant. No path to the contents survives the request.
fn disk_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        if exclusive_pages() == 0 {
            return None;
        }
        let dir = PathBuf::from(std::env::var_os("DRACONITIC_QSA_DISK")?);
        if !dir.is_absolute() {
            return None;
        }
        // Never discount host memory for a directory we cannot actually use.
        // Allow a full cold history plus 1 GiB of filesystem headroom.
        let pages = (CONTEXT / PAGE - exclusive_pages()) * (crate::qwen::DEPTH / 4);
        match check_scratch(&dir, pages) {
            Ok(()) => Some(dir),
            Err(e) => {
                eprintln!("Draconitic using host QSA storage: {e}");
                None
            }
        }
    })
    .as_deref()
}

fn check_scratch(dir: &Path, pages: usize) -> Result<()> {
    use std::os::fd::AsRawFd;
    let probe = tempfile::tempfile_in(dir)?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: the open file owns the fd and fstatvfs fills stats on success.
    let stats = unsafe {
        if libc::fstatvfs(probe.as_raw_fd(), stats.as_mut_ptr()) != 0 {
            return Err(Error::last_os_error());
        }
        stats.assume_init()
    };
    let free = (stats.f_bavail as u128) * (stats.f_frsize as u128);
    if free < (pages as u128 * (PAGE * ROW) as u128) + (1 << 30) {
        return Err(invalid("insufficient free space for cold QSA pages"));
    }
    // Each immutable page can cost a separate mapping. Leave room for the
    // worker and driver mappings, including the ones already loaded.
    if let Ok(raw) = std::fs::read_to_string("/proc/sys/vm/max_map_count")
        && let Ok(limit) = raw.trim().parse::<usize>()
        && limit.saturating_sub(pages) < 32768
    {
        return Err(invalid("insufficient mapping capacity for cold QSA pages"));
    }
    Ok(())
}

#[derive(Clone)]
struct Page {
    rows: Vec<u8>,
    disk: Option<Arc<memmap2::Mmap>>,
    // Channel-major within a page. Each lane follows one independent
    // left-to-right dot, leaving the public group-major image unchanged.
    pools: Vec<[f32; POOLS]>,
}

impl Page {
    fn new(allocate_rows: bool) -> Result<Self> {
        let mut pools = Vec::new();
        pools.try_reserve_exact(INDEX).map_err(Error::other)?;
        pools.resize(INDEX, [0.; POOLS]);
        let mut page = Self {
            rows: Vec::new(),
            disk: None,
            pools,
        };
        if allocate_rows {
            page.allocate()?;
        }
        Ok(page)
    }

    fn payload(&self) -> &[u8] {
        self.disk.as_ref().map_or(&self.rows[..], |m| &m[..])
    }

    fn allocate(&mut self) -> Result<()> {
        if self.disk.is_some() {
            return Err(invalid("cannot modify a sealed QSA disk page"));
        }
        if self.rows.is_empty() {
            self.rows
                .try_reserve_exact(PAGE * ROW)
                .map_err(Error::other)?;
            self.rows.resize(PAGE * ROW, 0);
        }
        Ok(())
    }

    fn set_pool(&mut self, lane: usize, key: &[f32; INDEX]) {
        for (dst, &v) in self.pools.iter_mut().zip(key) {
            dst[lane] = v;
        }
    }

    fn scores(&self, query: &[f32; IQ]) -> [f32; POOLS] {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check above. No FMA or reassociation.
            return unsafe { self.avx_scores(query) };
        }
        self.score_lanes(query)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn avx_scores(&self, query: &[f32; IQ]) -> [f32; POOLS] {
        use std::arch::x86_64::{__m256, _mm256_add_ps, _mm256_mul_ps, _mm256_set1_ps};
        // Eight independent accumulators hide the latency of each ordered
        // sum. Separate operations preserve the existing two roundings.
        let mut sums = [[_mm256_set1_ps(-0.0); 2]; INDEX_HEADS];
        for (i, keys) in self.pools.iter().take(INDEX).enumerate() {
            // SAFETY: both representations are sixteen f32s by value.
            let v = unsafe { std::mem::transmute::<[f32; POOLS], [__m256; 2]>(*keys) };
            for (h, acc) in sums.iter_mut().enumerate() {
                let q = _mm256_set1_ps(query[h * INDEX + i]);
                acc[0] = _mm256_add_ps(acc[0], _mm256_mul_ps(q, v[0]));
                acc[1] = _mm256_add_ps(acc[1], _mm256_mul_ps(q, v[1]));
            }
        }
        // SAFETY: preserve the same lane and head order on conversion back.
        let dots = unsafe {
            std::mem::transmute::<[[__m256; 2]; INDEX_HEADS], [[f32; POOLS]; INDEX_HEADS]>(sums)
        };
        Self::finish_scores(dots)
    }

    fn score_lanes(&self, query: &[f32; IQ]) -> [f32; POOLS] {
        let mut dots = [[-0.0; POOLS]; INDEX_HEADS];
        for (i, keys) in self.pools.iter().enumerate() {
            for (h, dot) in dots.iter_mut().enumerate() {
                let q = query[h * INDEX + i];
                for lane in 0..POOLS {
                    dot[lane] += q * keys[lane];
                }
            }
        }
        Self::finish_scores(dots)
    }

    #[inline(always)]
    fn finish_scores(dots: [[f32; POOLS]; INDEX_HEADS]) -> [f32; POOLS] {
        std::array::from_fn(|lane| {
            dots.iter().map(|d| d[lane].max(0.)).sum::<f32>() / (INDEX as f32).sqrt()
        })
    }
}

pub(super) struct History {
    pages: Vec<Arc<Page>>,
    device: Option<IndexedPages>,
    // Forks reuse sealed read-only mappings, never the file's write cursor.
    spill: Option<File>,
    pub(super) len: usize,
}

impl Clone for History {
    fn clone(&self) -> Self {
        Self {
            pages: self.pages[..self.len.div_ceil(PAGE)].to_vec(),
            device: self.device.clone(),
            spill: None,
            len: self.len,
        }
    }
}

impl QsaState {
    pub(crate) fn compact_image_bytes(n: usize) -> usize {
        History::extent(n) + 32
    }
    /// Only visible rows and completed pools below the new root survive.
    /// A pool normalized by a rejected row cannot recover its previous sum,
    /// so keep the exact unnormalized tail at each possible cut.
    pub(crate) fn retain_window(&mut self, start: usize, tails: &[f32], keep: usize) -> Result<()> {
        let h = self
            .compact
            .as_mut()
            .ok_or_else(|| invalid("expected compact QSA"))?;
        let rows = h.len.saturating_sub(start);
        if !(1..=rows).contains(&keep) || tails.len() != rows * INDEX {
            return Err(invalid("invalid compact QSA verification cut"));
        }
        h.len = start + keep;
        h.pages.truncate(h.len.div_ceil(PAGE));
        if let Some(pages) = &mut h.device {
            pages.truncate(h.len);
        }
        self.tail_sum
            .copy_from_slice(&tails[(keep - 1) * INDEX..keep * INDEX]);
        Ok(())
    }

    /// Count only identical, immutable payloads. Partial pages and allocation
    /// overhead keep their full private grant even while a fork aliases them.
    pub(crate) fn shared_bytes(
        &self,
        seen: &mut std::collections::HashSet<usize>,
    ) -> (usize, usize) {
        let Some(h) = &self.compact else {
            return (0, 0);
        };
        let sealed = h.len / PAGE;
        let host = h
            .pages
            .iter()
            .take(sealed)
            .filter(|page| !seen.insert(Arc::as_ptr(page) as usize))
            .map(|page| page.rows.len() + POOLS * INDEX * 4)
            .sum();
        let device = h
            .device
            .as_ref()
            .map_or(0, |d| d.shared_bytes(sealed, seen));
        (host, device)
    }

    pub fn compact_budget(positions: usize) -> usize {
        // Includes full private tail and page, allocator and mirror descriptors.
        positions.min(CONTEXT).div_ceil(PAGE) * (PAGE * ROW + PAGE / POOL * INDEX * 4 + 512)
            + size_of::<Self>()
    }
    pub(crate) fn compact_host_budget(positions: usize, cuda: bool) -> usize {
        let mut bytes = Self::compact_budget(positions);
        if cuda {
            // Keep two writable pages for a panel straddling a boundary.
            // Charge every host index, including the CUDA selection fallback.
            let pages = positions.min(CONTEXT).div_ceil(PAGE);
            let sealed = pages.saturating_sub(2);
            bytes -= sealed.min(exclusive_pages()) * PAGE * ROW;
            if disk_dir().is_some() {
                // Keep 66 MiB per sparse layer for the file working set.
                // Account for each mapping in addition to Page metadata.
                let cold = sealed.saturating_sub(exclusive_pages());
                bytes -= cold.saturating_sub(1024) * PAGE * ROW;
                bytes += cold * 512;
            }
        }
        bytes
    }

    pub fn compact_device_budget(positions: usize) -> usize {
        crate::device::indexed::mirrored(positions.min(CONTEXT)).div_ceil(PAGE) * PAGE * ROW
            + crate::device::pool::budget(positions.min(CONTEXT))
    }
    pub fn device_bytes(&self) -> usize {
        self.compact
            .as_ref()
            .and_then(|h| h.device.as_ref())
            .map_or(0, IndexedPages::bytes)
    }
}

impl History {
    pub(super) fn new(cuda: bool) -> Self {
        Self {
            pages: Vec::new(),
            device: cuda.then(IndexedPages::default),
            spill: None,
            len: 0,
        }
    }

    fn seal_disk(&mut self, i: usize, dir: &Path) -> Result<()> {
        let page =
            Arc::get_mut(&mut self.pages[i]).ok_or_else(|| invalid("shared writable QSA page"))?;
        if page.disk.is_some() {
            return Ok(());
        }
        if page.rows.len() != PAGE * ROW {
            return Err(invalid("incomplete QSA disk page"));
        }
        if self.spill.is_none() {
            self.spill = Some(tempfile::tempfile_in(dir)?);
        }
        let file = self.spill.as_mut().unwrap();
        let offset = file.stream_position()?;
        file.write_all(&page.rows)?;
        // SAFETY: an anonymous, private file with one append-only writer.
        // Published extents are never modified, including after a cut or
        // rollback. A fork opens a new file before appending its own pages.
        let map = unsafe {
            memmap2::MmapOptions::new()
                .offset(offset)
                .len(PAGE * ROW)
                .map(&*file)?
        };
        page.disk = Some(Arc::new(map));
        page.rows = Vec::new();
        Ok(())
    }

    pub(super) fn reserve(&mut self, end: usize) -> Result<()> {
        let count = end.div_ceil(PAGE);
        self.pages
            .try_reserve(count.saturating_sub(self.pages.len()))
            .map_err(Error::other)?;
        let exclusive = if self.device.is_some() {
            exclusive_pages()
        } else {
            0
        };
        while self.pages.len() < count {
            // A caller may preflight an entire document at once. Reserve the
            // index now, and materialize writable CUDA rows a panel at a time.
            let allocate =
                self.pages.len() >= exclusive && (exclusive == 0 || disk_dir().is_none());
            self.pages.push(Arc::new(Page::new(allocate)?));
        }
        if end > self.len && !self.len.is_multiple_of(PAGE) {
            let i = self.len / PAGE;
            let tail = &mut self.pages[i];
            // A verification cut can turn a sealed page back into a private
            // partial page. Recover its exact bytes before the next append.
            if tail.payload().is_empty() {
                let mut copy = Page::new(false)?;
                copy.rows = self
                    .device
                    .as_ref()
                    .ok_or_else(|| invalid("missing QSA owner"))?
                    .readback(i)?;
                copy.pools.copy_from_slice(&tail.pools);
                *tail = Arc::new(copy);
            } else if tail.disk.is_some() || Arc::get_mut(tail).is_none() {
                let mut copy = Page::new(true)?;
                copy.rows.copy_from_slice(tail.payload());
                copy.pools.copy_from_slice(&tail.pools);
                *tail = Arc::new(copy);
            }
        }
        Ok(())
    }

    fn magic(cuda: bool) -> &'static [u8; 8] {
        if cuda { CUDA } else { HOST }
    }

    fn extent(n: usize) -> usize {
        HEADER + n * ROW + n.div_ceil(POOL) * INDEX * 4
    }

    pub(super) fn snapshot(&self, layer: u32, raw: &[f32; INDEX], cuda: bool) -> Result<Vec<u8>> {
        if self.device.is_some() != cuda {
            return Err(invalid("QSA executor mismatch"));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(QsaState::compact_image_bytes(self.len))
            .map_err(Error::other)?;
        bytes.extend_from_slice(Self::magic(cuda));
        bytes.extend_from_slice(&layer.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&(self.len as u64).to_le_bytes());
        for (i, page) in self.pages[..self.len.div_ceil(PAGE)].iter().enumerate() {
            let recovered;
            let rows: &[u8] = if page.payload().is_empty() {
                recovered = self
                    .device
                    .as_ref()
                    .ok_or_else(|| invalid("missing QSA owner"))?
                    .readback(i)?;
                &recovered
            } else {
                page.payload()
            };
            bytes.extend_from_slice(&rows[..(self.len - i * PAGE).min(PAGE) * ROW]);
        }
        for g in 0..self.len.div_ceil(POOL) {
            if g < self.len / POOL {
                for row in &self.pages[g / POOLS].pools {
                    bytes.extend_from_slice(&row[g % POOLS].to_le_bytes());
                }
            } else {
                for value in raw {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let checksum = Sha256::digest(&bytes);
        bytes.extend_from_slice(&checksum);
        Ok(bytes)
    }

    pub(super) fn restore(
        layer: u32,
        bytes: &[u8],
        gpu: Option<&crate::device::Device>,
    ) -> Result<QsaState> {
        let cuda = gpu.is_some();
        if bytes.len() < HEADER + 32
            || &bytes[..8] != Self::magic(cuda)
            || bytes[8..12] != layer.to_le_bytes()
            || bytes[12..16] != [0; 4]
        {
            return Err(invalid("compact QSA header, layer or executor mismatch"));
        }
        let n = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let (data, checksum) = bytes.split_at(bytes.len() - 32);
        if n > CONTEXT as u64
            || data.len() != Self::extent(n as usize)
            || Sha256::digest(data)[..] != *checksum
        {
            return Err(invalid("compact QSA extent or checksum mismatch"));
        }
        let n = n as usize;
        let (rows, pools) = data[HEADER..].split_at(n * ROW);
        for block in rows.chunks_exact(BLOCK) {
            let scale = scale(block);
            if !scale.is_finite()
                || scale.is_sign_negative()
                || block[2..].contains(&128)
                || (scale == 0. && block[2..].iter().any(|&c| c != 0))
            {
                return Err(invalid("invalid compact QSA scale or code"));
            }
        }
        let mut h = Self::new(cuda);
        h.reserve(n)?;
        for (i, part) in rows.chunks(PAGE * ROW).enumerate() {
            if let Some(gpu) = gpu
                && i < exclusive_pages()
                && part.len() == PAGE * ROW
            {
                h.device.as_mut().unwrap().restore_sealed(gpu, part)?;
            } else {
                let page = Arc::get_mut(&mut h.pages[i]).unwrap();
                page.allocate()?;
                page.rows[..part.len()].copy_from_slice(part);
                if cuda
                    && part.len() == PAGE * ROW
                    && let Some(dir) = disk_dir()
                {
                    h.seal_disk(i, dir)?;
                }
            }
        }
        let mut tail_sum = [0.; INDEX];
        for (g, row) in pools.chunks_exact(INDEX * 4).enumerate() {
            let mut key = [0.; INDEX];
            for (x, bits) in key.iter_mut().zip(row.as_chunks::<4>().0) {
                *x = f32::from_le_bytes(*bits);
                if !x.is_finite() {
                    return Err(invalid("nonfinite compact QSA index"));
                }
            }
            if g < n / POOL {
                Arc::get_mut(&mut h.pages[g / POOLS])
                    .unwrap()
                    .set_pool(g % POOLS, &key);
            } else {
                tail_sum = key;
            }
        }
        h.len = n;
        Ok(QsaState {
            layer,
            compact: Some(h),
            keys: Vec::new(),
            values: Vec::new(),
            pools: Vec::new(),
            tail_sum,
        })
    }
}

fn scale(block: &[u8]) -> f32 {
    f16::from_le_bytes([block[0], block[1]]).to_f32()
}

// Code against the actual rounded scale, including subnormal FP16. Reserve
// zero scale for a zero block and never emit the asymmetric -128 endpoint.
fn pack(src: &[f32], dst: &mut [u8]) -> Result<()> {
    debug_assert_eq!(src.len() / GROUP * BLOCK, dst.len());
    for (x, b) in src.chunks_exact(GROUP).zip(dst.chunks_exact_mut(BLOCK)) {
        let mut peak = 0f32;
        for &v in x {
            if !v.is_finite() {
                return Err(invalid("nonfinite QSA K/V"));
            }
            peak = peak.max(v.abs());
        }
        if peak == 0. {
            b.fill(0);
            continue;
        }
        let scale = f16::from_f32((peak / 127.).max(f16::from_bits(1).to_f32()));
        if !scale.is_finite() {
            return Err(invalid("QSA KV scale overflow"));
        }
        b[..2].copy_from_slice(&scale.to_le_bytes());
        let d = scale.to_f32();
        for (code, &v) in b[2..].iter_mut().zip(x) {
            *code = (v / d).round_ties_even().clamp(-127., 127.) as i8 as u8;
        }
    }
    Ok(())
}

fn unpack(src: &[u8], dst: &mut [f32]) {
    for (b, x) in src.chunks_exact(BLOCK).zip(dst.chunks_exact_mut(GROUP)) {
        let d = scale(b);
        for (v, &code) in x.iter_mut().zip(&b[2..]) {
            *v = code as i8 as f32 * d;
        }
    }
}

impl History {
    fn indexed_select(
        &mut self,
        gpu: &crate::device::Device,
        end: usize,
        iq: &[f32],
    ) -> Result<Vec<Vec<u32>>> {
        use crate::device::pool::BLOCK;
        let Some(device) = self
            .device
            .as_mut()
            .filter(|d| d.pools.usable(gpu, self.len))
        else {
            return Ok(self.select(end, iq));
        };
        let mut selectors: Vec<_> = (self.len + 1..=end).map(Selector::new).collect();
        let pages = &self.pages;
        let cached = device.pools.rank(
            gpu,
            self.len,
            iq,
            |index, out| {
                let first = index * (BLOCK / PAGE);
                for (p, page) in pages[first..first + BLOCK / PAGE].iter().enumerate() {
                    for (row, lanes) in out.chunks_exact_mut(BLOCK / POOL).zip(&page.pools) {
                        row[p * POOLS..(p + 1) * POOLS].copy_from_slice(lanes);
                    }
                }
            },
            |q, id, score| selectors[q].push(id, score),
        )?;
        Ok(self.select_from(end, iq, selectors, cached.unwrap_or(0) / PAGE))
    }
}

// Rank *final* scaled FP32 scores. Near the cutoff retain the one or two
// holes. Otherwise trim complete 1024-entry buffers to their best 512.
type Pair = (f32, u32);
fn rank(a: &Pair, b: &Pair) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

struct Selector {
    n: usize,
    pairs: Vec<Pair>,
    cutoff: Option<Pair>,
}

impl Selector {
    fn new(n: usize) -> Self {
        let groups = n / POOL;
        let capacity = match groups.saturating_sub(KEEP) {
            delta @ 0..=2 => delta,
            _ => groups.min(2 * KEEP),
        };
        Self {
            n,
            pairs: Vec::with_capacity(capacity),
            cutoff: None,
        }
    }

    fn push(&mut self, id: usize, score: f32) {
        let pair = (score, id as u32);
        let excess = self.n / POOL - KEEP;
        if excess <= 2 && self.pairs.len() == excess {
            let best = self.pairs.iter_mut().min_by(|a, b| rank(a, b)).unwrap();
            if rank(best, &pair).is_lt() {
                *best = pair;
            }
            return;
        }
        // A former first loser is still dominated by at least KEEP
        // candidates. Compare the final rounded score and original ID.
        if self
            .cutoff
            .is_some_and(|bound| !rank(&pair, &bound).is_lt())
        {
            return;
        }
        self.pairs.push(pair);
        if self.pairs.len() == 2 * KEEP {
            self.cutoff = Some(*self.pairs.select_nth_unstable_by(KEEP, rank).1);
            self.pairs.truncate(KEEP);
        }
    }

    fn finish(mut self) -> Vec<u32> {
        let groups = self.n / POOL;
        if groups <= KEEP {
            return (0..self.n as u32).collect();
        }
        let mut ids = Vec::with_capacity(KEEP * POOL + self.n % POOL);
        let mut kept = &mut self.pairs[..];
        if kept.len() > KEEP {
            kept.select_nth_unstable_by(KEEP, rank);
            kept = if groups < 2 * KEEP {
                &mut kept[KEEP..]
            } else {
                &mut kept[..KEEP]
            };
        }
        kept.sort_unstable_by_key(|p| p.1);
        let mut start = 0;
        for &(_, g) in kept.iter() {
            let pos = g * POOL as u32;
            if groups < 2 * KEEP {
                ids.extend(start..pos);
                start = pos + POOL as u32;
            } else {
                ids.extend(pos..pos + POOL as u32);
            }
        }
        if groups >= 2 * KEEP {
            start = (groups * POOL) as u32;
        }
        ids.extend(start..self.n as u32);
        ids
    }
}

impl History {
    fn select(&self, end: usize, iq: &[f32]) -> Vec<Vec<u32>> {
        let selectors = (self.len + 1..=end).map(Selector::new).collect();
        self.select_from(end, iq, selectors, 0)
    }

    fn select_from(
        &self,
        end: usize,
        iq: &[f32],
        mut selectors: Vec<Selector>,
        first: usize,
    ) -> Vec<Vec<u32>> {
        use rayon::prelude::*;
        let queries = iq.as_chunks::<IQ>().0;
        let skip = selectors.len() - queries.len();
        let pages = &self.pages[first..(end / POOL).div_ceil(POOLS)];
        let scan = |s: &mut Selector, query: &[f32; IQ], offset: usize, block: &[Arc<Page>]| {
            for (i, page) in block.iter().enumerate() {
                let base = (offset + i) * POOLS;
                let count = (s.n / POOL).saturating_sub(base).min(POOLS);
                for (lane, score) in page.scores(query).into_iter().take(count).enumerate() {
                    s.push(base + lane, score);
                }
            }
        };
        if queries.len() > 1 {
            // Independent queries need no intermediate support buffers.
            selectors[skip..]
                .par_iter_mut()
                .zip(queries)
                .for_each(|(s, q)| {
                    scan(s, q, first, pages);
                });
        } else if let Some(q) = queries.first() {
            let s = &mut selectors[skip];
            let n = s.n;
            let chunk = pages
                .len()
                .div_ceil(rayon::current_num_threads().min(8))
                .max(128);
            if pages.len() <= chunk {
                scan(s, q, first, pages);
            } else {
                // Far above the small-hole regime. Every global winner must
                // survive its own block, even with ties at the cutoff.
                let partial: Vec<_> = pages
                    .par_chunks(chunk)
                    .enumerate()
                    .map(|(i, block)| {
                        let mut local = Selector::new(n);
                        scan(&mut local, q, first + i * chunk, block);
                        local.pairs
                    })
                    .collect();
                for (score, id) in partial.into_iter().flatten() {
                    s.push(id as usize, score);
                }
            }
        }
        selectors.into_iter().map(Selector::finish).collect()
    }

    // Merge the monotone visible lists. Decode a packed row once for every
    // head and every participating input, without reordering any query.
    fn attend_cpu(&self, ids: &[Vec<u32>], qg: &[f32], attended: &mut [f32]) {
        let mut it: Vec<_> = ids.iter().map(|v| v.iter().copied().peekable()).collect();
        let mut peaks = vec![f32::NEG_INFINITY; ids.len() * QUERY_HEADS];
        let mut masses = vec![0f32; peaks.len()];
        let mut kv = [0.; 2 * KV];
        while let Some(t) = it.iter_mut().filter_map(|r| r.peek().copied()).min() {
            let pos = t as usize;
            let off = pos % PAGE * ROW;
            unpack(&self.pages[pos / PAGE].rows[off..off + ROW], &mut kv);
            for (i, row) in it.iter_mut().enumerate() {
                if row.next_if_eq(&t).is_none() {
                    continue;
                }
                for h in 0..QUERY_HEADS {
                    let j = i * QUERY_HEADS + h;
                    let base = h / (QUERY_HEADS / KV_HEADS) * HEAD;
                    let query = &qg[j * 2 * HEAD..][..HEAD];
                    let score = dot(query, &kv[base..base + HEAD]) / (HEAD as f32).sqrt();
                    let peak = peaks[j].max(score);
                    let old = (peaks[j] - peak).exp();
                    let weight = (score - peak).exp();
                    peaks[j] = peak;
                    masses[j] = masses[j] * old + weight;
                    let dst = &mut attended[j * HEAD..][..HEAD];
                    for (a, &v) in dst.iter_mut().zip(&kv[KV + base..]) {
                        *a = *a * old + weight * v;
                    }
                }
            }
        }
        for (dst, mass) in attended.chunks_exact_mut(HEAD).zip(masses) {
            for v in dst {
                *v /= mass;
            }
        }
    }
}

impl QsaLayer<'_> {
    pub(crate) fn compact_panel(
        &self,
        state: &mut QsaState,
        input: &[f32],
        output: &mut [f32],
        mut selected: Option<&mut Vec<usize>>,
        mut tails: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        let gpu = self.q.device();
        // Only the private terminal-block caller may omit whole query
        // panels. Public prefill still requires one output for each input.
        let skip = input.len().saturating_sub(output.len());
        if !input.len().is_multiple_of(INPUT)
            || output.len() > input.len()
            || !skip.is_multiple_of(16 * INPUT)
            || (skip > 0 && (output.len() < 16 * INPUT || selected.is_some() || tails.is_some()))
            || self.id != state.layer
            || state
                .compact
                .as_ref()
                .is_none_or(|h| h.device.is_some() != gpu.is_some())
        {
            return Err(invalid("compact QSA layer or executor mismatch"));
        }
        state.reserve_tokens(input.len() / INPUT)?;
        if let Some(saved) = &mut tails {
            saved.reserve_exact(input.len() / INPUT * INDEX);
        }
        let history = state.compact.as_mut().unwrap();
        if skip > 0
            && let Some(device) = &mut history.device
        {
            // The partial mirror lacks rows appended below. Reload that
            // entire page from the canonical owner on the next read.
            device.truncate(history.len / PAGE * PAGE);
        }
        let mut window = gpu.map(Window::new);
        let exclusive = if gpu.is_some() { exclusive_pages() } else { 0 };
        let mut release = history.len / PAGE;
        let mut outputs = output.chunks_mut(16 * INPUT);
        for (panel, x) in input.chunks(16 * INPUT).enumerate() {
            let count = x.len() / INPUT;
            let end = history.len + count;
            for page in &mut history.pages[history.len / PAGE..end.div_ceil(PAGE)] {
                Arc::get_mut(page).unwrap().allocate()?;
            }
            let reads = if panel * 16 * INPUT < skip { 0 } else { count };
            let sparse = (end + 1).saturating_sub(FIRST_SPARSE).min(reads);
            let mut projected = crate::weights::attention(
                x,
                [
                    (&self.q, QG, reads),
                    (&self.k, KV, count),
                    (&self.v, KV, count),
                    (&self.ik, INDEX, count),
                    (&self.iq, IQ, sparse),
                ],
            )?;
            let (qg, rest) = projected.split_at_mut(reads * QG);
            let (keys, rest) = rest.split_at_mut(count * KV);
            let (values, rest) = rest.split_at_mut(count * KV);
            let (index, iq) = rest.split_at_mut(count * INDEX);
            let mut raw = state.tail_sum;
            for i in 0..count {
                let pos = history.len + i;
                let angles = self.angles(pos);
                if reads != 0 {
                    for head in qg[i * QG..][..QG].chunks_exact_mut(2 * HEAD) {
                        norm_rope(&mut head[..HEAD], &self.gain_q, &angles);
                    }
                }
                let key = &mut keys[i * KV..][..KV];
                for head in key.chunks_exact_mut(HEAD) {
                    norm_rope(head, &self.gain_k, &angles);
                }
                if i >= count - sparse {
                    for head in iq[(i + sparse - count) * IQ..][..IQ].chunks_exact_mut(INDEX) {
                        norm_rope(head, &self.gain_iq, &angles);
                    }
                }
                let page = Arc::get_mut(&mut history.pages[pos / PAGE]).unwrap();
                let row = &mut page.rows[pos % PAGE * ROW..][..ROW];
                pack(key, &mut row[..ROW / 2])?;
                pack(&values[i * KV..][..KV], &mut row[ROW / 2..])?;
                for (sum, &new) in raw.iter_mut().zip(&index[i * INDEX..]) {
                    *sum += new;
                }
                if (pos + 1).is_multiple_of(POOL) {
                    let mut group = raw.map(|x| x / POOL as f32);
                    norm_rope(&mut group, &self.gain_ik, &self.angles(pos + 1 - POOL));
                    if !group.iter().all(|x| x.is_finite()) {
                        return Err(invalid("nonfinite QSA pool"));
                    }
                    page.set_pool(pos % PAGE / POOL, &group);
                    raw.fill(0.);
                }
                if let Some(saved) = &mut tails {
                    saved.extend_from_slice(&raw);
                }
            }
            if !raw
                .iter()
                .chain(iq.iter())
                .chain(qg.iter())
                .all(|x| x.is_finite())
            {
                return Err(invalid("nonfinite compact QSA projection"));
            }
            if reads == 0 {
                history.len = end;
                state.tail_sum = raw;
                continue;
            }
            let y = outputs.next().unwrap();
            let ids = match gpu {
                Some(_) if sparse == 0 => None,
                Some(g) => Some(history.indexed_select(g, end, iq)?),
                None => Some(history.select(end, iq)),
            };
            let mut attended = vec![0.; count * QUERY_HEADS * HEAD];
            if let Some(window) = &mut window {
                let pages = &history.pages[..end.div_ceil(PAGE)];
                history.device.as_mut().unwrap().attend(
                    window,
                    (pages, |p| p.payload()),
                    history.len,
                    ids.as_deref(),
                    qg,
                    &mut attended,
                )?;
            } else {
                history.attend_cpu(ids.as_deref().unwrap(), qg, &mut attended);
            }
            for (dst, qgate) in attended
                .chunks_exact_mut(HEAD)
                .zip(qg.chunks_exact(2 * HEAD))
            {
                crate::activation::multiply(dst, Some(&qgate[HEAD..]));
            }
            self.out.project_many(&attended, 0, INPUT, y)?;
            if !y.iter().all(|v| v.is_finite()) {
                return Err(invalid("nonfinite compact QSA output"));
            }
            // Proposed rows and completed pools above the old root are private.
            // A failed call never publishes them. A retry overwrites every lane.
            if let Some(dst) = selected.as_deref_mut() {
                match &ids {
                    Some(ids) => dst.extend(ids[0].iter().map(|&t| t as usize)),
                    None => dst.extend(0..=history.len),
                }
            }
            // Only publish device ownership after attendance and projection
            // succeed. This includes any skipped terminal queries above.
            while release < end / PAGE {
                if release < exclusive {
                    Arc::get_mut(&mut history.pages[release]).unwrap().rows = Vec::new();
                } else if gpu.is_some()
                    && let Some(dir) = disk_dir()
                {
                    history.seal_disk(release, dir)?;
                }
                release += 1;
            }
            history.len = end;
            state.tail_sum = raw;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
