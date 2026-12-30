//! The packed QSA pages and every consumer share their owning stage's stream.
use super::*;

pub(crate) const PAGE: usize = 64;
pub(crate) const ROW: usize = 1056;

// Dense attention ends at 2,051 positions. Keep it resident through
// the next page boundary so all later panels have explicit supports.
const RESIDENT: usize = 33 * PAGE;
const STAGE: usize = 16 * 2052 * ROW;

pub(crate) fn stage_bytes() -> usize {
    static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *STREAM.get_or_init(|| {
        std::env::var_os("DRACONITIC_QSA_STREAM").as_deref() == Some(std::ffi::OsStr::new("1"))
    }) {
        STAGE
    } else {
        0
    }
}

// Opt in to keeping sealed rows on the owning CUDA stage alone. The
// argument counts positions, aligned down to whole pages. A missing or
// invalid setting keeps the original recoverable host mirror.
pub(crate) fn exclusive_pages() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        if stage_bytes() == 0 {
            return 0;
        }
        std::env::var("DRACONITIC_QSA_RESIDENT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| (RESIDENT..=1_048_576).contains(&n))
            .unwrap_or(0)
            / PAGE
    })
}

pub(crate) fn mirrored(n: usize) -> usize {
    if stage_bytes() == 0 {
        n
    } else {
        n.min(RESIDENT.max(exclusive_pages() * PAGE))
    }
}

#[derive(Default)]
pub(super) struct Staging {
    host: Vec<u8>,
    device: Option<CudaSlice<u8>>,
    offsets: HashMap<(usize, usize), usize>,
    version: u64,
}

/// Scoped to one append-only layer call. Never store it in a request,
/// snapshot or fork. Another writer invalidates the shared arena.
pub(crate) struct Window<'a> {
    gpu: &'a Device,
    next: Option<(u64, usize)>,
}

impl<'a> Window<'a> {
    pub(crate) fn new(gpu: &'a Device) -> Self {
        Self { gpu, next: None }
    }
}

fn group_width(support: &[u32]) -> usize {
    if support
        .chunks(4)
        .all(|g| g[0].is_multiple_of(4) && g.iter().enumerate().all(|(j, &t)| t == g[0] + j as u32))
    {
        4
    } else {
        1
    }
}

// Keep ordered support lists intact. Deduplicate only the transfer of
// equal blocks. Each descriptor still points to the start of its own row
// or aligned group. A final partial group is never read past end.
fn gather<'a>(
    host: &mut Vec<u8>,
    offsets: &mut HashMap<(usize, usize), usize>,
    mut page_at: impl FnMut(usize) -> Option<&'a [u8]>,
    resident: usize,
    end: usize,
    ids: &[Vec<u32>],
) -> io::Result<usize> {
    host.try_reserve_exact(STAGE - host.len()).map_err(error)?;
    let mut from = host.len();
    'fill: loop {
        for support in ids {
            let width = group_width(support);
            for &id in support.iter().step_by(width) {
                let t = id as usize;
                if t < resident {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(entry) = offsets.entry((t, width))
                {
                    let page = page_at(t / PAGE)
                        .filter(|p| p.len() == PAGE * ROW)
                        .ok_or_else(|| error("invalid staged QSA page"))?;
                    let length = width.min(end - t) * ROW;
                    if host.len() + length > STAGE {
                        // No bytes from this append have been sent yet. One
                        // standalone panel, including every tail, always fits.
                        if from != 0 {
                            offsets.clear();
                            host.clear();
                            from = 0;
                            continue 'fill;
                        }
                        return Err(error("indexed staging exceeds reserved extent"));
                    }
                    entry.insert(host.len());
                    host.extend_from_slice(&page[(t % PAGE) * ROW..][..length]);
                }
            }
        }
        return Ok(from);
    }
}

pub(super) fn register(
    ctx: &Arc<CudaContext>,
    functions: &mut HashMap<u32, CudaFunction>,
) -> io::Result<()> {
    let module = ctx
        .load_module(Ptx::from_src(include_str!("../../kernels/indexed.ptx")))
        .map_err(error)?;
    functions.insert(330, module.load_function("indexed_tile").map_err(error)?);
    functions.insert(331, module.load_function("indexed_merge").map_err(error)?);
    Ok(())
}

// Each selected query has one descriptor followed (after all descriptors)
// by its addresses. Four aligned consecutive rows always fit in one page.
// The descriptor stores the table offset in the high word and the exact
// row count above a one-bit grouping flag in the low word.
fn selected_table(ids: &[Vec<u32>], mut address: impl FnMut(usize, usize) -> u64) -> Vec<u64> {
    let capacity = ids.len() + ids.iter().map(|v| v.len().div_ceil(4)).sum::<usize>();
    let mut table = Vec::with_capacity(capacity);
    table.resize(ids.len(), 0);
    for (i, support) in ids.iter().enumerate() {
        let width = group_width(support);
        let grouped = width == 4;
        table[i] = (table.len() as u64) << 32 | (support.len() as u64) << 1 | u64::from(grouped);
        for &t in support.iter().step_by(width) {
            table.push(address(t as usize, width));
        }
    }
    table
}

#[derive(Clone, Default)]
pub(crate) struct IndexedPages {
    kv: Vec<Arc<CudaSlice<u8>>>,
    pub(crate) pools: pool::PoolIndex,
}

impl IndexedPages {
    pub(crate) fn truncate(&mut self, positions: usize) {
        self.kv.truncate(positions.div_ceil(PAGE));
        self.pools.truncate(positions);
    }

    pub(crate) fn bytes(&self) -> usize {
        self.kv.len() * PAGE * ROW + self.pools.bytes()
    }

    /// Restores can have fewer physical pages than the committed extent.
    pub(crate) fn shared_bytes(&self, sealed: usize, seen: &mut HashSet<usize>) -> usize {
        self.kv
            .iter()
            .take(sealed)
            .filter(|page| !seen.insert(Arc::as_ptr(page) as usize))
            .count()
            * PAGE
            * ROW
            + self.pools.shared_bytes(sealed.saturating_mul(PAGE), seen)
    }

    pub(crate) fn readback(&self, index: usize) -> io::Result<Vec<u8>> {
        let page = self
            .kv
            .get(index)
            .ok_or_else(|| error("missing resident QSA page"))?;
        page.stream().clone_dtoh(&**page).map_err(error)
    }

    pub(crate) fn restore_sealed(&mut self, gpu: &Device, rows: &[u8]) -> io::Result<()> {
        debug_assert_eq!(rows.len(), PAGE * ROW);
        self.kv
            .push(Arc::new(gpu.stream.clone_htod(rows).map_err(error)?));
        Ok(())
    }

    // Restore mirrored pages lazily. A fork rewrites only its partial page, while
    // ordinary continuation uploads just the new rows (including losing groups).
    // None denotes a complete causal prefix, without per-row support vectors.
    pub(crate) fn attend<T>(
        &mut self,
        window: &mut Window<'_>,
        (pages, view): (&[T], impl Fn(&T) -> &[u8]),
        start: usize,
        ids: Option<&[Vec<u32>]>,
        qg: &[f32],
        dst: &mut [f32],
    ) -> io::Result<()> {
        let gpu = window.gpu;
        let stream = &gpu.stream;
        let batch = dst.len() / 4096;
        let end = start
            .checked_add(batch)
            .ok_or_else(|| error("QSA length overflow"))?;
        if !(1..=16).contains(&batch)
            || pages.len() != end.div_ceil(PAGE)
            || qg.len() != batch * 8192
            || dst.len() != batch * 4096
            || self
                .kv
                .first()
                .is_some_and(|p| !Arc::ptr_eq(p.stream(), stream))
            || match ids {
                None => end > 2051,
                Some(ids) => {
                    ids.len() != batch
                        || ids.iter().enumerate().any(|(i, v)| {
                            v.is_empty()
                                || v.len() > 2051
                                || v.iter().any(|&t| t as usize > start + i)
                        })
                }
            }
        {
            return Err(error("invalid QSA device geometry, owner or support"));
        }
        let mut mem = gpu.memory.borrow_mut();
        let m = &mut *mem;
        // Discard unreachable pages after any failed attempt.
        self.truncate(start);
        let first = self.kv.len().min(start / PAGE);
        let resident = mirrored(end);
        for (i, page) in pages
            .iter()
            .take(resident.div_ceil(PAGE))
            .enumerate()
            .skip(first)
        {
            let host = view(page);
            if host.len() != PAGE * ROW {
                return Err(error("invalid QSA page size"));
            }
            let hi = (end - i * PAGE).min(PAGE) * ROW;
            let upload = |page: &mut CudaSlice<u8>, lo: usize| {
                stream
                    .memcpy_htod(&host[lo..hi], &mut page.slice_mut(lo..hi))
                    .map_err(error)
            };
            let lo = if let Some(page) = self.kv.get_mut(i).and_then(Arc::get_mut) {
                let lo = (start - i * PAGE) * ROW;
                upload(page, lo)?;
                lo
            } else {
                let mut page = stream.alloc_zeros(PAGE * ROW).map_err(error)?;
                upload(&mut page, 0)?;
                self.kv.truncate(i);
                self.kv.push(Arc::new(page));
                0
            };
            m.stats.activation_upload_bytes += (hi - lo) as u64;
        }

        let tiles = ids
            .map_or(end, |v| v.iter().map(Vec::len).max().unwrap())
            .div_ceil(PAGE);
        let stage = &mut m.indexed_stage;
        let mut staged = None;
        if end > resident {
            let ids = ids.ok_or_else(|| error("staged QSA requires explicit support"))?;
            if window.next.take() != Some((stage.version, start)) {
                stage.host.clear();
                stage.offsets.clear();
            } else if !start.is_multiple_of(4) {
                // The last aligned block may have gained rows. An
                // irregular singleton at the same address remains valid.
                stage.offsets.remove(&(start / 4 * 4, 4));
            }
            stage.version = stage
                .version
                .checked_add(1)
                .ok_or_else(|| error("staging version overflow"))?;
            // Index the slice before projecting the page. Map::nth may
            // have to run a stateful mapping on every skipped element.
            let from = gather(
                &mut stage.host,
                &mut stage.offsets,
                |i| pages.get(i).map(&view),
                resident,
                end,
                ids,
            )?;
            if !stage.host.is_empty() {
                if stage.device.is_none() {
                    stage.device = Some(stream.alloc_zeros(STAGE).map_err(error)?);
                }
                let device = stage.device.as_mut().unwrap();
                if from < stage.host.len() {
                    let append = &stage.host[from..];
                    stream
                        .memcpy_htod(append, &mut device.slice_mut(from..stage.host.len()))
                        .map_err(error)?;
                    m.stats.indexed_staged_bytes += append.len() as u64;
                    m.stats.activation_upload_bytes += append.len() as u64;
                }
                staged = Some(device.device_ptr(stream));
            }
        }
        let mut leases = HashMap::new();
        let mut base = |index: usize| {
            leases
                .entry(index)
                .or_insert_with(|| self.kv[index].device_ptr(stream))
                .0
        };
        let (pointers, prefix, reads, saved) = match ids {
            Some(ids) => (
                selected_table(ids, |t, width| {
                    if t < resident {
                        base(t / PAGE) + ((t % PAGE) * ROW) as u64
                    } else {
                        staged.as_ref().unwrap().0 + stage.offsets[&(t, width)] as u64
                    }
                }),
                0,
                ids.iter().map(Vec::len).sum(),
                0,
            ),
            None => {
                let total = batch * start + batch * (batch + 1) / 2;
                // Only pair full-prefix panels with multiple tiles. A single
                // short tile keeps its original parallelism.
                let pairs = if tiles > 1 { batch / 2 } else { 0 };
                let saved = pairs * (start + pairs);
                (
                    (0..tiles).map(base).collect(),
                    (start + 1) as i32,
                    total - saved,
                    saved,
                )
            }
        };
        // Gates are applied on the host after attention.
        let mut queries = Vec::with_capacity(dst.len());
        for pair in qg.chunks_exact(512) {
            queries.extend_from_slice(&pair[..256]);
        }
        let (offset, words) = if tiles == 1 {
            (0, dst.len())
        } else {
            (dst.len(), dst.len() + batch * 16 * tiles * 258)
        };
        if m.pointers.len() < pointers.len() {
            m.pointers = stream.alloc_zeros(pointers.len()).map_err(error)?;
        }
        if m.input.len() < queries.len() {
            m.input = stream.alloc_zeros(queries.len()).map_err(error)?;
        }
        if m.output.len() < words {
            m.output = stream.alloc_zeros(words).map_err(error)?;
        }
        stream
            .memcpy_htod(&pointers, &mut m.pointers)
            .map_err(error)?;
        stream.memcpy_htod(&queries, &mut m.input).map_err(error)?;
        let siblings = if saved > 0 { 2 } else { 1 };
        let cfg = LaunchConfig {
            grid_dim: (tiles as u32, 2, batch.div_ceil(siblings) as u32),
            block_dim: (256 * siblings as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // Page leases span synchronization. Each warp writes its own head
        // directly for a single tile, or a partial beyond the result prefix.
        unsafe {
            stream
                .launch_builder(&gpu.functions[&330])
                .arg(&m.pointers)
                .arg(&m.input)
                .arg(&mut m.output.slice_mut(offset..words))
                .arg(&prefix)
                .arg(&(batch as i32))
                .launch(cfg)
                .map_err(error)?;
            if tiles > 1 {
                stream
                    .launch_builder(&gpu.functions[&331])
                    .arg(&mut m.output)
                    .arg(&(tiles as i32))
                    .launch(LaunchConfig {
                        grid_dim: ((batch * 16) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        ..cfg
                    })
                    .map_err(error)?;
            }
        }
        stream
            .memcpy_dtoh(&m.output.slice(..dst.len()), dst)
            .map_err(error)?;
        stream.synchronize().map_err(error)?;
        if end > resident {
            window.next = Some((stage.version, end));
        }
        m.stats.indexed_launches += if tiles == 1 { 1 } else { 2 };
        m.stats.indexed_kv_read_bytes += (reads * ROW) as u64;
        m.stats.indexed_kv_saved_bytes += (saved * ROW) as u64;
        m.stats.activation_upload_bytes += (pointers.len() * 8 + queries.len() * 4) as u64;
        m.stats.result_download_bytes += (dst.len() * 4) as u64;
        Ok(())
    }
}

#[test]
fn selected_table_preserves_groups_tails_and_irregular_rows() {
    // Disjoint page bases catch arithmetic across the page boundary.
    let base = |page: usize| (page as u64 + 1) << 32;
    let mut ids: Vec<Vec<u32>> = (0..4)
        .map(|tail| (4..2052).chain(2060..2060 + tail).collect())
        .collect();
    ids.extend([
        vec![63, 64, 65, 66],
        vec![4, 6, 5, 7],
        vec![0, 1, 2, 3, 8, 10],
    ]);
    let table = selected_table(&ids, |t, _| base(t / PAGE) + (t % PAGE * ROW) as u64);
    assert_eq!(table.len(), ids.len() + 512 + 3 * 513 + 4 + 4 + 6);
    for (i, support) in ids.iter().enumerate() {
        let offset = (table[i] >> 32) as usize;
        let count = (table[i] as u32 >> 1) as usize;
        let grouped = table[i] & 1 != 0;
        assert_eq!(grouped, i < 4);
        assert_eq!(count, support.len());
        for (j, &t) in support.iter().enumerate() {
            let addr = if grouped {
                table[offset + j / 4] + (j % 4 * ROW) as u64
            } else {
                table[offset + j]
            };
            let t = t as usize;
            assert_eq!(addr, base(t / PAGE) + (t % PAGE * ROW) as u64);
        }
    }
}

#[test]
fn staged_union_preserves_independent_tails_and_holes() {
    let start = RESIDENT as u32;
    let tail: Vec<_> = (0..2 * PAGE * ROW)
        .map(|i| ((i / ROW) % 127) as u8)
        .collect();
    let pages = tail.chunks_exact(PAGE * ROW).collect::<Vec<_>>();
    let ids = vec![
        (0..4).chain(start + 60..start + 65).collect(),
        (start + 60..start + 66).collect(),
        vec![start + 63, start + 61, start + 65],
    ];
    let mut buf = Vec::new();
    let page_at = |i: usize| pages.get(i - RESIDENT / PAGE).copied();
    let mut offsets = HashMap::new();
    assert_eq!(
        gather(
            &mut buf,
            &mut offsets,
            page_at,
            RESIDENT,
            RESIDENT + 66,
            &ids
        )
        .unwrap(),
        0
    );
    // Both aligned groups appear once, plus three irregular singles.
    assert_eq!(buf.len(), 9 * ROW);
    for support in &ids {
        let width = group_width(support);
        for (i, &t) in support.iter().enumerate() {
            if t < start {
                continue;
            }
            let address = offsets[&(support[i / width * width] as usize, width)] + i % width * ROW;
            let offset = (t - start) as usize * ROW;
            assert_eq!(&buf[address..][..ROW], &tail[offset..][..ROW]);
        }
    }
    let only_prefix = vec![vec![0, 1, 2]];
    let before = buf.len();
    let from = gather(
        &mut buf,
        &mut offsets,
        page_at,
        RESIDENT,
        RESIDENT + 66,
        &only_prefix,
    )
    .unwrap();
    assert_eq!((from, buf.len()), (before, before));
    assert_eq!(STAGE, 34_670_592);
}

#[test]
fn staged_views_read_only_unique_chunks_and_retry_a_failed_last_page() {
    let n = 1_048_575;
    let last = (n - 1) / PAGE;
    let near = RESIDENT / PAGE + 7;
    let a = (near * PAGE + 60) as u32;
    let b = (n - 3) as u32;
    let ids = vec![
        (a..a + 4).chain(b..b + 1).collect(),
        (a..a + 4).chain(b..b + 3).collect(),
    ];
    let mut buf = Vec::new();
    let good = vec![3; PAGE * ROW];
    for fail in [true, false] {
        let mut offsets = HashMap::new();
        buf.clear();
        let mut reads = Vec::new();
        let pages = |i| {
            assert!(i == near || i == last);
            if fail && i == last {
                &good[..good.len() - 1]
            } else {
                good.as_slice()
            }
        };
        let result = gather(
            &mut buf,
            &mut offsets,
            |i| {
                reads.push(i);
                Some(pages(i))
            },
            RESIDENT,
            n,
            &ids,
        );
        assert_eq!(reads, [near, last]);
        assert_eq!(result.is_err(), fail);
        if !fail {
            assert_eq!(result.unwrap(), 0);
            assert_eq!(offsets[&(b as usize, 4)], 4 * ROW);
            assert_eq!(buf, good[..7 * ROW]);
        }
    }
}

#[test]
fn support_window_restarts_once_before_the_upload() {
    let page = vec![97; PAGE * ROW];
    let r = RESIDENT as u32;
    let ids = vec![(r..r + 8).collect()];
    // Even a hit early in the list must be copied on the restarted pass.
    let mut buf = vec![0; STAGE - ROW];
    let mut offsets = HashMap::from([((RESIDENT, 4), 0)]);
    let first = gather(
        &mut buf,
        &mut offsets,
        |_| Some(&page),
        RESIDENT,
        RESIDENT + 8,
        &ids,
    )
    .unwrap();
    assert_eq!(first, 0);
    assert_eq!(offsets[&(RESIDENT, 4)], 0);
    assert_eq!(offsets[&(RESIDENT + 4, 4)], 4 * ROW);
    assert_eq!(buf, &page[..8 * ROW]);
    let from = gather(
        &mut buf,
        &mut offsets,
        |_| panic!("copied full hits"),
        RESIDENT,
        RESIDENT + 9,
        &ids,
    )
    .unwrap();
    assert_eq!(from, buf.len());
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn support_window_respects_clipped_tails_interruptions_and_retries() {
    let gpu = Device::new(0, 128 << 20).unwrap();
    let mut pages = vec![vec![1u8; PAGE * ROW]; RESIDENT / PAGE + 1];
    for (i, row) in pages.last_mut().unwrap().chunks_mut(ROW).enumerate() {
        for (j, block) in row.chunks_mut(66).enumerate() {
            block[..2].copy_from_slice(&0x2800u16.to_le_bytes());
            block[2..].fill((1 + i * 2 + j) as u8);
        }
    }
    let mut changed = pages.clone();
    for block in changed.last_mut().unwrap().chunks_exact_mut(66) {
        block[2..].fill(113);
    }
    let r = RESIDENT as u32;
    let q = vec![0.01; 8192];
    let run = |h: &mut IndexedPages,
               w: &mut Window<'_>,
               src: &[Vec<u8>],
               start: usize,
               ids: Vec<u32>,
               rows: usize| {
        let mut out = vec![0.0f32; 4096];
        let before = gpu.stats().indexed_staged_bytes;
        h.attend(
            w,
            (src, Vec::as_slice),
            RESIDENT + start,
            Some(&[ids]),
            &q,
            &mut out,
        )
        .unwrap();
        let bytes = gpu.stats().indexed_staged_bytes - before;
        assert_eq!(
            bytes,
            if stage_bytes() > 0 {
                (rows * ROW) as u64
            } else {
                0
            }
        );
        out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let mut x = IndexedPages::default();
    let mut w = Window::new(&gpu);
    run(&mut x, &mut w, &pages, 4, (r..r + 5).collect(), 5);
    let got = run(&mut x, &mut w, &pages, 5, (r..r + 6).collect(), 2);
    let full = run(&mut x, &mut w, &pages, 6, (r..r + 4).collect(), 0);
    let other = run(
        &mut IndexedPages::default(),
        &mut Window::new(&gpu),
        &changed,
        6,
        (r..r + 4).collect(),
        4,
    );
    assert_ne!(other, full);
    assert_eq!(
        run(&mut x, &mut w, &pages, 7, (r..r + 4).collect(), 4),
        full
    );
    if stage_bytes() > 0 {
        let mut bad = pages.clone();
        bad.last_mut().unwrap().pop();
        assert!(
            x.attend(
                &mut w,
                (&bad, Vec::as_slice),
                RESIDENT + 8,
                Some(&[vec![r, r + 1, r + 2, r + 3, r + 8]]),
                &q,
                &mut vec![0.0; 4096]
            )
            .is_err()
        );
        assert_eq!(
            run(&mut x, &mut w, &pages, 8, (r..r + 4).collect(), 4),
            full
        );
    }
    let fresh = run(
        &mut IndexedPages::default(),
        &mut Window::new(&gpu),
        &pages,
        5,
        (r..r + 6).collect(),
        6,
    );
    assert_eq!(got, fresh);
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn staged_cuda_preserves_payloads_and_accumulation_order() {
    let gpu = Device::new(0, 128 << 20).unwrap();
    let start = RESIDENT + 65;
    let batch = 4;
    let mut original = vec![vec![0u8; PAGE * ROW]; (start + batch).div_ceil(PAGE)];
    for (i, block) in original
        .iter_mut()
        .flat_map(|p| p.chunks_exact_mut(66))
        .enumerate()
    {
        block[..2].copy_from_slice(&0x2800u16.to_le_bytes());
        for (j, b) in block[2..].iter_mut().enumerate() {
            *b = ((i * 37 + j * 11) % 255) as u8;
        }
    }
    let short = [
        original[0].as_slice(),
        original[RESIDENT / PAGE].as_slice(),
        original[RESIDENT / PAGE + 1].as_slice(),
    ];
    let r = RESIDENT as u32;
    let ids: Vec<Vec<u32>> = vec![
        (0..60).chain(r..r + 4).chain(r + 60..r + 66).collect(),
        vec![1, 8, 63, r + 1, r + 3, r + 63, r + 66],
        (0..60).chain(r + 60..r + 68).collect(),
        (r..r + 4).chain(r + 60..r + 69).collect(),
    ];
    let remapped: Vec<Vec<u32>> = ids
        .iter()
        .map(|v| {
            v.iter()
                .map(|&t| if t < r { t } else { t - r + 64 })
                .collect()
        })
        .collect();
    let q: Vec<_> = (0..batch * 8192)
        .map(|i| (i % 19) as f32 * 0.003 - 0.02)
        .collect();
    let mut reference = vec![0.; batch * 4096];
    IndexedPages::default()
        .attend(
            &mut Window::new(&gpu),
            (&short, |p| *p),
            129,
            Some(&remapped),
            &q,
            &mut reference,
        )
        .unwrap();
    let mut x = IndexedPages::default();
    let mut answer = vec![0.; batch * 4096];
    let visits = std::cell::Cell::new(0usize);
    x.attend(
        &mut Window::new(&gpu),
        (&original, |p| {
            visits.set(visits.get() + 1);
            p.as_slice()
        }),
        start,
        Some(&ids),
        &q,
        &mut answer,
    )
    .unwrap();
    // Four distinct aligned remote groups plus four individual remote
    // rows. A mapped iterator can accidentally visit skipped pages.
    let expected = if stage_bytes() != 0 {
        RESIDENT / PAGE + 8
    } else {
        original.len()
    };
    assert_eq!(visits.get(), expected);
    assert_eq!(
        x.bytes(),
        mirrored(start + batch).div_ceil(PAGE) * PAGE * ROW
    );
    assert!(
        answer
            .iter()
            .zip(reference)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(gpu.stats().indexed_staged_bytes > 0, stage_bytes() != 0);
    let mut seen = HashSet::new();
    assert_eq!(x.shared_bytes(usize::MAX, &mut seen), 0);
    let mut fork = x.clone();
    fork.truncate(RESIDENT - 1);
    assert_eq!(
        fork.shared_bytes((RESIDENT - 1) / PAGE, &mut seen),
        (RESIDENT - PAGE) * ROW
    );
}
