//! Bounded gather within one immutable, fixed-stride table. Convolution,
//! model projection and token history still consume original token order.
use crate::{HEADS, HashSpec};
pub(crate) const PANEL: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reads {
    /// Unique physical rows read, summed over independent panels.
    pub rows: usize,
    /// Maximal consecutive source slices visited (not an OS I/O count).
    pub runs: usize,
}

impl std::ops::AddAssign for Reads {
    fn add_assign(&mut self, rhs: Self) {
        self.rows += rhs.rows;
        self.runs += rhs.runs;
    }
}

// Callers validate input IDs and output shape before any write. Sort the
// addresses, never the payload. Repeated rows copy from the first destination.
pub(crate) fn gather<const N: usize, T: Copy>(
    data: &[u8],
    stride: usize,
    ids: &[u32],
    output: &mut [T],
    width: usize,
    decode: impl Fn(&[u8], &mut [T]),
) -> Reads {
    debug_assert_eq!(output.len(), ids.len() * width);
    let mut reads = Reads::default();
    for (ids, dst) in ids
        .chunks(N)
        .zip(output.chunks_mut(N.saturating_mul(width)))
    {
        // Includes one-token decode and a single n-gram's ordered partitions.
        if ids.windows(2).all(|p| p[0] < p[1]) {
            let mut next = None;
            for (&id, target) in ids.iter().zip(dst.chunks_exact_mut(width)) {
                let at = id as usize * stride;
                decode(&data[at..at + stride], target);
                reads.runs += usize::from(next != Some(id));
                next = id.checked_add(1);
            }
            reads.rows += ids.len();
            continue;
        }
        let mut order = [(0u32, 0usize); N];
        let order = &mut order[..ids.len()];
        for (i, &id) in ids.iter().enumerate() {
            order[i] = (id, i * width);
        }
        order.sort_unstable();
        for run in order.chunk_by(|a, b| b.0 - a.0 <= 1) {
            let first = run[0].0 as usize;
            let end = run.last().unwrap().0 as usize + 1;
            let span = &data[first * stride..end * stride];
            reads.runs += 1;
            reads.rows += end - first;
            for (src, targets) in span
                .chunks_exact(stride)
                .zip(run.chunk_by(|a, b| a.0 == b.0))
            {
                let at = targets[0].1;
                decode(src, &mut dst[at..at + width]);
                for &(_, to) in &targets[1..] {
                    dst.copy_within(at..at + width, to);
                }
            }
        }
    }
    reads
}

pub(crate) fn embeddings(
    data: &[u8],
    stride: usize,
    ids: &[u32],
    out: &mut [f32],
    width: usize,
    decode: impl Fn(&[u8], &mut [f32]),
) -> std::io::Result<Reads> {
    if stride == 0
        || width == 0
        || ids.len().checked_mul(width) != Some(out.len())
        || ids.iter().any(|&id| id as usize >= data.len() / stride)
    {
        return Err(crate::invalid("invalid embedding rows or output extent"));
    }
    Ok(gather::<PANEL, _>(data, stride, ids, out, width, decode))
}

// Distinct projection keys may share a bank or collide within just one
// partition. Resolve the actual immutable addresses before reading payloads.
pub(crate) fn lexical<T: Copy, const STRIDE: usize>(
    rows: &[[u8; STRIDE]],
    spec: &HashSpec,
    keys: impl ExactSizeIterator<Item = [u64; 2]>,
    out: &mut [T],
    width: usize,
    decode: impl Fn(&[u8], &mut [T]),
) -> Reads {
    let mut ids = [0; PANEL * HEADS];
    let ids = &mut ids[..keys.len() * HEADS];
    for (pair, dst) in keys.zip(ids.chunks_exact_mut(HEADS)) {
        for (bank, key) in pair.into_iter().enumerate() {
            dst[bank * 8..bank * 8 + 8].copy_from_slice(&spec.indices(bank, key));
        }
    }
    gather::<{ PANEL * HEADS }, _>(rows.as_flattened(), STRIDE, ids, out, width, decode)
}

#[test]
fn demand_only_runs_scatter_exact_bits_and_stop_at_panel_boundary() {
    use std::cell::RefCell;
    let data = [0u8, 1, 2, 3, 4, 5, 6, 7];
    let ids = [7, 4, 5, 1, 1, 3, 5, 7, 7, 7, 7, 7, 7, 7, 7, 7, 0, 1, 6];
    let mut out = [0.; 38];
    let seen = RefCell::new(Vec::new());
    let reads = gather::<8, _>(&data, 1, &ids, &mut out, 2, |src, dst| {
        seen.borrow_mut().push(src[0]);
        dst[0] = f32::from_bits(0x7fc00000 + u32::from(src[0]));
        dst[1] = -0.;
    });
    assert_eq!(reads, Reads { rows: 9, runs: 6 });
    assert_eq!(*seen.borrow(), [1, 3, 4, 5, 7, 7, 0, 1, 6]);
    for (row, &id) in out.chunks_exact(2).zip(&ids) {
        assert_eq!(row[0].to_bits(), 0x7fc00000 + id);
        assert_eq!(row[1].to_bits(), 0x80000000);
    }
}
