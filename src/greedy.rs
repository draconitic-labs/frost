//! Return canonical FP32 vocabulary choices while screening packed Q8_0 rows.
mod perturbed;
pub use perturbed::{GumbelChoice, GumbelDraw};

use crate::format::invalid;
use crate::weights::{Q8Input, Tensor};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io::Result;

const TILE: usize = 1024;
const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct GreedyChoice {
    pub row: usize,
    pub score: f32,
    /// Number of vocabulary rows evaluated by the original FP32 projector.
    pub exact_rows: usize,
}

impl GreedyChoice {
    fn empty() -> Self {
        Self {
            row: 0,
            score: f32::NEG_INFINITY,
            exact_rows: 0,
        }
    }

    fn consider(&mut self, row: usize, score: f32) -> Result<()> {
        if !score.is_finite() {
            return Err(invalid("nonfinite vocabulary score"));
        }
        if score > self.score || (score == self.score && row < self.row) {
            self.row = row;
            self.score = score;
        }
        self.exact_rows += 1;
        Ok(())
    }

    fn refine(&mut self, weights: &Tensor<'_>, x: &[f32], row: usize) -> Result<()> {
        let mut value = [0.0];
        weights.project(x, row, &mut value)?;
        self.consider(row, value[0])
    }
}

fn exhaustive(weights: &Tensor<'_>, x: &[f32], rows: usize) -> Result<GreedyChoice> {
    let mut scores = [0.; TILE];
    let mut best = GreedyChoice::empty();
    for start in (0..rows).step_by(TILE) {
        let scores = &mut scores[..(rows - start).min(TILE)];
        weights.project(x, start, scores)?;
        for (i, &v) in scores.iter().enumerate() {
            best.consider(start + i, v)?;
        }
    }
    Ok(best)
}

// Use a full binary32 epsilon. This also leaves margin over the usual nearest-rounding u.
pub(crate) fn gamma(depth: usize) -> Option<f64> {
    let e = depth as f64 * f64::from(f32::EPSILON);
    (e < 0.25).then(|| (e / (1. - e)).next_up())
}

struct Bound {
    coefficients: Vec<f32>,
    inflate: f64,
    underflow: f64,
}

impl Bound {
    fn new(x: &[f32], packed: &Q8Input) -> Option<Self> {
        let blocks = x.len() / BLOCK;
        // In the ordinary kernel each lane follows one FMA per 32 inputs, then
        // two pairwise adds and at most seven more adds. The integer kernel
        // uses eight independent block accumulators and a three-add tree.
        let original = gamma(blocks + 9)?;
        let quant = gamma(blocks.div_ceil(8) + 3)?;
        let mut coefficients = Vec::with_capacity(blocks);
        for (real, rounded) in x
            .chunks_exact(BLOCK)
            .zip(packed.decoded().chunks_exact(BLOCK))
        {
            let mut residual = 0.0_f64;
            let mut original_norm = 0.0_f64;
            let mut rounded_norm = 0.0_f64;
            for (&a, &b) in real.iter().zip(rounded) {
                let a = f64::from(a);
                let b = f64::from(b);
                residual = (residual + (a - b).abs().next_up()).next_up();
                original_norm = (original_norm + a.abs()).next_up();
                rounded_norm = (rounded_norm + b.abs()).next_up();
            }
            // Every signed code has magnitude <= 128, including the -128 endpoint.
            let err = (residual + (original * original_norm).next_up()).next_up();
            let coeff = 128. * (err + (quant * rounded_norm).next_up()).next_up();
            let mut stored = coeff as f32;
            if f64::from(stored) < coeff {
                stored = stored.next_up();
            }
            if !stored.is_finite() {
                return None;
            }
            coefficients.push(stored.max(f32::MIN_POSITIVE));
        }
        Some(Self {
            coefficients,
            inflate: (1. / (1. - quant)).next_up(),
            // Covers additive underflow in each FMA/add tree, including a
            // flushed tiny result. Nonzero subnormal original inputs take the full path.
            underflow: (8. * x.len() as f64 + 128.) * f64::from(f32::MIN_POSITIVE),
        })
    }

    fn upper(&self, approximate: f32, scale_sum: f32) -> f64 {
        // scale_sum itself was rounded; invert its forward error bound before adding it.
        let sum = ((f64::from(scale_sum) + self.underflow).next_up() * self.inflate).next_up();
        (f64::from(approximate) + (sum + self.underflow).next_up()).next_up()
    }
}

fn matrix_rows(weights: &Tensor<'_>, x: &[f32]) -> Result<usize> {
    let [width, count] = weights.dims() else {
        return Err(invalid("greedy projection requires a matrix"));
    };
    if *width != x.len() || x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("invalid greedy input width or value"));
    }
    Ok(*count)
}

/// False requests the canonical fallback. Errors from the consumer retain their original meaning.
fn scan_q8(
    weights: &Tensor<'_>,
    x: &[f32],
    mut visit: impl FnMut(usize, &[f32], &[f32], &Bound) -> Result<()>,
) -> Result<bool> {
    let Ok(rows) = weights.q8_rows() else {
        return Ok(false);
    };
    if x.iter().any(|v| v.is_subnormal() || v.abs() > 16_777_216.) {
        return Ok(false);
    }
    let Ok(input) = Q8Input::pack(x) else {
        return Ok(false);
    };
    let Some(bound) = Bound::new(x, &input) else {
        return Ok(false);
    };
    // Finite Q8 blocks bound every absolute original input and decoded weight by
    // 2^24. Even width usize::MAX times 2^48 is below FP32 overflow.
    let mut scores = [0.0; TILE];
    let mut radii = [0.0; TILE];
    for start in (0..rows.len()).step_by(TILE) {
        let n = (rows.len() - start).min(TILE);
        let scores = &mut scores[..n];
        let radii = &mut radii[..n];
        if rows
            .slice(start, n)?
            .project_bounded(&input, &bound.coefficients, scores, radii)
            .is_err()
        {
            return Ok(false);
        }
        visit(start, scores, radii, &bound)?;
    }
    Ok(true)
}

/// Select the maximum row under exactly the same finite FP32 scores and first-tie
/// convention as a full Tensor::project. Other weight types and inputs outside the
/// certified Q8 arithmetic envelope use the canonical projector.
pub fn exact_greedy(weights: &Tensor<'_>, x: &[f32]) -> Result<GreedyChoice> {
    let count = matrix_rows(weights, x)?;
    let mut best = GreedyChoice::empty();
    let all_zero = x.iter().all(|v| *v == 0.);
    let screened = scan_q8(weights, x, |start, scores, radii, bound| {
        if all_zero {
            return Ok(()); // Finite packed scales are checked by the whole traversal.
        }
        let anchor = (1..scores.len()).fold(0, |winner, i| {
            if scores[i] > scores[winner] {
                i
            } else {
                winner
            }
        });
        let first = scores[anchor] > best.score;
        if first {
            best.refine(weights, x, start + anchor)?;
        }
        for i in 0..scores.len() {
            if !(first && i == anchor) && bound.upper(scores[i], radii[i]) >= f64::from(best.score)
            {
                best.refine(weights, x, start + i)?;
            }
        }
        Ok(())
    })?;
    if !screened {
        return exhaustive(weights, x, count);
    }
    if all_zero {
        best.refine(weights, x, 0)?;
    }
    Ok(best)
}

#[derive(Debug)]
pub struct TopK {
    /// Descending canonical FP32 score, then ascending vocabulary row on ties.
    pub ordered: Vec<(usize, f32)>,
    /// Number of distinct rows evaluated with Tensor::project.
    pub exact_rows: usize,
}

// Better entries compare smaller, so a max-heap exposes the kth (worst retained) entry.
#[derive(Clone, Copy, PartialEq)]
struct Rank(usize, f32);
impl Eq for Rank {}
impl Ord for Rank {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .1
            .partial_cmp(&self.1)
            .expect("finite ranked scores")
            .then(self.0.cmp(&other.0))
    }
}
impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn retain(heap: &mut BinaryHeap<Rank>, k: usize, entry: Rank) {
    if heap.len() < k {
        heap.push(entry);
    } else if entry < *heap.peek().unwrap() {
        *heap.peek_mut().unwrap() = entry;
    }
}

fn full_top_k(weights: &Tensor<'_>, x: &[f32], count: usize, k: usize) -> Result<TopK> {
    let mut scores = vec![0.; count];
    weights.project(x, 0, &mut scores)?;
    if scores.iter().any(|s| !s.is_finite()) {
        return Err(invalid("nonfinite vocabulary score"));
    }
    let mut ordered: Vec<_> = scores.into_iter().enumerate().collect();
    let by_rank = |a: &(usize, f32), b: &(usize, f32)| Rank(a.0, a.1).cmp(&Rank(b.0, b.1));
    if k < count {
        ordered.select_nth_unstable_by(k, by_rank);
        ordered.truncate(k);
        ordered.shrink_to_fit();
    }
    ordered.sort_unstable_by(by_rank);
    Ok(TopK {
        ordered,
        exact_rows: count,
    })
}

/// Return 1..=vocabulary canonical FP32 results, with lower IDs first on score ties.
/// Packed screening preserves the kth cutoff using outward score endpoints.
pub fn exact_top_k(weights: &Tensor<'_>, x: &[f32], k: usize) -> Result<TopK> {
    if k == 1 {
        let best = exact_greedy(weights, x)?;
        return Ok(TopK {
            ordered: vec![(best.row, best.score)],
            exact_rows: best.exact_rows,
        });
    }
    let count = matrix_rows(weights, x)?;
    if k == 0 || k > count {
        return Err(invalid("top-k must be in 1..=vocabulary"));
    }
    // On the 248,320-row head, screening crossed the dense CPU path around 32k–49k
    // requested results. A large request can spend its first scan on canonical scores.
    if k >= count.div_ceil(8) {
        return full_top_k(weights, x, count, k);
    }
    let all_zero = x.iter().all(|&v| v == 0.);
    let mut upper = Vec::new();
    let mut leaders = BinaryHeap::with_capacity(k);
    let screened = scan_q8(weights, x, |start, scores, radii, bound| {
        if !all_zero {
            if start == 0 {
                upper.reserve_exact(count);
            }
            for (i, (&score, &radius)) in scores.iter().zip(radii).enumerate() {
                let limit = bound.upper(score, radius);
                // The cast is monotone and the canonical score is representable in f32.
                // Rounding upward also keeps the stored endpoint above the real-valued bound.
                let mut value = limit as f32;
                if f64::from(value) < limit {
                    value = value.next_up();
                }
                upper.push(value);
                retain(&mut leaders, k, Rank(start + i, score));
            }
        }
        Ok(())
    })?;
    if !screened {
        drop(upper);
        drop(leaders);
        return full_top_k(weights, x, count, k);
    }
    if all_zero {
        // The scan validated every weight scale. Retrieve the first k native score bit patterns.
        return full_top_k(weights, x, k, k);
    }
    let mut ids: Vec<_> = leaders.drain().map(|r| r.0).collect();
    ids.sort_unstable();
    let mut one = [0.];
    for &id in &ids {
        weights.project(x, id, &mut one)?;
        if !one[0].is_finite() {
            return Err(invalid("nonfinite vocabulary score"));
        }
        leaders.push(Rank(id, one[0]));
    }
    // Each exact seed is already in the heap. Merge their sorted IDs into the row traversal.
    let mut seeds = ids.into_iter().peekable();
    let mut exact_rows = k;
    let mut scratch = [0.; TILE];
    let mut row = 0;
    while row < count {
        if seeds.peek() == Some(&row) {
            seeds.next();
            row += 1;
            continue;
        }
        let cutoff = leaders.peek().unwrap().1;
        if upper[row] < cutoff {
            row += 1;
            continue;
        }
        let start = row;
        let end = seeds
            .peek()
            .copied()
            .unwrap_or(count)
            .min(start.saturating_add(TILE));
        while row < end && upper[row] >= cutoff {
            row += 1;
        }
        let scores = &mut scratch[..row - start];
        weights.project(x, start, scores)?;
        for (offset, &score) in scores.iter().enumerate() {
            if !score.is_finite() {
                return Err(invalid("nonfinite vocabulary score"));
            }
            retain(&mut leaders, k, Rank(start + offset, score));
        }
        exact_rows += scores.len();
    }
    let ordered = leaders
        .into_sorted_vec()
        .into_iter()
        .map(|r| (r.0, r.1))
        .collect();
    Ok(TopK {
        ordered,
        exact_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Weights;

    // Eight rows near the top straddle a packed tile. Activation packing drops x[1].
    fn head_bytes() -> Vec<u8> {
        const COUNT: u64 = 1030;
        let mut data = b"GGUF".to_vec();
        data.extend(3_u32.to_le_bytes());
        data.extend(1_u64.to_le_bytes());
        data.extend(0_u64.to_le_bytes());
        data.extend(4_u64.to_le_bytes());
        data.extend(b"head");
        data.extend(2_u32.to_le_bytes());
        data.extend(32_u64.to_le_bytes());
        data.extend(COUNT.to_le_bytes());
        data.extend(8_u32.to_le_bytes());
        data.extend(0_u64.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        let tail = [0, 2, 2, 1, 2, -1_i8, 127, 2];
        for row in 0..COUNT as usize {
            let mut codes = [0_u8; 32];
            if row >= COUNT as usize - tail.len() {
                codes[0] = 1;
                codes[1] = tail[row - (COUNT as usize - tail.len())] as u8;
            }
            data.extend(0x3c00_u16.to_le_bytes());
            data.extend(codes);
        }
        data
    }

    #[test]
    fn ordered_cutoff_ties_cross_tiles_and_late_invalid_scales_propagate() {
        let mut bytes = head_bytes();
        let weights = Weights::open(&bytes).unwrap();
        let head = weights.tensor("head").unwrap();
        let mut x = [0.; 32];
        x[0] = 1.;
        x[1] = 0.001;
        let mut native = vec![0.; 1030];
        head.project(&x, 0, &mut native).unwrap();
        let mut ids: Vec<_> = (0..native.len()).collect();
        ids.sort_unstable_by(|&a, &b| native[b].partial_cmp(&native[a]).unwrap().then(a.cmp(&b)));
        assert_eq!(&ids[..5], &[1028, 1023, 1024, 1026, 1029]);
        for k in [1, 2, 3, 4, 5, 7, 129, 1029, 1030] {
            let result = exact_top_k(&head, &x, k).unwrap();
            assert_eq!(result.ordered.len(), k);
            for (&(id, score), &expected) in result.ordered.iter().zip(&ids) {
                assert_eq!(
                    (id, score.to_bits()),
                    (expected, native[expected].to_bits())
                );
            }
        }
        assert!(exact_top_k(&head, &x, 0).is_err());
        assert!(exact_top_k(&head, &x, 1031).is_err());
        let zero = exact_top_k(&head, &[0.; 32], 3).unwrap();
        assert_eq!(zero.exact_rows, 3);
        assert_eq!(zero.ordered, [(0, 0.), (1, 0.), (2, 0.)]);
        let last = bytes.len() - 34;
        bytes[last..last + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let bad = Weights::open(&bytes).unwrap().tensor("head").unwrap();
        assert!(exact_top_k(&bad, &[0.; 32], 3).is_err());
    }
}
