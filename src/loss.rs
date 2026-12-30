//! Enclose a token's temperature-one negative log likelihood under the stored-weight FP32 head.
use crate::{
    format::invalid,
    greedy::gamma,
    weights::{Q8Input, Tensor},
};
use std::{cmp::Reverse, collections::BinaryHeap, io::Result};

const GRID: usize = 1024;
const LAST: usize = 64 * GRID;
const UNIT: u128 = 1 << 63;

/// Model-independent exp grid with outward-rounded integer mass in units of 2^-63.
pub struct LossTable {
    mass: Vec<(u64, u64)>,
    ln2: (f64, f64),
}

#[derive(Debug)]
pub struct TokenLoss {
    pub lower_nats: f64,
    pub upper_nats: f64,
    pub canonical_rows: usize,
    pub target_score: f32,
}

// For 1 <= m <= 2 evaluate ln(m) = 2(t + t^3/3 + ...), t=(m-1)/(m+1).
fn ln_mantissa(m: f64) -> (f64, f64) {
    if m == 1.0 {
        return (0.0, 0.0);
    }
    let zl = ((m - 1.).next_down() / (m + 1.).next_up())
        .next_down()
        .max(0.0);
    let zh = ((m - 1.).next_up() / (m + 1.).next_down()).next_up();
    let (z2l, z2h) = ((zl * zl).next_down().max(0.0), (zh * zh).next_up());
    let (mut pl, mut ph, mut lo, mut hi) = (zl, zh, 0.0, 0.0);
    for i in 0..24 {
        let divisor = f64::from(2 * i + 1);
        lo = (lo + (pl / divisor).next_down()).next_down();
        hi = (hi + (ph / divisor).next_up()).next_up();
        pl = (pl * z2l).next_down().max(0.0);
        ph = (ph * z2h).next_up();
    }
    let tail = ((ph / 49.0).next_up() / (1.0 - z2h).next_down()).next_up();
    (2.0 * lo, 2.0 * (hi + tail).next_up())
}

impl LossTable {
    pub fn new() -> Self {
        // Alternating Taylor sums S5 <= exp(-1/1024) <= S4.
        let g = GRID as u128;
        let den = 120 * g.pow(5);
        let s4 = den - 120 * g.pow(4) + 60 * g.pow(3) - 20 * g.pow(2) + 5 * g;
        let low_step = ((s4 - 1) * UNIT) / den;
        let high_step = (s4 * UNIT).div_ceil(den);
        let mut mass = Vec::with_capacity(LAST + 2);
        mass.push((UNIT as u64, UNIT as u64));
        mass.push((low_step as u64, high_step as u64));
        // A balanced product reaches the tail in logarithmic rounding depth.
        for j in 2..=LAST {
            let (al, ah) = mass[j / 2];
            let (bl, bh) = mass[j.div_ceil(2)];
            let lo = (u128::from(al) * u128::from(bl)) / UNIT;
            let hi = (u128::from(ah) * u128::from(bh)).div_ceil(UNIT);
            mass.push((lo as u64, hi as u64));
        }
        mass.push((0, mass[LAST].1));
        Self {
            mass,
            ln2: ln_mantissa(2.0),
        }
    }

    fn endpoints(&self, center: f64, lo: f64, hi: f64) -> (u64, u64) {
        if center == lo && center == hi {
            return self.mass[0];
        }
        let far = ((center - lo).next_up() * GRID as f64).ceil() as usize;
        let near = ((center - hi).next_down() * GRID as f64).floor() as usize;
        (
            self.mass[far.min(LAST + 1)].0,
            self.mass[near.min(LAST + 1)].1,
        )
    }

    fn log_mass(&self, mass: u128, upper: bool) -> f64 {
        if mass == 0 {
            return f64::NEG_INFINITY;
        }
        let value = if upper {
            (mass as f64).next_up()
        } else {
            (mass as f64).next_down()
        } / UNIT as f64;
        let bits = value.to_bits();
        let m = f64::from_bits((bits & ((1_u64 << 52) - 1)) | (1023_u64 << 52));
        let exponent = (bits >> 52) as i32 - 1023;
        let (lo, hi) = ln_mantissa(m);
        let factor = if upper == (exponent >= 0) {
            self.ln2.1
        } else {
            self.ln2.0
        };
        let power = f64::from(exponent) * factor;
        if upper {
            (power.next_up() + hi).next_up()
        } else {
            (power.next_down() + lo).next_down()
        }
    }

    fn finish(
        &self,
        lo: u128,
        hi: u128,
        center: f64,
        target_score: f32,
        canonical_rows: usize,
    ) -> TokenLoss {
        // Subtract the common offset before adding the small normalizer, especially for tied large scores.
        let offset = center - f64::from(target_score);
        let lower_nats = (self.log_mass(lo, false) + offset.next_down())
            .next_down()
            .max(0.0);
        let upper_nats = (self.log_mass(hi, true) + offset.next_up()).next_up();
        TokenLoss {
            lower_nats,
            upper_nats,
            target_score,
            canonical_rows,
        }
    }

    /// Enclose a loss from already materialized canonical scores, including large common offsets.
    pub fn from_scores(&self, scores: &[f32], target: usize) -> Result<TokenLoss> {
        if target >= scores.len()
            || scores.len() > u32::MAX as usize
            || scores.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("invalid scores for token loss"));
        }
        if scores.len() == 1 {
            return Ok(TokenLoss {
                lower_nats: 0.0,
                upper_nats: 0.0,
                canonical_rows: 1,
                target_score: scores[0],
            });
        }
        let center = f64::from(scores.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let (mut lo, mut hi) = (0, 0);
        for &s in scores {
            let (a, b) = self.endpoints(center, f64::from(s), f64::from(s));
            lo += u128::from(a);
            hi += u128::from(b);
        }
        Ok(self.finish(lo, hi, center, scores[target], scores.len()))
    }

    /// Inspect `refinements` original rows for the partition. The target is always exact.
    pub fn token_loss(
        &self,
        weights: &Tensor<'_>,
        hidden: &[f32],
        target: usize,
        refinements: usize,
    ) -> Result<TokenLoss> {
        self.compute(weights, hidden, target, refinements, None)
    }

    /// Stop when the returned interval reaches a requested width or the refinement budget is spent.
    pub fn token_loss_until(
        &self,
        weights: &Tensor<'_>,
        hidden: &[f32],
        target: usize,
        width_nats: f64,
        max_refinements: usize,
    ) -> Result<TokenLoss> {
        if !width_nats.is_finite() || width_nats <= 0.0 {
            return Err(invalid("invalid target loss width"));
        }
        self.compute(weights, hidden, target, max_refinements, Some(width_nats))
    }

    fn compute(
        &self,
        weights: &Tensor<'_>,
        hidden: &[f32],
        target: usize,
        refinements: usize,
        width_goal: Option<f64>,
    ) -> Result<TokenLoss> {
        let [width, count] = weights.dims() else {
            return Err(invalid("loss requires a matrix"));
        };
        if *width != hidden.len()
            || *count > u32::MAX as usize
            || target >= *count
            || refinements > *count
            || hidden.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("unsupported loss input or refinement count"));
        }
        if *count == 1 || (width_goal.is_none() && refinements == *count) {
            let mut full = vec![0.0; *count];
            weights.project(hidden, 0, &mut full)?;
            return self.from_scores(&full, target);
        }
        if hidden
            .iter()
            .any(|v| v.is_subnormal() || v.abs() > 16_777_216.)
        {
            return Err(invalid("activation exceeds packed loss envelope"));
        }
        let rows = weights.q8_rows()?;
        let first = Q8Input::pack(hidden)?;
        let second = first.pack_residual(hidden)?;
        let terms = width / 32;
        let original = gamma(terms + 9).ok_or_else(|| invalid("loss width exceeds error bound"))?;
        let quant = gamma(terms.div_ceil(8) + 3)
            .ok_or_else(|| invalid("loss width exceeds error bound"))?;
        let mut coefficients = Vec::with_capacity(terms);
        for ((x, y), z) in hidden
            .chunks_exact(32)
            .zip(first.decoded().chunks_exact(32))
            .zip(second.decoded().chunks_exact(32))
        {
            let mut sum = 0.0_f64;
            for ((&a, &b), &c) in x.iter().zip(y).zip(z) {
                let (a, b, c) = (f64::from(a), f64::from(b), f64::from(c));
                let packed = (b.abs() + c.abs()).next_up();
                let magnitude = (a.abs() + packed).next_up();
                // The absolute allowance also covers rounding of both binary64 subtractions.
                let residual =
                    (((a - b) - c).abs() + (8.0 * f64::EPSILON * magnitude).next_up()).next_up();
                let original_error = (original * a.abs()).next_up();
                let packed_error = (quant * packed).next_up();
                sum = (sum + ((residual + original_error).next_up() + packed_error).next_up())
                    .next_up();
            }
            let coefficient = 128.0 * sum;
            let mut f = coefficient as f32;
            if f64::from(f) < coefficient {
                f = f.next_up();
            }
            coefficients.push(f.max(f32::MIN_POSITIVE));
        }
        let mut approx = vec![0.0; *count];
        let mut radii = vec![0.0; *count];
        rows.project_two_bounded(&first, &second, &coefficients, &mut approx, &mut radii)?;
        let floor = (32.0 * *width as f64 + 512.0) * f64::from(f32::MIN_POSITIVE);
        let inflate = (1.0 / (1.0 - quant)).next_up();
        let add = gamma(1).unwrap();
        let range = |i: usize, value: f32| {
            let a = f64::from(value);
            let raw = ((f64::from(radii[i]) + floor).next_up() * inflate).next_up();
            let r = ((raw + (add * a.abs()).next_up()).next_up() + floor).next_up();
            ((a - r).next_down(), (a + r).next_up())
        };
        let center = (0..*count)
            .map(|i| range(i, approx[i]).1)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil();
        let (mut lo, mut hi) = (0_u128, 0_u128);
        let mut selected = BinaryHeap::with_capacity(refinements);
        for (i, &score) in approx.iter().enumerate() {
            let (l, h) = range(i, score);
            let (a, b) = self.endpoints(center, l, h);
            lo += u128::from(a);
            hi += u128::from(b);
            let rank = (b - a, Reverse(i));
            if selected.len() < refinements {
                selected.push(Reverse(rank));
            } else if let Some(mut worst) = selected.peek_mut()
                && rank > worst.0
            {
                *worst = Reverse(rank);
            }
        }
        let mut target_value = [0.0];
        weights.project(hidden, target, &mut target_value)?;
        let mut ranked = selected.into_vec();
        if width_goal.is_some() {
            ranked.sort_unstable();
        }
        let mut ids: Vec<_> = ranked
            .into_iter()
            .map(|Reverse((_, Reverse(i)))| i)
            .collect();
        let mut canonical_rows = 1;
        let batch = if width_goal.is_some() {
            32
        } else {
            ids.len().max(1)
        };
        for group in ids.chunks_mut(batch) {
            if let Some(goal) = width_goal {
                let current = self.finish(lo, hi, center, target_value[0], canonical_rows);
                if (current.upper_nats - current.lower_nats).next_up() <= goal {
                    return Ok(current);
                }
            }
            group.sort_unstable();
            for &i in group.iter() {
                let value = if i == target {
                    target_value[0]
                } else {
                    let mut value = [0.0];
                    weights.project(hidden, i, &mut value)?;
                    canonical_rows += 1;
                    value[0]
                };
                let (l, h) = range(i, approx[i]);
                let old = self.endpoints(center, l, h);
                let exact = self.endpoints(center, f64::from(value), f64::from(value));
                lo = lo - u128::from(old.0) + u128::from(exact.0);
                hi = hi - u128::from(old.1) + u128::from(exact.1);
                approx[i] = value;
            }
        }
        if canonical_rows == *count {
            approx[target] = target_value[0];
            return self.from_scores(&approx, target);
        }
        Ok(self.finish(lo, hi, center, target_value[0], canonical_rows))
    }
}

impl Default for LossTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_and_log_boundaries_remain_outward() {
        let table = LossTable::new();
        assert_eq!(table.mass[0], (UNIT as u64, UNIT as u64));
        assert_eq!(table.mass[LAST], (0, 1));
        for offset in [0.0, 2.0_f32.powi(53), -2.0_f32.powi(100)] {
            let loss = table.from_scores(&[offset, offset], 0).unwrap();
            assert!(
                loss.lower_nats <= std::f64::consts::LN_2
                    && loss.upper_nats >= std::f64::consts::LN_2
            );
            assert!(loss.upper_nats - loss.lower_nats < 1e-12);
        }
        assert!(
            table
                .mass
                .windows(2)
                .all(|w| w[0].0 >= w[1].0 && w[0].1 >= w[1].1)
        );
        assert!(table.mass.iter().all(|&(lo, hi)| lo <= hi));
        assert_eq!(
            table.endpoints(1000.0, -1000.0, -1000.0),
            table.mass[LAST + 1]
        );
        for n in [
            1_u128,
            7,
            UNIT - 1,
            UNIT,
            UNIT + 1,
            15 * UNIT,
            u32::MAX as u128 * UNIT,
        ] {
            let expected = ((n as f64) / UNIT as f64).ln();
            assert!(table.log_mass(n, false) <= expected && expected <= table.log_mass(n, true));
        }
        assert_eq!(table.log_mass(0, false), f64::NEG_INFINITY);
        assert!(table.ln2.0 <= std::f64::consts::LN_2 && table.ln2.1 >= std::f64::consts::LN_2);
    }
}
