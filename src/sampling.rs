//! Top-k samples addressed by the request seed and number of consumed tokens.
pub mod processed;
pub use processed::{Processors, Sample};

use crate::format::invalid;
use std::cmp::Ordering;
use std::io::Result;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopKPolicy {
    k: u32,
    temperature: f64,
    seed: u64,
}

fn draw_word(seed: u64, position: u64) -> u64 {
    let mut z = seed.wrapping_add(position.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl TopKPolicy {
    pub fn new(k: usize, temperature: f64, seed: u64) -> Result<Self> {
        let k = u32::try_from(k).map_err(|_| invalid("top-k exceeds token range"))?;
        if k == 0 || !temperature.is_finite() || temperature < 0.0 {
            return Err(invalid(
                "expected positive k and finite nonnegative temperature",
            ));
        }
        Ok(Self {
            k,
            temperature: temperature.max(0.0),
            seed,
        })
    }

    pub fn k(self) -> usize {
        self.k as usize
    }
    pub fn temperature(self) -> f64 {
        self.temperature
    }
    pub fn seed(self) -> u64 {
        self.seed
    }

    /// Check the requested k against this vocabulary before reserving space.
    /// A valid zero-temperature policy needs only the winning token.
    pub fn count(self, vocabulary: usize) -> Result<usize> {
        if self.k() > vocabulary || vocabulary > u32::MAX as usize {
            return Err(invalid("top-k and vocabulary extent disagree"));
        }
        Ok(if self.temperature == 0.0 { 1 } else { self.k() })
    }

    /// Sample a fully materialized distribution. Equal scores enter the top-k in ascending ID order.
    pub fn select_logits(self, logits: &[f32], position: u64) -> Result<u32> {
        let count = self.count(logits.len())?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite sampling logit"));
        }
        if count == 1 {
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            return Ok(best as u32);
        }
        let mut rows: Vec<_> = logits.iter().copied().enumerate().collect();
        let order = |a: &(usize, f32), b: &(usize, f32)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        };
        if count < rows.len() {
            rows.select_nth_unstable_by(count - 1, order);
            rows.truncate(count);
        }
        rows.sort_unstable_by(order);
        Ok(self.select_ranked(&rows, position))
    }

    /// The producer has already checked the vocabulary and supplied exactly count() ordered finite rows.
    pub(crate) fn select_ranked(self, rows: &[(usize, f32)], position: u64) -> u32 {
        let (first, highest) = rows[0];
        if rows.len() == 1 {
            return first as u32;
        }
        let mass: Vec<f64> = rows
            .iter()
            .map(|r| ((f64::from(r.1) - f64::from(highest)) / self.temperature).exp())
            .collect();
        let uniform =
            ((draw_word(self.seed, position) >> 11) as f64) * (1.0 / (1_u64 << 53) as f64);
        let threshold = uniform * mass.iter().sum::<f64>();
        let mut cumulative = 0.0;
        let mut last_positive = first;
        for (&(id, _), mass) in rows.iter().zip(mass) {
            if mass > 0.0 {
                last_positive = id;
                cumulative += mass;
                if threshold < cumulative {
                    break;
                }
            }
        }
        last_positive as u32
    }

    /// Sample canonical ranked rows returned by an external head. A zero temperature needs only the winner.
    pub fn select_ordered(
        self,
        vocabulary: usize,
        rows: &[(usize, f32)],
        position: u64,
    ) -> Result<u32> {
        self.check_ordered(vocabulary, rows)?;
        Ok(self.select_ranked(rows, position))
    }

    pub(crate) fn check_ordered(self, vocabulary: usize, rows: &[(usize, f32)]) -> Result<()> {
        if rows.len() != self.count(vocabulary)? {
            return Err(invalid("wrong ranked sampling extent"));
        }
        let mut seen = std::collections::HashSet::with_capacity(rows.len());
        for (i, &(id, score)) in rows.iter().enumerate() {
            if id >= vocabulary || !score.is_finite() || !seen.insert(id) {
                return Err(invalid("invalid or duplicate ranked token"));
            }
            if i != 0 {
                let (previous, value) = rows[i - 1];
                if score > value || (score == value && id < previous) {
                    return Err(invalid("sample rows are out of canonical order"));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positional_draw_matches_splitmix64_and_survives_reordering() {
        assert_eq!(draw_word(0, 3), 0x06c4_5d18_8009_454f);
        assert_eq!(draw_word(0, 1), 0xe220_a839_7b1d_cdaf);
        assert_eq!(draw_word(0, 2), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(draw_word(u64::MAX, 0), 0xb4d0_55fc_f2cb_bd7b);
    }

    #[test]
    fn finite_scores_ties_and_extreme_temperatures() {
        let scores = [-0.0, 0.0, 0.0, -1.0];
        for p in 1..50 {
            let equal = TopKPolicy::new(2, f64::MAX, 0).unwrap();
            let expected = u32::from(draw_word(0, p) >> 63 != 0);
            assert_eq!(equal.select_logits(&scores, p).unwrap(), expected);
            assert_eq!(
                TopKPolicy::new(3, -0.0, 7)
                    .unwrap()
                    .select_logits(&scores, p)
                    .unwrap(),
                0
            );
            let cold = TopKPolicy::new(3, f64::MIN_POSITIVE, 2).unwrap();
            assert_eq!(
                cold.select_logits(&[-f32::MAX, f32::MAX, 0.0], p).unwrap(),
                1
            );
        }
        let p = TopKPolicy::new(2, 1.0, 7).unwrap();
        assert!(p.select_logits(&[1.0], 0).is_err());
        assert!(p.select_logits(&[1.0, 0.0, f32::NAN], 0).is_err());
        assert!(TopKPolicy::new(0, 1.0, 0).is_err());
        for t in [-1.0, f64::INFINITY, f64::NAN] {
            assert!(TopKPolicy::new(1, t, 0).is_err());
        }
    }

    #[test]
    fn external_rows_obey_canonical_order_and_token_extent() {
        let p = TopKPolicy::new(2, 1.0, 42).unwrap();
        for pos in 1..9 {
            assert_eq!(
                p.select_ordered(3, &[(1, -0.0), (2, 0.0)], pos).unwrap(),
                p.select_logits(&[-1.0, -0.0, 0.0], pos).unwrap()
            );
        }
        for bad in [
            vec![(2, 0.0), (1, -0.0)],
            vec![(1, 2.0), (1, 1.0)],
            vec![(0, 0.0), (1, 1.0)],
            vec![(0, 1.0), (3, 0.0)],
            vec![(0, 1.0), (1, f32::NAN)],
            vec![],
        ] {
            assert!(p.select_ordered(3, &bad, 1).is_err());
        }
    }
}
