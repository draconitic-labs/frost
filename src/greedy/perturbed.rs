//! Finite, full-vocabulary Gumbel-max with the canonical FP32 logits as utilities.
use super::{TILE, exact_greedy, invalid, matrix_rows, scan_q8};
use crate::weights::Tensor;
use std::io::Result;

/// Philox4x32-10 from Salmon et al. (Random123). Each invocation supplies two 64-bit words.
fn philox(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p = u64::from(c[0]) * 0xd251_1f53;
        let q = u64::from(c[2]) * 0xcd9e_8d57;
        c = [
            (q >> 32) as u32 ^ c[1] ^ k[0],
            q as u32,
            (p >> 32) as u32 ^ c[3] ^ k[1],
            p as u32,
        ];
        k[0] = k[0].wrapping_add(0x9e37_79b9);
        k[1] = k[1].wrapping_add(0xbb67_ae85);
    }
    c
}

fn gumbel(lo: u32, hi: u32) -> f64 {
    let word = u64::from(lo) | (u64::from(hi) << 32);
    // All 2^52 midpoints are exactly representable and strictly between 0 and 1.
    let u = ((word >> 12) as f64 + 0.5) * (1. / (1u64 << 52) as f64);
    -(-u.ln()).ln()
}

#[derive(Clone, Copy, Debug)]
pub struct GumbelDraw {
    seed: u64,
    draw: u64,
    temperature: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct GumbelChoice {
    pub row: usize,
    /// Unperturbed canonical FP32 logit of the winning row.
    pub score: f32,
    /// Finite FP64 comparison value. T > 1 uses logit/T + noise; otherwise logit + T*noise.
    pub perturbed: f64,
    pub exact_rows: usize,
}
impl GumbelChoice {
    fn empty() -> Self {
        Self {
            row: 0,
            score: f32::NEG_INFINITY,
            perturbed: f64::NEG_INFINITY,
            exact_rows: 0,
        }
    }
    fn consider(&mut self, row: usize, score: f32, key: f64) -> Result<()> {
        if !score.is_finite() {
            return Err(invalid("nonfinite vocabulary score"));
        }
        if key > self.perturbed || (key == self.perturbed && row < self.row) {
            self.row = row;
            self.score = score;
            self.perturbed = key;
        }
        self.exact_rows += 1;
        Ok(())
    }
}

impl GumbelDraw {
    pub fn new(seed: u64, draw: u64, temperature: f64) -> Result<Self> {
        if !temperature.is_finite() || temperature < 0. {
            return Err(invalid("expected finite nonnegative Gumbel temperature"));
        }
        Ok(Self {
            seed,
            draw,
            temperature,
        })
    }

    /// Absolute row 2j uses words 0/1, and row 2j+1 uses 2/3, from counter [j_lo,j_hi,draw_lo,draw_hi].
    pub(crate) fn noise(&self, start: usize, out: &mut [f64]) {
        debug_assert!(start.is_multiple_of(2));
        let key = [self.seed as u32, (self.seed >> 32) as u32];
        for (offset, dst) in out.chunks_mut(2).enumerate() {
            let group = (start / 2 + offset) as u64;
            let w = philox(
                [
                    group as u32,
                    (group >> 32) as u32,
                    self.draw as u32,
                    (self.draw >> 32) as u32,
                ],
                key,
            );
            dst[0] = gumbel(w[0], w[1]);
            if dst.len() == 2 {
                dst[1] = gumbel(w[2], w[3]);
            }
        }
    }

    pub(crate) fn temperature(&self) -> f64 {
        self.temperature
    }

    pub(crate) fn key(&self, score: f64, noise: f64) -> f64 {
        if self.temperature <= 1. {
            score + self.temperature * noise
        } else {
            score / self.temperature + noise
        }
    }

    fn consume(
        &self,
        start: usize,
        scores: &[f32],
        noise: &mut [f64; TILE],
        best: &mut GumbelChoice,
    ) -> Result<()> {
        if self.temperature == 0. {
            for (i, &score) in scores.iter().enumerate() {
                best.consider(start + i, score, f64::from(score))?;
            }
            return Ok(());
        }
        self.noise(start, &mut noise[..scores.len()]);
        for (i, &score) in scores.iter().enumerate() {
            best.consider(start + i, score, self.key(f64::from(score), noise[i]))?;
        }
        Ok(())
    }

    /// Exhaustively evaluate the sampling decision on a supplied canonical distribution.
    pub fn from_scores(&self, scores: &[f32]) -> Result<GumbelChoice> {
        if scores.is_empty() {
            return Err(invalid("empty Gumbel vocabulary"));
        }
        let mut noise = [0.; TILE];
        let mut best = GumbelChoice::empty();
        for (i, chunk) in scores.chunks(TILE).enumerate() {
            self.consume(i * TILE, chunk, &mut noise, &mut best)?;
        }
        Ok(best)
    }

    /// Exactly reproduce full Tensor::project followed by this draw's finite comparison rule.
    pub fn project(&self, weights: &Tensor<'_>, x: &[f32]) -> Result<GumbelChoice> {
        let n = matrix_rows(weights, x)?;
        if self.temperature == 0. {
            let g = exact_greedy(weights, x)?;
            return Ok(GumbelChoice {
                row: g.row,
                score: g.score,
                perturbed: f64::from(g.score),
                exact_rows: g.exact_rows,
            });
        }
        let mut best = GumbelChoice::empty();
        let mut noise = [0.; TILE];
        let mut one = [0.];
        let screened = scan_q8(weights, x, |start, scores, radii, bound| {
            self.noise(start, &mut noise[..scores.len()]);
            let approx = |i: usize| self.key(f64::from(scores[i]), noise[i]);
            let anchor =
                (1..scores.len()).fold(0, |a, i| if approx(i) > approx(a) { i } else { a });
            let use_anchor = approx(anchor) > best.perturbed;
            let refine = |best: &mut GumbelChoice, i: usize, one: &mut [f32; 1]| {
                weights.project(x, start + i, one)?;
                best.consider(start + i, one[0], self.key(f64::from(one[0]), noise[i]))
            };
            if use_anchor {
                refine(&mut best, anchor, &mut one)?;
            }
            for i in 0..scores.len() {
                // For fixed finite noise this binary64 key is monotone in the canonical logit.
                // Equality can still select an earlier row, so only strictly lower endpoints prune.
                if !(use_anchor && i == anchor)
                    && self.key(bound.upper(scores[i], radii[i]), noise[i]) >= best.perturbed
                {
                    refine(&mut best, i, &mut one)?;
                }
            }
            Ok(())
        })?;
        if screened {
            return Ok(best);
        }
        let mut vals = [0.; TILE];
        let mut best = GumbelChoice::empty();
        for start in (0..n).step_by(TILE) {
            let out = &mut vals[..TILE.min(n - start)];
            weights.project(x, start, out)?;
            self.consume(start, out, &mut noise, &mut best)?;
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Weights;

    #[test]
    fn random123_known_answers_and_open_endpoints() {
        for (input, key, expected) in [
            (
                [0; 4],
                [0; 2],
                [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8],
            ),
            (
                [u32::MAX; 4],
                [u32::MAX; 2],
                [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
            ),
            (
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0],
                [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
            ),
        ] {
            assert_eq!(philox(input, key), expected);
        }
        assert!(gumbel(0, 0).is_finite());
        assert!(gumbel(u32::MAX, u32::MAX).is_finite());
    }

    fn fixture(n: usize, f32_weights: bool) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.push(b'w');
        b.extend(2u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend((n as u64).to_le_bytes());
        b.extend((if f32_weights { 0u32 } else { 8 }).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        for row in 0..n {
            if !f32_weights {
                b.extend(0x3c00u16.to_le_bytes());
            }
            for i in 0..32 {
                let w = ((row * 67 + i * 11) % 256) as u8;
                if f32_weights {
                    b.extend(f32::from(w as i8).to_le_bytes());
                } else {
                    b.push(w);
                }
            }
        }
        b
    }
    #[test]
    fn complete_ranges_tie_order_extremes_and_fallback() {
        let n = 2 * TILE + 3;
        for f32_weights in [false, true] {
            let file = fixture(n, f32_weights);
            let dir = Weights::open(&file).unwrap();
            let w = dir.tensor("w").unwrap();
            for x in [
                [0.; 32],
                [f32::from_bits(1); 32],
                [1e25; 32],
                std::array::from_fn(|i| (i as f32 - 18.) / 97.),
            ] {
                let mut full = vec![0.; n];
                w.project(&x, 0, &mut full).unwrap();
                for t in [0., f64::from_bits(1), 0.77, 1., 3., f64::MAX] {
                    let d = GumbelDraw::new(123, 1 << 44, t).unwrap();
                    let a = d.project(&w, &x).unwrap();
                    let e = d.from_scores(&full).unwrap();
                    assert_eq!(
                        (a.row, a.score.to_bits(), a.perturbed.to_bits()),
                        (e.row, e.score.to_bits(), e.perturbed.to_bits())
                    );
                    assert!(a.perturbed.is_finite());
                }
            }
        }
        assert_eq!(
            GumbelDraw::new(6, 8, f64::from_bits(1))
                .unwrap()
                .from_scores(&[1., 1., 0.])
                .unwrap()
                .row,
            0
        );
        let signed_zero = GumbelDraw::new(0, 0, 0.)
            .unwrap()
            .from_scores(&[-0., 0.])
            .unwrap();
        assert_eq!(
            (
                signed_zero.row,
                signed_zero.score.to_bits(),
                signed_zero.perturbed.to_bits()
            ),
            (0, (-0f32).to_bits(), (-0f64).to_bits())
        );
        for t in [-1., f64::NAN, f64::INFINITY] {
            assert!(GumbelDraw::new(1, 2, t).is_err());
        }
        let d = GumbelDraw::new(0, 0, 1.).unwrap();
        assert!(d.from_scores(&[]).is_err());
        assert!(d.from_scores(&[f32::NAN]).is_err());
    }
}
