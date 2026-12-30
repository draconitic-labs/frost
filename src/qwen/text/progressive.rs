//! Optional CPU six-bit view of an immutable Q8_0 output matrix. Its owner
//! retains the source tensor for exact rescoring. No second full head or
//! device allocation is required.
use super::{HIDDEN, Tensor, TextModel, invalid};
use crate::greedy::{GumbelDraw, gamma};
use half::f16;
use rayon::prelude::*;
use std::{
    cell::Cell,
    io::{Error, Result},
};

const BLOCKS: usize = HIDDEN / 32;
const DIRECT: usize = BLOCKS * 34;
const HIGH: usize = BLOCKS * 26;
const MAX_BYTES: usize = 416 << 20;

/// Host payload and logical weight reads for native full-support draws only.
/// Build reads are reported separately from projection traffic.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct ProgressiveHeadStats {
    pub allocated_bytes: usize,
    pub source_build_bytes: u64,
    pub projected_weight_bytes: u64,
    pub screens: u64,
    pub survivors: u64,
    pub refined_rows: u64,
    pub rescans: u64,
    pub skips: u64,
}

pub(super) struct Head<'a> {
    output: Tensor<'a>,
    high: Box<[u8]>,
    scales: [f32; BLOCKS],
    stats: Cell<ProgressiveHeadStats>,
}

impl TextModel<'_> {
    /// Persistent host bytes required by enable_progressive_head, before allocation.
    pub fn progressive_head_bytes(&self) -> Result<usize> {
        if !self.native() {
            return Err(invalid("progressive head requires native Qwen4"));
        }
        Head::bytes(&self.output)
    }

    /// Build the optional screen once. Other sampling policies, explicit
    /// scores, checkpoints and the original mapped tensor are unaffected.
    pub fn enable_progressive_head(&mut self) -> Result<usize> {
        let bytes = self.progressive_head_bytes()?;
        if self.progressive.is_none() {
            self.progressive = Some(Box::new(Head::build(self.output)?));
        }
        Ok(bytes)
    }

    pub fn progressive_head_stats(&self) -> Option<ProgressiveHeadStats> {
        self.progressive.as_ref().map(|h| h.stats.get())
    }
}

impl<'a> Head<'a> {
    fn bytes(output: &Tensor<'_>) -> Result<usize> {
        if output.device().is_some() || !matches!(output.dims(), [HIDDEN, _]) {
            return Err(invalid(
                "progressive head requires a CPU Q8_0 output matrix",
            ));
        }
        output
            .q8_rows()?
            .len()
            .checked_mul(HIGH)
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .filter(|&bytes| bytes <= MAX_BYTES)
            .ok_or_else(|| invalid("progressive head exceeds cache limit"))
    }

    fn build(output: Tensor<'a>) -> Result<Self> {
        let allocated_bytes = Self::bytes(&output)?;
        let source = output.q8_rows()?.stored_bytes();
        let mut scales = [0f32; BLOCKS];
        let mut high = Vec::new();
        high.try_reserve_exact(allocated_bytes - size_of::<Self>())
            .map_err(Error::other)?;
        for (i, b) in source.chunks_exact(34).enumerate() {
            let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
            if !d.is_finite() {
                return Err(invalid("nonfinite Q8_0 head scale"));
            }
            scales[i % BLOCKS] = scales[i % BLOCKS].max(d.abs());
            high.extend_from_slice(&b[..2]);
            // Three groups of eight high codes carry the last eight codes
            // in their vacant bit pairs. Preserve the signed scale verbatim.
            for group in 0..3 {
                for j in 0..8 {
                    high.push((b[2 + group * 8 + j] & 0xfc) | ((b[26 + j] >> (6 - 2 * group)) & 3));
                }
            }
        }
        Ok(Self {
            output,
            high: high.into_boxed_slice(),
            scales,
            stats: Cell::new(ProgressiveHeadStats {
                allocated_bytes,
                source_build_bytes: source.len() as u64,
                ..Default::default()
            }),
        })
    }

    // Scheduling only. Price the second accumulator chain at 1/16 of a row,
    // 32 bytes of control traffic, and a double-cost unaligned finalist read.
    // Use the GGUF reduction depth for the initial Gumbel width estimate.
    fn cap(&self, x: &[f32], temperature: f64) -> Option<usize> {
        if temperature <= 0.
            || x.len() != HIDDEN
            || x.iter()
                .any(|v| !v.is_finite() || v.is_subnormal() || v.abs() > 16_777_216.)
        {
            return None;
        }
        let rows = self.high.len() / HIGH;
        let cap = (DIRECT - HIGH - 32 - DIRECT / 16) * rows / (2 * (DIRECT + 128));
        let envelope = self
            .scales
            .iter()
            .zip(x.chunks_exact(32))
            .map(|(&scale, block)| {
                f64::from(scale) * block.iter().map(|v| f64::from(v.abs())).sum::<f64>()
            })
            .sum::<f64>();
        let width = (3. + 256. * gamma(BLOCKS + 9)?) * envelope;
        ((width / temperature).exp() < cap as f64).then_some(cap)
    }

    /// Only strict losers may be omitted. None requests the ordinary full
    /// GGUF projection and the same position-addressed finite draw.
    pub(super) fn screen(&self, x: &[f32], draw: GumbelDraw) -> Result<Option<u32>> {
        let mut stats = self.stats.get();
        let Some(cap) = self.cap(x, draw.temperature()) else {
            stats.skips += 1;
            stats.projected_weight_bytes += stats.source_build_bytes;
            self.stats.set(stats);
            return Ok(None);
        };
        let mut noise = vec![0.; self.high.len() / HIGH];
        draw.noise(0, &mut noise);
        let bounds: Vec<_> = self
            .high
            .par_chunks_exact(HIGH)
            .zip(&noise)
            .map(|(row, &g)| {
                let (l, u) = interval(row, x);
                (draw.key(f64::from(l), g), draw.key(f64::from(u), g))
            })
            .collect();
        stats.screens += 1;
        stats.projected_weight_bytes += self.high.len() as u64;
        let floor = bounds.iter().map(|b| b.0).fold(f64::NEG_INFINITY, f64::max);
        let count = bounds.iter().filter(|b| b.1 >= floor).count();
        stats.survivors += count as u64;
        if !(1..=cap).contains(&count) {
            stats.rescans += 1;
            stats.projected_weight_bytes += stats.source_build_bytes;
            self.stats.set(stats);
            return Ok(None);
        }
        let mut best = f64::NEG_INFINITY;
        let mut winner = None;
        // Original ID order makes the first equal key the canonical winner.
        for (id, (_, upper)) in bounds.into_iter().enumerate() {
            if upper < floor {
                continue;
            }
            let mut score = [0.];
            self.output.project(x, id, &mut score)?;
            let key = draw.key(f64::from(score[0]), noise[id]);
            if key > best {
                best = key;
                winner = Some(id as u32);
            }
        }
        stats.refined_rows += count as u64;
        stats.projected_weight_bytes += (DIRECT * count) as u64;
        self.stats.set(stats);
        Ok(winner)
    }
}

// GGUF's scalar, AVX2 and CUDA reductions first join lanes at offsets
// 8 and 16, then add eight lanes in order. The compact Q8 tree differs.
fn reduce(s: [f32; 32]) -> f32 {
    (0..8)
        .map(|i| (s[i] + s[i + 8]) + (s[i + 16] + s[i + 24]))
        .sum()
}

fn interval(high: &[u8], x: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
    {
        // The same finite program, with native FMA instead of calls to fmaf.
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn native(high: &[u8], x: &[f32]) -> (f32, f32) {
            endpoints(high, x)
        }
        return unsafe { native(high, x) };
    }
    endpoints(high, x)
}

// The signed code lies in [q,q+3]. Swapping endpoints for a negative
// scale XOR negative input makes every rounded FMA monotone. Maximal
// finite half scale, 128, 2^24 and HIDDEN bound all sums below overflow.
#[inline(always)]
fn endpoints(high: &[u8], x: &[f32]) -> (f32, f32) {
    let mut lo = [0f32; 32];
    let mut hi = [0f32; 32];
    for (b, block) in high.chunks_exact(26).zip(x.chunks_exact(32)) {
        let scale = f16::from_le_bytes([b[0], b[1]]).to_f32();
        const LOW: u64 = 0x0303_0303_0303_0303;
        let a = u64::from_le_bytes(b[2..10].try_into().unwrap());
        let m = u64::from_le_bytes(b[10..18].try_into().unwrap());
        let c = u64::from_le_bytes(b[18..26].try_into().unwrap());
        let d = ((a & LOW) << 6) | ((m & LOW) << 4) | ((c & LOW) << 2);
        for (i, word) in [a, m, c, d].into_iter().enumerate() {
            for (j, v) in word.to_le_bytes().into_iter().enumerate() {
                let k = 8 * i + j;
                let q = (v & 0xfc) as i8;
                let (l, u) = if (scale < 0.) != (block[k] < 0.) {
                    (q + 3, q)
                } else {
                    (q, q + 3)
                };
                lo[k] = (scale * f32::from(l)).mul_add(block[k], lo[k]);
                hi[k] = (scale * f32::from(u)).mul_add(block[k], hi[k]);
            }
        }
    }
    (reduce(lo), reduce(hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Weights;

    fn file(rows: usize, mut block: impl FnMut(usize, usize) -> (f16, [u8; 32])) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        for v in [1u64, 0, 1] {
            b.extend(v.to_le_bytes());
        }
        b.push(b'w');
        b.extend(2u32.to_le_bytes());
        b.extend((HIDDEN as u64).to_le_bytes());
        b.extend((rows as u64).to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        for r in 0..rows {
            for i in 0..BLOCKS {
                let (s, codes) = block(r, i);
                b.extend(s.to_le_bytes());
                b.extend(codes);
            }
        }
        b
    }

    fn head(b: &[u8]) -> Result<Head<'_>> {
        Head::build(Weights::open(b)?.tensor("w")?)
    }

    #[test]
    fn endpoints_match_original_signed_scaled_reduction() -> Result<()> {
        let x: [f32; HIDDEN] = std::array::from_fn(|i| ((i * 7 % 19) as f32 - 9.) / 23.);
        let bytes = file(96, |r, i| {
            let s = f16::from_bits(
                [1, 0x8001, 0, 0x8000, 0x7bff, 0xfbff, 0x3ab2, 0xbdda][(i + r / 3) % 8],
            );
            let q = std::array::from_fn(|j| {
                let v = (r / 3 + 17 * i + 31 * j) as u8;
                if r % 3 == 2 {
                    return v;
                }
                let swap = s.is_sign_negative() != x[32 * i + j].is_sign_negative();
                (v & 0xfc) | if (r % 3 == 0) == swap { 3 } else { 0 }
            });
            (s, q)
        });
        let h = head(&bytes)?;
        let mut direct = [0.; 96];
        h.output.project(&x, 0, &mut direct)?;
        for (triple, scores) in h.high.chunks_exact(3 * HIGH).zip(direct.chunks_exact(3)) {
            assert_eq!(&triple[..HIGH], &triple[HIGH..2 * HIGH]);
            assert_eq!(&triple[..HIGH], &triple[2 * HIGH..]);
            let (lo, hi) = interval(&triple[..HIGH], &x);
            assert_eq!((lo, hi), endpoints(&triple[..HIGH], &x));
            assert_eq!(lo.to_bits(), scores[0].to_bits());
            assert_eq!(hi.to_bits(), scores[1].to_bits());
            assert!(lo <= scores[2] && scores[2] <= hi);
        }
        // A warp-style 16,8,4,2,1 reduction would lose the final unit.
        let mut lanes = [0.; 32];
        lanes[0] = 16_777_216.;
        lanes[8] = -16_777_216.;
        lanes[16] = 1.;
        assert_eq!(reduce(lanes), 1.);
        Ok(())
    }

    #[test]
    fn screens_match_direct_by_position_and_account_for_both_passes() -> Result<()> {
        const N: usize = 259;
        let bytes = file(N, |r, i| {
            let scale = f16::from_f32(if (r + i) % 2 == 0 {
                1. / 128.
            } else {
                -1. / 128.
            });
            (
                scale,
                std::array::from_fn(|j| (r * 37 + i * 73 + j * 29) as u8),
            )
        });
        let h = head(&bytes)?;
        let x: [f32; HIDDEN] = std::array::from_fn(|i| ((i * 17 % 23) as f32 - 11.) / 1000.);
        let mut direct = [0.; N];
        h.output.project(&x, 0, &mut direct)?;
        for pos in [1, 2, 1 << 43, u64::MAX] {
            for t in [0.77, 1., 3., f64::MAX] {
                let draw = GumbelDraw::new(11, pos, t)?;
                assert_eq!(
                    h.screen(&x, draw)?,
                    Some(draw.from_scores(&direct)?.row as u32)
                );
            }
        }
        let s = h.stats.get();
        assert_eq!(s.allocated_bytes, N * HIGH + size_of::<Head>());
        assert_eq!(s.source_build_bytes, (N * DIRECT) as u64);
        assert_eq!((s.screens, s.skips, s.rescans), (16, 0, 0));
        assert_eq!(
            s.projected_weight_bytes,
            s.screens * (N * HIGH) as u64 + s.refined_rows * DIRECT as u64
        );
        assert!(s.projected_weight_bytes < s.screens * s.source_build_bytes);
        let cold = GumbelDraw::new(11, 0, f64::MIN_POSITIVE)?;
        for input in [
            &x,
            &[f32::from_bits(1); HIDDEN],
            &[f32::MAX; HIDDEN],
            &[f32::NAN; HIDDEN],
        ] {
            assert_eq!(h.screen(input, cold)?, None);
        }
        assert_eq!(h.stats.get().skips, 4);
        assert!(head(&file(1, |_, _| (f16::NAN, [0; 32]))).is_err());
        Ok(())
    }

    #[test]
    fn tiny_positive_temperature_keeps_the_first_original_id_on_a_tie() -> Result<()> {
        const N: usize = 259;
        let bytes = file(N, |_, _| (f16::ZERO, [0; 32]));
        let h = head(&bytes)?;
        let mut noise = [0.; N];
        // Multiplying finite noise by one subnormal unit produces actual
        // equal perturbed keys. Find a tie which still admits refinement.
        for seed in 0..64 {
            let draw = GumbelDraw::new(seed, 7, f64::from_bits(1))?;
            draw.noise(0, &mut noise);
            let full = draw.from_scores(&[0.; N])?;
            let ties: Vec<_> = noise
                .iter()
                .enumerate()
                .filter(|(_, g)| draw.key(0., **g) == full.perturbed)
                .map(|(i, _)| i)
                .collect();
            if (2..=8).contains(&ties.len()) {
                assert_eq!(full.row, ties[0]);
                assert_eq!(h.screen(&[1.; HIDDEN], draw)?, Some(ties[0] as u32));
                assert_eq!(h.stats.get().refined_rows, ties.len() as u64);
                return Ok(());
            }
        }
        panic!("fixture must include an exact tie");
    }

    #[test]
    fn overlapping_perturbed_keys_trigger_full_rescan() -> Result<()> {
        let draw = GumbelDraw::new(12, 33, 1.)?;
        let mut noise = [0.; 257];
        draw.noise(0, &mut noise);
        let bytes = file(noise.len(), |r, _| {
            (f16::from_f64(-noise[r] / 126.), [126; 32])
        });
        let h = head(&bytes)?;
        let mut x = [0.; HIDDEN];
        x[0] = 1.;
        assert_eq!(h.screen(&x, draw)?, None);
        let s = h.stats.get();
        assert_eq!(
            (s.screens, s.skips, s.rescans, s.refined_rows),
            (1, 0, 1, 0)
        );
        assert_eq!(
            s.projected_weight_bytes,
            ((HIGH + DIRECT) * noise.len()) as u64
        );
        Ok(())
    }
}
