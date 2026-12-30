//! The compact format uses one tensor multiplier and 9 bytes per 16 body weights.
//! The head separates the high six bits of each signed code from its low two.
use crate::engine::Result;
use half::{bf16, f16};
use rayon::prelude::*;

pub(crate) const FP4: u32 = 32;
pub(crate) const Q8: u32 = 33;
const DIGIT: [f32; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];

fn e4m3(code: u8) -> f32 {
    if code < 8 {
        return code as f32 / 512.;
    }
    f32::from_bits(((code as u32) + (120 << 3)) << 20)
}

fn scale_code(x: f32) -> u8 {
    if x < 1. / 64. {
        return (x * 512.).round_ties_even() as u8;
    }
    let bits = x.to_bits();
    (((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - (120 << 3)).min(126) as u8
}

pub(crate) fn round_e4m3(x: f32) -> f32 {
    e4m3(scale_code(x.abs())).copysign(x)
}

fn digit(x: f32) -> u8 {
    let a = x.abs();
    let code = if a < 2. {
        (a * 2.).round_ties_even() as u8
    } else if a < 4. {
        2 + a.round_ties_even() as u8
    } else if a <= 5. {
        6
    } else {
        7
    };
    code | (u8::from(x < 0.) << 3)
}
fn source(b: &[u8]) -> f32 {
    bf16::from_le_bytes([b[0], b[1]]).to_f32()
}
pub(super) fn encode(data: &[u8], cols: usize, head: bool) -> Result<(Vec<u8>, f32)> {
    if !cols.is_multiple_of(32) {
        return Err("compact matrices require multiples of 32 columns".into());
    }
    let max = data
        .par_chunks(1 << 20)
        .map(|b| {
            b.chunks_exact(2)
                .map(|p| u16::from_le_bytes([p[0], p[1]]) & 0x7fff)
                .max()
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0);
    let max = bf16::from_bits(max).to_f32();
    if !max.is_finite() || (head && max > 65504. * 127.) {
        return Err("weight outside compact range".into());
    }
    let tensor = if head || max == 0. {
        1.
    } else {
        (max / (6. * 448.)).max(f32::MIN_POSITIVE)
    };
    let stride = if head { cols / 32 * 34 } else { cols / 16 * 9 };
    let mut out = vec![0; data.len() / (2 * cols) * stride];
    out.par_chunks_mut(stride)
        .zip(data.par_chunks(2 * cols))
        .for_each(|(dst, row)| {
            if head {
                let (high, low) = dst.split_at_mut(cols / 32 * 26);
                for ((b, h), l) in row
                    .chunks_exact(64)
                    .zip(high.chunks_exact_mut(26))
                    .zip(low.chunks_exact_mut(8))
                {
                    let xs: [f32; 32] = std::array::from_fn(|i| source(&b[2 * i..]));
                    let max = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
                    let scale = f16::from_f32(max / 127.);
                    h[..2].copy_from_slice(&scale.to_le_bytes());
                    if scale.to_f32() == 0. {
                        continue;
                    }
                    for (j, x) in xs.chunks_exact(4).enumerate() {
                        let mut top = 0u32;
                        for (k, v) in x.iter().enumerate() {
                            let q = (v / scale.to_f32()).round_ties_even().clamp(-127., 127.) as i8
                                as u8;
                            top |= ((q >> 2) as u32) << (6 * k);
                            l[j] |= (q & 3) << (2 * k);
                        }
                        h[2 + 3 * j..5 + 3 * j].copy_from_slice(&top.to_le_bytes()[..3]);
                    }
                }
            } else {
                for (b, d) in row.chunks_exact(32).zip(dst.chunks_exact_mut(9)) {
                    let xs: [f32; 16] = std::array::from_fn(|i| source(&b[2 * i..]));
                    let max = xs.iter().fold(0f32, |a, v| a.max(v.abs()));
                    if max == 0. {
                        continue;
                    }
                    d[0] = scale_code((max / tensor) / 6.).max(1);
                    let scale = e4m3(d[0]) * tensor;
                    for j in 0..8 {
                        d[1 + j] = digit(xs[j] / scale) | (digit(xs[j + 8] / scale) << 4);
                    }
                }
            }
        });
    Ok((out, tensor))
}

pub(crate) fn decode(row: &[u8], kind: u32, tensor: f32, dst: &mut [f32]) {
    if kind == Q8 {
        let (high, low) = row.split_at(dst.len() / 32 * 26);
        for ((h, l), block) in high
            .chunks_exact(26)
            .zip(low.chunks_exact(8))
            .zip(dst.chunks_exact_mut(32))
        {
            let scale = f16::from_le_bytes([h[0], h[1]]).to_f32();
            for (j, xs) in block.chunks_exact_mut(4).enumerate() {
                let i = 2 + 3 * j;
                let top = u32::from_le_bytes([h[i], h[i + 1], h[i + 2], 0]);
                for (k, x) in xs.iter_mut().enumerate() {
                    let q = (((top >> (k * 6)) as u8) << 2) | ((l[j] >> (k * 2)) & 3);
                    *x = q as i8 as f32 * scale;
                }
            }
        }
    } else {
        for (b, x) in row.chunks_exact(9).zip(dst.chunks_exact_mut(16)) {
            let s = e4m3(b[0]) * tensor;
            for j in 0..8 {
                x[j] = DIGIT[(b[1 + j] & 15) as usize] * s;
                x[j + 8] = DIGIT[(b[1 + j] >> 4) as usize] * s;
            }
        }
    }
}

fn reduce(mut lanes: [f32; 32]) -> f32 {
    for n in [16, 8, 4, 2, 1] {
        for i in 0..n {
            lanes[i] += lanes[i + n];
        }
    }
    lanes[0]
}
fn dot(row: &[f32], x: &[f32]) -> f32 {
    let mut lanes = [0f32; 32];
    for (a, v) in row.chunks_exact(32).zip(x.chunks_exact(32)) {
        for j in 0..32 {
            lanes[j] = a[j].mul_add(v[j], lanes[j]);
        }
    }
    reduce(lanes)
}

pub(crate) fn project(data: &[u8], kind: u32, tensor: f32, stride: usize, x: &[f32]) -> Vec<f32> {
    data.par_chunks_exact(stride)
        .map_init(
            || vec![0.; x.len()],
            |row, b| {
                decode(b, kind, tensor, row);
                dot(row, x)
            },
        )
        .collect()
}

// Derive optional scheduling metadata once for packs without imported maxima.
// Only high-plane headers are inspected. These estimates never eliminate an ID.
pub(crate) fn max_scales(data: &[u8], stride: usize) -> Vec<f32> {
    let mut maxima = vec![0f32; stride / 34];
    for row in data.chunks_exact(stride) {
        for (s, block) in maxima.iter_mut().zip(row.chunks_exact(26)) {
            *s = (*s).max(f16::from_le_bytes([block[0], block[1]]).to_f32().abs());
        }
    }
    maxima
}
// Ideal Gumbel width estimate for scheduling only. Decisions use actual
// inclusive endpoints and the instantiated finite noise, even on a poor guess.
pub(crate) fn expected_survivors(scales: &[f32], x: &[f32], temperature: f64, vocab: usize) -> f64 {
    if temperature <= 0.
        || !temperature.is_finite()
        || !x.len().is_multiple_of(32)
        || x.len() / 32 != scales.len()
        || scales.iter().any(|s| !s.is_finite() || *s < 0.)
        || x.iter().any(|v| !v.is_finite())
    {
        return vocab as f64;
    }
    let envelope = scales
        .iter()
        .zip(x.chunks_exact(32))
        .map(|(&scale, block)| {
            f64::from(scale) * block.iter().map(|v| f64::from(v.abs())).sum::<f64>()
        })
        .sum::<f64>();
    // Three code steps, plus rounding of each endpoint on the depth-d FMA tree.
    let du = (scales.len() + 5) as f64 * f64::from(f32::EPSILON) / 2.;
    if du >= 1. {
        return vocab as f64;
    }
    let width = (3. + 256. * du / (1. - du)) * envelope;
    (width / temperature).exp().min(vocab as f64)
}
pub(crate) fn worth_screening(scales: &[f32], x: &[f32], temperature: f64, vocab: usize) -> bool {
    let expected = expected_survivors(scales, x, temperature, vocab);
    // Raw-byte break-even with a complete reread of each surviving row.
    expected * 34. < 8. * vocab as f64
}

// Bound the exact finite program. Each unread code lies in [4h,4h+3].
// Scale multiplication and FMA are monotone after swapping for a negative
// input. Keep the reference reduction tree, including its rounding.
fn interval(high: &[u8], x: &[f32]) -> Option<(f32, f32)> {
    let mut lo = [0f32; 32];
    let mut hi = [0f32; 32];
    for (b, xs) in high.chunks_exact(26).zip(x.chunks_exact(32)) {
        let scale = f16::from_le_bytes([b[0], b[1]]).to_f32();
        if !scale.is_finite() || scale < 0. {
            return None;
        }
        for j in 0..8 {
            let i = 2 + 3 * j;
            let top = u32::from_le_bytes([b[i], b[i + 1], b[i + 2], 0]);
            for k in 0..4 {
                let n = 4 * j + k;
                let q = (((top >> (6 * k)) as u8) << 2) as i8;
                let (a, b) = if xs[n] < 0. { (q + 3, q) } else { (q, q + 3) };
                lo[n] = (a as f32 * scale).mul_add(xs[n], lo[n]);
                hi[n] = (b as f32 * scale).mul_add(xs[n], hi[n]);
            }
        }
    }
    let (l, u) = (reduce(lo), reduce(hi));
    (l.is_finite() && u.is_finite()).then_some((l, u))
}

pub(crate) fn progressive(
    data: &[u8],
    x: &[f32],
    draw: crate::greedy::GumbelDraw,
) -> Option<(u32, usize)> {
    let stride = x.len() / 32 * 34;
    let high = x.len() / 32 * 26;
    let mut noise = vec![0.; data.len() / stride];
    draw.noise(0, &mut noise);
    let limits: Option<Vec<_>> = data
        .par_chunks_exact(stride)
        .zip(&noise)
        .map(|(row, &g)| {
            let (l, u) = interval(&row[..high], x)?;
            Some((draw.key(l as f64, g), draw.key(u as f64, g)))
        })
        .collect();
    let limits = limits?;
    let floor = limits.iter().map(|v| v.0).fold(f64::NEG_INFINITY, f64::max);
    let survivors = limits.iter().filter(|v| v.1 >= floor).count();
    // A complete reread of this many rows costs at least the two omitted bits.
    if survivors * 34 >= limits.len() * 8 {
        return None;
    }
    let mut winner = None;
    let mut best = f64::NEG_INFINITY;
    let mut row = vec![0.; x.len()];
    for (id, (_, upper)) in limits.into_iter().enumerate() {
        if upper < floor {
            continue;
        }
        decode(&data[id * stride..(id + 1) * stride], Q8, 1., &mut row);
        let score = draw.key(dot(&row, x) as f64, noise[id]);
        if score > best {
            best = score;
            winner = Some(id as u32);
        }
    }
    Some((winner?, survivors))
}

#[derive(Clone, Copy)]
pub(super) enum Metric<'a> {
    Identity,
    Diagonal(&'a [f32]),
    Factors(&'a [Vec<f32>]),
}

// Sufficient statistics for fitting two source rows to the actual decoded pair.
// All gains are rounded before comparing the captured squared-error reduction.
fn fit(
    p: &[f32],
    q: &[f32],
    gate: &[u8],
    up: &[u8],
    metric: Metric<'_>,
) -> ([[f32; 4]; 2], [f64; 2]) {
    let (mut a, mut b, mut c) = (0., 0., 0.);
    let (mut gp, mut gq, mut up_p, mut up_q) = (0., 0., 0., 0.);
    let mut accumulate = |[x, y, g, u]: [f64; 4], weight: f64| {
        a += weight * x * x;
        b += weight * x * y;
        c += weight * y * y;
        gp += weight * g * x;
        gq += weight * g * y;
        up_p += weight * u * x;
        up_q += weight * u * y;
    };
    let lane = |j: usize| [p[j], q[j], source(&gate[2 * j..]), source(&up[2 * j..])].map(f64::from);
    match metric {
        Metric::Identity => {
            for j in 0..p.len() {
                accumulate(lane(j), 1.);
            }
        }
        Metric::Diagonal(d) => {
            for (j, &w) in d.iter().enumerate() {
                accumulate(lane(j), w as f64);
            }
        }
        Metric::Factors(rows) => {
            for row in rows {
                let mut dot = [0.; 4];
                for (j, &w) in row.iter().enumerate() {
                    for (z, x) in dot.iter_mut().zip(lane(j)) {
                        *z += w as f64 * x;
                    }
                }
                accumulate(dot, 1.);
            }
        }
    }
    let round = |v: f64| f16::from_f64(v).to_f32();
    let diag = [
        if a > 0. { round(gp / a) } else { 1. },
        0.,
        0.,
        if c > 0. { round(up_q / c) } else { 1. },
    ];
    let det = a * c - b * b;
    let full = if det > 1e-10 * a * c {
        [
            round((gp * c - gq * b) / det),
            round((gq * a - gp * b) / det),
            round((up_p * c - up_q * b) / det),
            round((up_q * a - up_p * b) / det),
        ]
    } else {
        diag
    };
    let gain = |coefs: [f32; 4]| {
        let [x, y, w, z] = coefs.map(f64::from);
        2. * ((x - 1.) * gp + y * gq + w * up_p + (z - 1.) * up_q)
            - a * (x * x + w * w - 1.)
            - 2. * b * (x * y + w * z)
            - c * (y * y + z * z - 1.)
    };
    let mut best = [diag, full];
    let mut gains = [0., 0.];
    for j in 0..2 {
        let delta = gain(best[j]);
        if delta.is_finite() && delta > 0. {
            gains[j] = delta;
        } else {
            best[j] = [1., 0., 0., 1.]
        }
    }
    if gains[1] < gains[0] {
        best[1] = best[0];
        gains[1] = gains[0];
    }
    (best, gains)
}

pub(super) fn corrections(
    cols: usize,
    gate: &[u8],
    up: &[u8],
    p: (&[u8], f32),
    q: (&[u8], f32),
    metric: Metric<'_>,
    diagonal_only: bool,
) -> (usize, Vec<u8>) {
    let stride = cols / 16 * 9;
    let fits: Vec<_> = (0..gate.len() / (2 * cols))
        .into_par_iter()
        .map_init(
            || (vec![0.; cols], vec![0.; cols]),
            |(x, y), i| {
                let range = i * stride..(i + 1) * stride;
                decode(&p.0[range.clone()], FP4, p.1, x);
                decode(&q.0[range], FP4, q.1, y);
                fit(x, y, &gate[i * 2 * cols..], &up[i * 2 * cols..], metric)
            },
        )
        .collect();
    let total = |j: usize| fits.iter().map(|v| v.1[j]).sum::<f64>();
    if total(usize::from(!diagonal_only)) == 0. {
        return (0, Vec::new());
    }
    let diag = diagonal_only || total(0) >= 0.9 * total(1);
    let width = if diag { 2 } else { 4 };
    let mut data = Vec::with_capacity(fits.len() * width * 2);
    for (pair, _) in fits {
        let m = pair[usize::from(!diag)];
        for &i in if diag { &[0, 3][..] } else { &[0, 1, 2, 3] } {
            data.extend_from_slice(&f16::from_f32(m[i]).to_le_bytes());
        }
    }
    (width, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bytes(xs: &[f32]) -> Vec<u8> {
        xs.iter()
            .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
            .collect()
    }
    #[test]
    fn screened_choices_match_full_with_negative_inputs_and_noise() {
        let xs: Vec<_> = (0..128 * 64)
            .map(|i| ((i * 109 % 199) as f32 - 99.) / 72.)
            .collect();
        let (raw, _) = encode(&bytes(&xs), 64, true).unwrap();
        let mut sparse = 0;
        for step in 1..16 {
            let x: Vec<_> = (0..64)
                .map(|i| ((i * step % 17) as f32 - 8.) / 25.)
                .collect();
            let scores = project(&raw, Q8, 1., 68, &x);
            for (row, score) in raw.chunks_exact(68).zip(&scores) {
                let (l, h) = interval(&row[..52], &x).unwrap();
                assert!(l <= *score && *score <= h);
            }
            let draw = crate::greedy::GumbelDraw::new(92, step, 1.7).unwrap();
            if let Some((id, _)) = progressive(&raw, &x, draw) {
                assert_eq!(id as usize, draw.from_scores(&scores).unwrap().row);
                sparse += 1;
            }
        }
        assert!(sparse > 0);
    }
    #[test]
    fn signed_low_digits_stay_inside_the_high_plane_interval() {
        let mut row = [0u8; 34];
        for scale in [f16::from_bits(1), f16::ONE, f16::MAX] {
            row[..2].copy_from_slice(&scale.to_le_bytes());
            for code in i8::MIN..=i8::MAX {
                row[2] = (code as u8) >> 2;
                row[26] = (code as u8) & 3;
                let mut decoded = [0.; 32];
                decode(&row, Q8, 1., &mut decoded);
                assert_eq!(decoded[0], code as f32 * scale.to_f32());
                for value in [-3., -0., 0., f32::from_bits(1), 3.] {
                    let mut x = [0.; 32];
                    x[0] = value;
                    let (lo, hi) = interval(&row[..26], &x).unwrap();
                    let score = dot(&decoded, &x);
                    assert!(lo <= score && score <= hi);
                }
            }
        }
        for scale in [f16::NEG_ONE, f16::NAN, f16::INFINITY] {
            row[..2].copy_from_slice(&scale.to_le_bytes());
            assert!(interval(&row[..26], &[1.; 32]).is_none());
        }
    }

    #[test]
    fn formats() {
        for j in 0..=126 {
            assert_eq!(scale_code(e4m3(j)), j);
        }
        assert_eq!(e4m3(126), 448.);
        for (j, v) in DIGIT.into_iter().enumerate() {
            if v != 0. {
                assert_eq!(digit(v), j as u8)
            }
        }
        let mut xs: Vec<_> = (-127..=127).map(|i| i as f32).collect();
        xs.push(0.);
        for b in xs.chunks_mut(32) {
            b[0] = 127.;
        }
        let (raw, s) = encode(&bytes(&xs), 256, true).unwrap();
        let mut out = vec![0.; 256];
        decode(&raw, Q8, s, &mut out);
        assert_eq!(out, xs);
        assert!(encode(&bytes(&[f32::NAN; 32]), 32, false).is_err());
    }
    #[test]
    fn weighted_gain_uses_the_same_geometry_as_the_fit() {
        let (p, q) = ([1., 1.], [1., -1.]);
        let gate = bytes(&[2., 0.]);
        let up = bytes(&q);
        let (plain, _) = fit(&p, &q, &gate, &up, Metric::Identity);
        let (weighted, gains) = fit(&p, &q, &gate, &up, Metric::Diagonal(&[1., 0.]));
        assert_eq!(plain[0][0], 1.);
        assert_eq!(weighted[0][0], 2.);
        assert_eq!(gains, [1., 1.]);
        let (factors, _) = fit(
            &p,
            &q,
            &gate,
            &up,
            Metric::Factors(&[vec![1., 0.], vec![0., 1.]]),
        );
        assert_eq!(plain, factors);
        let (cross, _) = fit(&p, &q, &gate, &up, Metric::Factors(&[vec![1., -0.5]]));
        assert_eq!(cross[0][0], 4.);
    }

    #[test]
    fn fits_cross_term_and_handles_singular_pair() {
        let p = [1., 0.];
        let q = [0., 1.];
        let (pair, gain) = fit(
            &p,
            &q,
            &bytes(&[1., 1. / 32.]),
            &bytes(&q),
            Metric::Identity,
        );
        assert_eq!(pair[1], [1., 1. / 32., 0., 1.]);
        assert!(gain[1] > 0. && gain[0] == 0.);
        let (pair, gain) = fit(&p, &p, &bytes(&p), &bytes(&p), Metric::Identity);
        assert_eq!(gain, [0., 0.]);
        assert_eq!(pair[1], [1., 0., 0., 1.]);
    }
}
