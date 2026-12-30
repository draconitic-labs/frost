//! Explicitly quantized Q8_0 activations. The ordinary tensor projector keeps its FP32 input.
use super::{Tensor, half, invalid};
use half::f16;
use std::io::Result;

const LANES: usize = 32;
const BYTES: usize = 34;

/// Quantize one activation once, retaining both its signed codes and exact dequantized values.
pub struct Q8Input {
    codes: Vec<[i8; LANES]>,
    scales: Vec<f32>,
    #[cfg(target_arch = "x86_64")]
    biases: Vec<i32>,
    decoded: Vec<f32>,
}

impl Q8Input {
    pub fn pack(x: &[f32]) -> Result<Self> {
        Self::pack_blocks::<false>(x, &[])
    }

    /// Quantize the binary32 residual of x minus this prepared activation's decoded values.
    pub fn pack_residual(&self, x: &[f32]) -> Result<Self> {
        if self.decoded.len() != x.len() {
            return Err(invalid("Q8_0 residual width mismatch"));
        }
        Self::pack_blocks::<true>(x, &self.decoded)
    }

    fn pack_blocks<const RESIDUAL: bool>(x: &[f32], previous: &[f32]) -> Result<Self> {
        if x.is_empty() || !x.len().is_multiple_of(LANES) {
            return Err(invalid("Q8_0 needs a nonempty multiple of 32"));
        }
        let n = x.len() / LANES;
        let mut codes = Vec::with_capacity(n);
        let mut scales = Vec::with_capacity(n);
        let mut decoded = vec![0.; x.len()];
        #[cfg(target_arch = "x86_64")]
        let mut biases = Vec::with_capacity(n);
        #[cfg(target_arch = "x86_64")]
        let simd = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c");
        for (i, (block, dest)) in x
            .chunks_exact(LANES)
            .zip(decoded.chunks_exact_mut(LANES))
            .enumerate()
        {
            let difference: [f32; LANES];
            let block = if RESIDUAL {
                let prior = &previous[i * LANES..][..LANES];
                difference = std::array::from_fn(|j| block[j] - prior[j]);
                &difference[..]
            } else {
                block
            };
            #[cfg(target_arch = "x86_64")]
            if simd {
                let (q, scale, bias) = unsafe { native::pack_block(block, dest) }?;
                codes.push(q);
                scales.push(scale);
                biases.push(bias);
                continue;
            }
            if block.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite Q8_0 activation"));
            }
            let max = block.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let scale = f16::from_f32(max / 127.).to_f32();
            if !scale.is_finite() {
                return Err(invalid("Q8_0 activation scale exceeds finite binary16"));
            }
            let inverse = if max == 0. { 0. } else { 127. / max };
            let q: [i8; LANES] = std::array::from_fn(|i| {
                // Tiny subnormal inputs can overflow the inverse; their stored scale is zero.
                let code = if inverse.is_finite() {
                    block[i] * inverse
                } else {
                    (block[i] / max) * 127.
                };
                let q = code.round_ties_even() as i8;
                dest[i] = scale * f32::from(q);
                q
            });
            #[cfg(target_arch = "x86_64")]
            biases.push(q.iter().map(|&v| i32::from(v)).sum::<i32>() * 128);
            codes.push(q);
            scales.push(scale);
        }
        Ok(Self {
            codes,
            scales,
            #[cfg(target_arch = "x86_64")]
            biases,
            decoded,
        })
    }

    pub fn decoded(&self) -> &[f32] {
        &self.decoded
    }
}

/// A borrowed table of tightly packed weight rows; the tensor directory validated their extents.
#[derive(Clone, Copy)]
pub struct Q8Rows<'a> {
    bytes: &'a [u8],
    width: usize,
    stride: usize,
}

impl<'a> Tensor<'a> {
    pub fn q8_rows(&self) -> Result<Q8Rows<'a>> {
        if self.entry.kind != 8 {
            return Err(invalid("expected a Q8_0 weight tensor"));
        }
        Ok(Q8Rows {
            bytes: self.data,
            width: self.entry.shape[0],
            stride: self.entry.row_bytes,
        })
    }
}

impl<'a> Q8Rows<'a> {
    /// Validated Q8_0 blocks for this row range in their original storage order.
    pub fn stored_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn width(&self) -> usize {
        self.width
    }
    pub fn len(&self) -> usize {
        self.bytes.len() / self.stride
    }
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Borrow consecutive physical rows, including an empty range at the end.
    pub fn slice(&self, first: usize, count: usize) -> Result<Self> {
        let end = first
            .checked_add(count)
            .filter(|&end| end <= self.len())
            .ok_or_else(|| invalid("Q8_0 row range out of bounds"))?;
        Ok(Self {
            bytes: &self.bytes[first * self.stride..end * self.stride],
            ..*self
        })
    }

    /// This physical row has one little-endian binary16 scale then 32 signed bytes per block.
    pub fn row_bytes(&self, row: usize) -> Result<&'a [u8]> {
        if row >= self.len() {
            return Err(invalid("Q8_0 row out of range"));
        }
        Ok(&self.bytes[row * self.stride..(row + 1) * self.stride])
    }

    /// Each exact 32-lane integer dot contributes one FMA to accumulator `block % 8`.
    /// The two binary16 scales have an exact FP32 product. A three-add tree reduces the lanes.
    pub fn project(&self, input: &Q8Input, out: &mut [f32]) -> Result<()> {
        self.run::<false, false>(input, input, &[], out, &mut [])
    }

    /// Also accumulate abs(weight scale) × the supplied nonnegative coefficient per block.
    /// The additional estimate uses the same eight lanes and three-add reduction.
    pub fn project_bounded(
        &self,
        input: &Q8Input,
        block_coefficients: &[f32],
        scores: &mut [f32],
        scale_sums: &mut [f32],
    ) -> Result<()> {
        self.run::<true, false>(input, input, block_coefficients, scores, scale_sums)
    }

    /// Sum two separately reduced packed dot products using one traversal of the weight rows.
    /// Each binary32 score equals project(first)[row] + project(second)[row], in that order.
    pub fn project_two(&self, first: &Q8Input, second: &Q8Input, scores: &mut [f32]) -> Result<()> {
        self.run::<false, true>(first, second, &[], scores, &mut [])
    }

    /// Also return the same rounded nonnegative scale sums as project_bounded.
    pub fn project_two_bounded(
        &self,
        first: &Q8Input,
        second: &Q8Input,
        block_coefficients: &[f32],
        scores: &mut [f32],
        scale_sums: &mut [f32],
    ) -> Result<()> {
        self.run::<true, true>(first, second, block_coefficients, scores, scale_sums)
    }

    fn run<const BOUND: bool, const TWO: bool>(
        &self,
        input: &Q8Input,
        second: &Q8Input,
        coefs: &[f32],
        out: &mut [f32],
        sums: &mut [f32],
    ) -> Result<()> {
        if BOUND
            && (coefs.len() != self.width / LANES
                || sums.len() != out.len()
                || coefs.iter().any(|&v| !v.is_finite() || v < 0.))
        {
            return Err(invalid("invalid Q8_0 bound coefficients or output length"));
        }
        if self.width != input.decoded.len()
            || (TWO && second.decoded.len() != self.width)
            || out.len() != self.len()
        {
            return Err(invalid("Q8_0 projection shape mismatch"));
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            // All reads below use validated full weight rows and equally wide prepared activations.
            unsafe {
                if std::is_x86_feature_detected!("avxvnni") {
                    native::project::<BOUND, true, TWO>(self, input, second, coefs, out, sums);
                } else {
                    native::project::<BOUND, false, TWO>(self, input, second, coefs, out, sums);
                }
            };
            return finite(out, sums);
        }
        for (i, row) in self.bytes.chunks_exact(self.stride).enumerate() {
            let mut acc = [0.; 8];
            let mut correction = [0.; 8];
            let mut bound = [0.; 8];
            scalar_blocks::<BOUND, TWO>(
                row,
                [input, second],
                coefs,
                0,
                &mut acc,
                &mut correction,
                &mut bound,
            );
            out[i] = if TWO {
                finish(acc) + finish(correction)
            } else {
                finish(acc)
            };
            if BOUND {
                sums[i] = finish(bound);
            }
        }
        finite(out, sums)
    }
}

fn finite(out: &[f32], bounds: &[f32]) -> Result<()> {
    if out.iter().chain(bounds).all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(invalid("nonfinite Q8_0 weight scale or accumulated output"))
    }
}

fn finish(s: [f32; 8]) -> f32 {
    ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
}

fn scalar_blocks<const BOUND: bool, const TWO: bool>(
    row: &[u8],
    inputs: [&Q8Input; 2],
    coefs: &[f32],
    first: usize,
    acc: &mut [f32; 8],
    correction: &mut [f32; 8],
    bound: &mut [f32; 8],
) {
    let [x, second] = inputs;
    for (i, b) in row.chunks_exact(BYTES).enumerate().skip(first) {
        let scale = half(b);
        let mut dot = 0_i32;
        let mut residual_dot = 0_i32;
        for (j, &w) in b[2..].iter().enumerate() {
            let w = i32::from(w as i8);
            dot += w * i32::from(x.codes[i][j]);
            if TWO {
                residual_dot += w * i32::from(second.codes[i][j]);
            }
        }
        let lane = i % 8;
        acc[lane] = (scale * x.scales[i]).mul_add(dot as f32, acc[lane]);
        if TWO {
            correction[lane] =
                (scale * second.scales[i]).mul_add(residual_dot as f32, correction[lane]);
        }
        if BOUND {
            bound[lane] = scale.abs().mul_add(coefs[i], bound[lane]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod native {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn pack_block(
        block: &[f32],
        decoded: &mut [f32],
    ) -> Result<([i8; LANES], f32, i32)> {
        unsafe {
            let values: [__m256; 4] =
                std::array::from_fn(|i| _mm256_loadu_ps(block.as_ptr().add(8 * i)));
            // Magnitudes have the same order as their positive integer encodings. NaN and
            // infinity therefore propagate to the maximum regardless of lane or operand order.
            let abs = |v| _mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(i32::MAX));
            let m = _mm256_max_epi32(
                _mm256_max_epi32(abs(values[0]), abs(values[1])),
                _mm256_max_epi32(abs(values[2]), abs(values[3])),
            );
            let m = _mm_max_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
            let m = _mm_max_epi32(m, _mm_shuffle_epi32::<0x4e>(m));
            let m = _mm_max_epi32(m, _mm_shuffle_epi32::<0xb1>(m));
            let max = f32::from_bits(_mm_cvtsi128_si32(m) as u32);
            if !max.is_finite() {
                return Err(invalid("nonfinite Q8_0 activation"));
            }
            let h = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(max / 127.));
            let scale = _mm_cvtss_f32(_mm_cvtph_ps(h));
            if !scale.is_finite() {
                return Err(invalid("Q8_0 activation scale exceeds finite binary16"));
            }
            let inverse = if max == 0. { 0. } else { 127. / max };
            let q = |v| {
                let product = if inverse.is_finite() {
                    _mm256_mul_ps(_mm256_set1_ps(inverse), v)
                } else {
                    _mm256_mul_ps(_mm256_div_ps(v, _mm256_set1_ps(max)), _mm256_set1_ps(127.))
                };
                _mm256_cvttps_epi32(_mm256_round_ps::<
                    { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                >(product))
            };
            let ints = values.map(q);
            for (i, &v) in ints.iter().enumerate() {
                // Conversion through the stored integer code preserves zero's dequantized sign.
                _mm256_storeu_ps(
                    decoded.as_mut_ptr().add(8 * i),
                    _mm256_mul_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(v)),
                );
            }
            let total = _mm256_add_epi32(
                _mm256_add_epi32(ints[0], ints[1]),
                _mm256_add_epi32(ints[2], ints[3]),
            );
            let total = _mm_add_epi32(
                _mm256_castsi256_si128(total),
                _mm256_extracti128_si256::<1>(total),
            );
            let total = _mm_add_epi32(total, _mm_shuffle_epi32::<0x4e>(total));
            let total = _mm_add_epi32(total, _mm_shuffle_epi32::<0xb1>(total));
            let lo = _mm256_packs_epi32(ints[0], ints[1]);
            let hi = _mm256_packs_epi32(ints[2], ints[3]);
            let packed = _mm256_permutevar8x32_epi32(
                _mm256_packs_epi16(lo, hi),
                _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
            );
            let mut row = [0i8; LANES];
            _mm256_storeu_si256(row.as_mut_ptr().cast(), packed);
            Ok((row, scale, 128 * _mm_cvtsi128_si32(total)))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn dot4<const VNNI: bool, const TWO: bool>(
        weights: *const u8,
        x: *const [i8; LANES],
        second: *const [i8; LANES],
    ) -> [__m128i; 2] {
        unsafe {
            let dot = |block: usize| {
                let w = _mm256_loadu_si256(weights.add(block * BYTES + 2).cast());
                let prepared = if VNNI {
                    _mm256_xor_si256(w, _mm256_set1_epi8(-128))
                } else {
                    _mm256_abs_epi8(w)
                };
                let apply = |q: *const [i8; LANES]| {
                    let v = _mm256_loadu_si256(q.add(block).cast());
                    if VNNI {
                        let mut result = _mm256_setzero_si256();
                        // Unsigned weights equal w+128. Each input's own bias is subtracted after reduction.
                        std::arch::asm!("{{vex}} vpdpbusd {dst}, {uw}, {sx}", dst=inout(ymm_reg) result,
                            uw=in(ymm_reg) prepared, sx=in(ymm_reg) v, options(pure,nomem,nostack,preserves_flags));
                        result
                    } else {
                        // abs(-128) is unsigned 128; the activation lies in [-127,127].
                        let pair = _mm256_maddubs_epi16(prepared, _mm256_sign_epi8(v, w));
                        _mm256_madd_epi16(pair, _mm256_set1_epi16(1))
                    }
                };
                [
                    apply(x),
                    if TWO {
                        apply(second)
                    } else {
                        _mm256_setzero_si256()
                    },
                ]
            };
            let [a, b, c, d] = std::array::from_fn(dot);
            let reduce = |term: usize| {
                let lo = _mm256_hadd_epi32(a[term], b[term]);
                let hi = _mm256_hadd_epi32(c[term], d[term]);
                let sums = _mm256_hadd_epi32(lo, hi);
                _mm_add_epi32(
                    _mm256_castsi256_si128(sums),
                    _mm256_extracti128_si256::<1>(sums),
                )
            };
            [reduce(0), if TWO { reduce(1) } else { _mm_setzero_si128() }]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn scales(w: *const u8) -> __m256 {
        unsafe {
            let indices = _mm256_setr_epi32(0, 34, 68, 102, 136, 170, 204, 238);
            let fields = _mm256_i32gather_epi32::<1>(w.cast(), indices);
            let fields = _mm256_and_si256(fields, _mm256_set1_epi32(65535));
            _mm256_cvtph_ps(_mm_packus_epi32(
                _mm256_castsi256_si128(fields),
                _mm256_extracti128_si256::<1>(fields),
            ))
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn project<const BOUND: bool, const VNNI: bool, const TWO: bool>(
        rows: &Q8Rows,
        x: &Q8Input,
        second: &Q8Input,
        coefs: &[f32],
        out: &mut [f32],
        sums: &mut [f32],
    ) {
        unsafe {
            let blocks = x.codes.len();
            for (r, row) in rows.bytes.chunks_exact(rows.stride).enumerate() {
                let mut acc = _mm256_setzero_ps();
                let mut correction = _mm256_setzero_ps();
                let mut bound = _mm256_setzero_ps();
                for i in (0..blocks / 8 * 8).step_by(8) {
                    let p = row.as_ptr().add(i * BYTES);
                    let q = x.codes.as_ptr().add(i);
                    let q2 = second.codes.as_ptr().add(i);
                    let lo = dot4::<VNNI, TWO>(p, q, q2);
                    let hi = dot4::<VNNI, TWO>(p.add(4 * BYTES), q.add(4), q2.add(4));
                    let w = scales(p);
                    let add = |term: usize, input: &Q8Input, acc| {
                        let mut dots = _mm256_set_m128i(hi[term], lo[term]);
                        if VNNI {
                            dots = _mm256_sub_epi32(
                                dots,
                                _mm256_loadu_si256(input.biases.as_ptr().add(i).cast()),
                            );
                        }
                        let d = _mm256_mul_ps(w, _mm256_loadu_ps(input.scales.as_ptr().add(i)));
                        _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dots), acc)
                    };
                    acc = add(0, x, acc);
                    if TWO {
                        correction = add(1, second, correction);
                    }
                    if BOUND {
                        bound = _mm256_fmadd_ps(
                            _mm256_andnot_ps(_mm256_set1_ps(-0.), w),
                            _mm256_loadu_ps(coefs.as_ptr().add(i)),
                            bound,
                        );
                    }
                }
                let mut a = [0.; 8];
                let mut c = [0.; 8];
                let mut b = [0.; 8];
                _mm256_storeu_ps(a.as_mut_ptr(), acc);
                if TWO {
                    _mm256_storeu_ps(c.as_mut_ptr(), correction);
                }
                if BOUND {
                    _mm256_storeu_ps(b.as_mut_ptr(), bound);
                }
                if !blocks.is_multiple_of(8) {
                    scalar_blocks::<BOUND, TWO>(
                        row,
                        [x, second],
                        coefs,
                        blocks / 8 * 8,
                        &mut a,
                        &mut c,
                        &mut b,
                    );
                }
                out[r] = if TWO {
                    finish(a) + finish(c)
                } else {
                    finish(a)
                };
                if BOUND {
                    sums[r] = finish(b);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_rounds_and_checks_native_width_and_scale() {
        let mut a = [0.; 32];
        a[..7].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -2.5, 4.5]);
        let q = Q8Input::pack(&a).unwrap();
        assert_eq!(&q.codes[0][..7], &[127, -127, 0, 0, 2, -2, 4]);
        assert_eq!(&q.decoded()[..7], &[127., -127., 0., 0., 2., -2., 4.]);
        let tiny = Q8Input::pack(&[-f32::from_bits(1); 32]).unwrap();
        assert!(
            tiny.decoded()
                .iter()
                .all(|v| v.to_bits() == (-0.0f32).to_bits())
        );
        for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
            assert!(Q8Input::pack(&[invalid; 32]).is_err());
        }
        assert!(Q8Input::pack(&[]).is_err());
        assert!(Q8Input::pack(&[0.; 31]).is_err());
        assert!(q.pack_residual(&a[..31]).is_err());
        assert!(q.pack_residual(&[f32::NAN; 32]).is_err());
    }

    #[test]
    fn signed_extremes_bounds_and_scalar_agree_for_all_tails() {
        for blocks in 1..=24 {
            let width = blocks * 32;
            let source: Vec<_> = (0..width)
                .map(|i| ((i * 37 + 3) % 255) as f32 - 127.)
                .collect();
            let x = Q8Input::pack(&source).unwrap();
            let c: Vec<_> = (0..blocks).map(|i| ((i % 5) as f32 + 0.5) / 7.).collect();
            let mut data = Vec::new();
            for r in 0..4 {
                for b in 0..blocks {
                    let scale = f16::from_f32(
                        (if (b + r) % 2 == 0 { 1. } else { -1. }) * (b as f32 + 0.25)
                            / (r as f32 + 0.375),
                    );
                    data.extend(scale.to_bits().to_le_bytes());
                    data.extend((0..32).map(|i| {
                        if r == 0 || i % 3 == 0 {
                            128
                        } else {
                            (i * 43 + b * 77 + r * 5) as u8
                        }
                    }));
                }
            }
            let rows = Q8Rows {
                bytes: &data,
                width,
                stride: 34 * blocks,
            };
            let mut plain = [0.; 4];
            let mut score = [0.; 4];
            let mut bounds = [0.; 4];
            rows.project(&x, &mut plain).unwrap();
            rows.project_bounded(&x, &c, &mut score, &mut bounds)
                .unwrap();
            assert_eq!(score.map(f32::to_bits), plain.map(f32::to_bits));
            let second = x.pack_residual(&source).unwrap();
            let explicit: Vec<_> = source
                .iter()
                .zip(x.decoded())
                .map(|(&v, &y)| v - y)
                .collect();
            let separate_input = Q8Input::pack(&explicit).unwrap();
            assert_eq!(separate_input.codes, second.codes);
            assert_eq!(separate_input.scales, second.scales);
            assert!(
                separate_input
                    .decoded()
                    .iter()
                    .zip(second.decoded())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let mut extra = [0.; 4];
            rows.project(&separate_input, &mut extra).unwrap();
            let expected = std::array::from_fn::<_, 4, _>(|i| (plain[i] + extra[i]).to_bits());
            let (mut both, mut bounded, mut radii) = ([0.; 4], [0.; 4], [0.; 4]);
            rows.project_two(&x, &second, &mut both).unwrap();
            rows.project_two_bounded(&x, &second, &c, &mut bounded, &mut radii)
                .unwrap();
            assert_eq!(both.map(f32::to_bits), expected);
            assert_eq!(bounded.map(f32::to_bits), expected);
            assert_eq!(radii.map(f32::to_bits), bounds.map(f32::to_bits));
            assert!(
                rows.project_two(
                    &x,
                    &Q8Input::pack(&vec![0.; width + 32]).unwrap(),
                    &mut both
                )
                .is_err()
            );
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                let mut avx2 = [0.; 4];
                let mut range = [0.; 4];
                unsafe {
                    native::project::<true, false, false>(&rows, &x, &x, &c, &mut avx2, &mut range)
                };
                assert_eq!(score.map(f32::to_bits), avx2.map(f32::to_bits));
                assert_eq!(bounds.map(f32::to_bits), range.map(f32::to_bits));
                unsafe {
                    native::project::<true, false, true>(
                        &rows, &x, &second, &c, &mut avx2, &mut range,
                    )
                };
                assert_eq!(avx2.map(f32::to_bits), expected);
                assert_eq!(range.map(f32::to_bits), bounds.map(f32::to_bits));
            }
            for r in 0..4 {
                let row = rows.row_bytes(r).unwrap();
                let mut a = [0.; 8];
                let mut b = [0.; 8];
                scalar_blocks::<true, false>(row, [&x, &x], &c, 0, &mut a, &mut [0.; 8], &mut b);
                assert_eq!(plain[r].to_bits(), finish(a).to_bits());
                assert_eq!(bounds[r].to_bits(), finish(b).to_bits());
                let (mut a, mut b, mut csum) = ([0.; 8], [0.; 8], [0.; 8]);
                scalar_blocks::<true, true>(row, [&x, &second], &c, 0, &mut a, &mut b, &mut csum);
                assert_eq!((finish(a) + finish(b)).to_bits(), expected[r]);
                assert_eq!(finish(csum).to_bits(), bounds[r].to_bits());
            }
            let tail = rows.slice(2, 2).unwrap();
            let mut last = [0.; 2];
            tail.project(&x, &mut last).unwrap();
            assert_eq!(last, plain[2..]);
            let empty = rows.slice(4, 0).unwrap();
            assert!(empty.is_empty());
            empty.project(&x, &mut []).unwrap();
            empty.project_two(&x, &second, &mut []).unwrap();
            assert!(
                rows.project_two_bounded(&x, &second, &[], &mut bounded, &mut radii)
                    .is_err()
            );
            assert!(rows.slice(5, 0).is_err());
            assert!(rows.slice(4, usize::MAX).is_err());
            assert!(rows.row_bytes(4).is_err());
            assert!(rows.row_bytes(usize::MAX).is_err());
            assert!(rows.project(&x, &mut []).is_err());
            assert!(
                rows.project_bounded(&x, &[], &mut score, &mut bounds)
                    .is_err()
            );
            let mut bad = c;
            bad[0] = -1.;
            assert!(
                rows.project_bounded(&x, &bad, &mut score, &mut bounds)
                    .is_err()
            );
            data[..2].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes());
            let bad = Q8Rows {
                bytes: &data,
                width,
                stride: 34 * blocks,
            };
            assert!(bad.project(&x, &mut plain).is_err());
        }
    }
}
