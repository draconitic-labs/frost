//! Host gates. Keep the scalar exp, addition and division as distinct
//! binary32 rounding points. The optional vector path is specific to
//! the locally checked GNU/Linux implementation of expf.
#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
fn enabled() -> bool {
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WIDE.get_or_init(|| {
        std::env::var_os("DRACONITIC_VECTOR_SIGMOID").as_deref() == Some(std::ffi::OsStr::new("1"))
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    })
}

/// Accumulate one residual stream without changing the fold over streams.
pub(crate) fn accumulate(dst: &mut [f32], input: &[f32], gate: &[f32]) {
    assert_eq!(dst.len(), input.len());
    assert_eq!(dst.len(), gate.len());
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    if enabled() {
        // SAFETY: checked CPU features and matching slices.
        return unsafe { vector::accumulate(dst, input, gate) };
    }
    for ((y, x), g) in dst.iter_mut().zip(input).zip(gate) {
        *y += x * sigmoid(*g);
    }
}

/// Without a separate gate this is SiLU.
pub(crate) fn multiply(dst: &mut [f32], gate: Option<&[f32]>) {
    assert!(gate.is_none_or(|v| v.len() == dst.len()));
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    if enabled() {
        // SAFETY: checked CPU features and matching slices.
        return unsafe { vector::multiply(dst, gate) };
    }
    for (i, x) in dst.iter_mut().enumerate() {
        *x *= sigmoid(gate.map_or(*x, |v| v[i]));
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
mod vector {
    use super::sigmoid;
    use std::arch::x86_64::*;

    // Estimate exp(-x) in f64 with r in [-ln(2)/2, ln(2)/2]. The degree-9
    // polynomial and the pre-rounding scalar expf error fit inside a relative
    // 2^-32 envelope on the tested platform. Only finalize adjacent endpoints
    // that convert to the same f32. All other lanes retain the scalar call.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn enclosure(x: __m128) -> (__m128, __m128) {
        let v = _mm256_cvtps_pd(x);
        let shift = _mm256_set1_pd(SHIFT);
        let u = _mm256_fnmadd_pd(v, _mm256_set1_pd(std::f64::consts::LOG2_E), shift);
        let k = _mm256_sub_pd(u, shift);
        let r = _mm256_fnmsub_pd(k, _mm256_set1_pd(std::f64::consts::LN_2), v);
        let factor = _mm256_castsi256_pd(_mm256_add_epi64(
            _mm256_slli_epi64::<52>(_mm256_castpd_si256(u)),
            _mm256_set1_epi64x(1023i64 << 52),
        ));
        let r2 = _mm256_mul_pd(r, r);
        let mut a = _mm256_set1_pd(1. / 362880.);
        let mut b = _mm256_set1_pd(1. / 40320.);
        for (odd, even) in [(5040., 720.), (120., 24.), (6., 2.), (1., 1.)] {
            a = _mm256_fmadd_pd(a, r2, _mm256_set1_pd(1. / odd));
            b = _mm256_fmadd_pd(b, r2, _mm256_set1_pd(1. / even));
        }
        let estimate = _mm256_mul_pd(factor, _mm256_fmadd_pd(a, r, b));
        let rel = _mm256_set1_pd(1. / 4294967296.);
        (
            _mm256_cvtpd_ps(_mm256_fnmadd_pd(estimate, rel, estimate)),
            _mm256_cvtpd_ps(_mm256_fmadd_pd(estimate, rel, estimate)),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn wide(x: __m256) -> __m256 {
        let (a, b) = enclosure(_mm256_castps256_ps128(x));
        let (c, d) = enclosure(_mm256_extractf128_ps::<1>(x));
        let lo = _mm256_set_m128(c, a);
        let hi = _mm256_set_m128(d, b);
        let ok = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_EQ_OQ>(lo, hi),
            _mm256_cmp_ps::<_CMP_LE_OQ>(
                _mm256_andnot_ps(_mm256_set1_ps(-0.), x),
                _mm256_set1_ps(80.),
            ),
        );
        let mut bad = 255 ^ _mm256_movemask_ps(ok);
        let mut output = _mm256_div_ps(_mm256_set1_ps(1.), _mm256_add_ps(lo, _mm256_set1_ps(1.)));
        if bad != 0 {
            // SAFETY: registers and arrays have the same size. Use scalar exp
            // for exceptional inputs or a possible binary32 rounding boundary.
            let original = unsafe { std::mem::transmute::<__m256, [f32; 8]>(x) };
            let mut y = unsafe { std::mem::transmute::<__m256, [f32; 8]>(output) };
            while bad != 0 {
                let i = bad.trailing_zeros() as usize;
                y[i] = sigmoid(original[i]);
                bad &= bad - 1;
            }
            output = unsafe { std::mem::transmute::<[f32; 8], __m256>(y) };
        }
        output
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn accumulate(dst: &mut [f32], input: &[f32], gate: &[f32]) {
        let mut i = 0;
        while i + 8 <= dst.len() {
            // SAFETY: i..i+8 fits all three slices. None overlap the output.
            unsafe {
                let y = dst.as_mut_ptr().add(i);
                let x = _mm256_loadu_ps(input.as_ptr().add(i));
                let g = wide(_mm256_loadu_ps(gate.as_ptr().add(i)));
                _mm256_storeu_ps(y, _mm256_add_ps(_mm256_loadu_ps(y), _mm256_mul_ps(x, g)));
            }
            i += 8;
        }
        for j in i..dst.len() {
            dst[j] += input[j] * sigmoid(gate[j]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn multiply(dst: &mut [f32], gate: Option<&[f32]>) {
        let mut i = 0;
        while i + 8 <= dst.len() {
            // SAFETY: i..i+8 fits dst and the optional separate gate.
            unsafe {
                let y = dst.as_mut_ptr().add(i);
                let x = _mm256_loadu_ps(y);
                let arg = gate.map_or(x, |v| _mm256_loadu_ps(v.as_ptr().add(i)));
                _mm256_storeu_ps(y, _mm256_mul_ps(x, wide(arg)));
            }
            i += 8;
        }
        for j in i..dst.len() {
            dst[j] *= sigmoid(gate.map_or(dst[j], |v| v[j]));
        }
    }

    #[test]
    fn vector_gates_match_scalar_at_tails_and_boundaries() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let mut src: Vec<_> = (0..16384u32)
            .map(|i| f32::from_bits(i.wrapping_mul(0x9e3779b9)))
            .collect();
        src.extend([
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.,
            -0.,
            80.,
            -80.,
            87.,
            -91.,
            -114.,
            f32::NAN,
            4.25,
        ]);
        let xs: Vec<_> = (0..src.len()).map(|i| (i as f32 - 480.) * 0.003).collect();
        let mut a = vec![0.71; src.len()];
        let mut b = src.clone();
        let mut c = xs.clone();
        // SAFETY: feature checks above. All input extents are the same.
        unsafe {
            accumulate(&mut a, &xs, &src);
            multiply(&mut b, None);
            multiply(&mut c, Some(&src));
        }
        let check =
            |x: f32, y: f32| assert!(x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan());
        for i in 0..src.len() {
            let g = sigmoid(src[i]);
            check(a[i], 0.71 + xs[i] * g);
            check(b[i], src[i] * g);
            check(c[i], xs[i] * g);
        }
    }
}
