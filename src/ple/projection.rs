use super::WIDTH;
use crate::weights::Tensor;

/// Keep both PLE variants in the source mapping. The Q8 head and expert
/// projector already decodes signed blocks with the same 32-lane reduction.
#[derive(Clone, Copy)]
pub(super) enum Matrix<'a> {
    Bf16(&'a [u8]),
    Q8(Tensor<'a>),
}

impl<'a> Matrix<'a> {
    pub(super) fn new(t: Tensor<'a>) -> Self {
        match t.bank().kind {
            30 => Self::Bf16(t.bank().data),
            8 => Self::Q8(t),
            _ => unreachable!("validated PLE matrix type"),
        }
    }

    pub(super) fn project(self, x: &[f32; WIDTH], out: &mut [f32]) {
        match self {
            Self::Bf16(bytes) => project(bytes, x, out),
            Self::Q8(t) => t.project(x, 0, out).expect("validated PLE host projection"),
        }
    }

    pub(super) fn project_many(
        self,
        x: &[[f32; WIDTH]],
        out: &mut [f32],
        stride: usize,
        offset: usize,
    ) {
        match self {
            Self::Bf16(bytes) => project_many(bytes, x, out, stride, offset),
            Self::Q8(t) => {
                let rows = t.dims()[1];
                let mut panel = vec![0.; rows * x.len()];
                t.project_many(x.as_flattened(), 0, rows, &mut panel)
                    .expect("validated PLE host panel");
                for (dst, src) in out.chunks_mut(stride).zip(panel.chunks_exact(rows)) {
                    dst[offset..offset + rows].copy_from_slice(src);
                }
            }
        }
    }
}

// The directory reader checked the matrix extents. Rows retain their original
// little-endian BF16 storage even when the CPU has no BF16 dot instruction.
pub(super) fn project(weights: &[u8], x: &[f32; WIDTH], output: &mut [f32]) {
    debug_assert_eq!(weights.len(), output.len() * WIDTH * 2);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // Both features are checked here; each vector load stays within its row.
        unsafe { project_avx2(weights, x, output) };
        return;
    }
    for (row, y) in weights.chunks_exact(WIDTH * 2).zip(output) {
        *y = project_row_scalar(row, x);
    }
}

fn project_row_scalar(row: &[u8], x: &[f32; WIDTH]) -> f32 {
    let mut sums = [[0.0_f32; 8]; 4];
    for i in (0..WIDTH).step_by(32) {
        for (group, accum) in sums.iter_mut().enumerate() {
            for (lane, sum) in accum.iter_mut().enumerate() {
                let pos = i + 8 * group + lane;
                let bits = u16::from_le_bytes([row[2 * pos], row[2 * pos + 1]]);
                let weight = f32::from_bits(u32::from(bits) << 16);
                *sum = weight.mul_add(x[pos], *sum);
            }
        }
    }
    (0..8)
        .map(|i| (sums[0][i] + sums[1][i]) + (sums[2][i] + sums[3][i]))
        .sum()
}

/// Project each input with the packed matrix. The output for token `t` starts
/// at `offset + t * stride`; other fields in the output record are preserved.
pub(super) fn project_many(
    weights: &[u8],
    x: &[[f32; WIDTH]],
    out: &mut [f32],
    stride: usize,
    offset: usize,
) {
    assert_eq!(weights.len() % (WIDTH * 2), 0);
    let rows = weights.len() / (WIDTH * 2);
    if x.is_empty() || rows == 0 {
        return;
    }
    assert!(x.len() == 1 || stride >= rows);
    let out = &mut out[offset..];
    let last = (x.len() - 1).checked_mul(stride).unwrap();
    assert!(last <= out.len() && rows <= out.len() - last);
    #[cfg(target_arch = "x86_64")]
    if x.len() > 1 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    {
        for (p, panel) in x.chunks(16).enumerate() {
            // The dispatch and extent checks above cover all loads and stores.
            unsafe { project_panel_avx2(weights, panel, &mut out[p * 16 * stride..], stride) };
        }
        return;
    }
    for (t, input) in x.iter().enumerate() {
        project(weights, input, &mut out[t * stride..t * stride + rows]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn project_panel_avx2(weights: &[u8], x: &[[f32; WIDTH]], out: &mut [f32], stride: usize) {
    for (r, row) in weights.chunks_exact(2 * WIDTH).enumerate() {
        // Three tokens have twelve independent accumulation registers. Their
        // inputs share one conversion of each eight-weight BF16 vector.
        let mut t = 0;
        while t + 3 <= x.len() {
            unsafe { project_row_group::<3>(row, &x[t..], &mut out[t * stride + r..], stride) };
            t += 3;
        }
        match x.len() - t {
            2 => unsafe {
                project_row_group::<2>(row, &x[t..], &mut out[t * stride + r..], stride)
            },
            1 => unsafe {
                project_row_group::<1>(row, &x[t..], &mut out[t * stride + r..], stride)
            },
            _ => {}
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn project_row_group<const N: usize>(
    row: &[u8],
    x: &[[f32; WIDTH]],
    out: &mut [f32],
    stride: usize,
) {
    use std::arch::x86_64::*;
    let mut sums = [[_mm256_setzero_ps(); N]; 4];
    for i in (0..WIDTH).step_by(32) {
        for (j, group) in sums.iter_mut().enumerate() {
            let pos = i + 8 * j;
            let packed = unsafe { _mm_loadu_si128(row.as_ptr().add(2 * pos).cast()) };
            let weights =
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(packed)));
            for (accum, token) in group.iter_mut().zip(&x[..N]) {
                let input = unsafe { _mm256_loadu_ps(token.as_ptr().add(pos)) };
                *accum = _mm256_fmadd_ps(weights, input, *accum);
            }
        }
    }
    for t in 0..N {
        out[t * stride] = unsafe { reduce_avx2(sums.map(|group| group[t])) };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reduce_avx2(sums: [std::arch::x86_64::__m256; 4]) -> f32 {
    use std::arch::x86_64::*;
    let acc = _mm256_add_ps(
        _mm256_add_ps(sums[0], sums[1]),
        _mm256_add_ps(sums[2], sums[3]),
    );
    let mut lanes = [0.0; 8];
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    lanes.iter().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn project_avx2(weights: &[u8], x: &[f32; WIDTH], output: &mut [f32]) {
    use std::arch::x86_64::*;
    for (row, y) in weights.chunks_exact(WIDTH * 2).zip(output) {
        let mut sums = [_mm256_setzero_ps(); 4];
        for i in (0..WIDTH).step_by(32) {
            for (j, accum) in sums.iter_mut().enumerate() {
                let pos = i + 8 * j;
                // WIDTH is divisible by 32; these are the eight inputs at pos.
                let (packed, inputs) = unsafe {
                    (
                        _mm_loadu_si128(row.as_ptr().add(2 * pos).cast()),
                        _mm256_loadu_ps(x.as_ptr().add(pos)),
                    )
                };
                let floats =
                    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(packed)));
                *accum = _mm256_fmadd_ps(floats, inputs, *accum);
            }
        }
        *y = unsafe { reduce_avx2(sums) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_matches_single_tokens_and_leaves_other_fields_untouched() {
        let mut state = 0x74a1_ed09_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(0x3f80_0000 | (state >> 9)) - 1.5
        };
        let rows = 7;
        let weights: Vec<u8> = (0..rows * WIDTH)
            .flat_map(|_| ((next().to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let x: Vec<_> = (0..33).map(|_| std::array::from_fn(|_| next())).collect();
        let sentinel = f32::from_bits(0x7fc0_beef);
        for n in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33] {
            let stride = rows + 5;
            let offset = 3;
            let mut expected = vec![sentinel; n * stride + 4];
            let mut got = expected.clone();
            for (t, input) in x[..n].iter().enumerate() {
                let start = offset + t * stride;
                project(&weights, input, &mut expected[start..start + rows]);
            }
            project_many(&weights, &x[..n], &mut got, stride, offset);
            for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "batch {n}, output index {i}");
            }
        }
        let mut single = vec![0.0; rows];
        project(&weights, &x[0], &mut single);
        for (row, y) in weights.chunks_exact(WIDTH * 2).zip(single) {
            assert_eq!(project_row_scalar(row, &x[0]).to_bits(), y.to_bits());
        }
        let mut empty = [sentinel];
        project_many(&[], &x, &mut empty, 0, usize::MAX);
        assert_eq!(empty[0].to_bits(), sentinel.to_bits());
    }
}
