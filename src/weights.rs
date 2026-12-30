//! Borrowed GGUF-v3 directory and stored-weight FP32 projections for Qwen text models.
mod q8;
pub use q8::{Q8Input, Q8Rows};

use crate::format::{header, invalid};
use half::f16;
use std::io::{Error, Result};

const IQ4: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[derive(Clone, Copy, Debug)]
struct Entry<'a> {
    name: &'a str,
    shape: [usize; 4],
    rank: usize,
    shard: usize,
    kind: u32,
    row_bytes: usize,
    start: usize,
    end: usize,
}

pub struct Weights<'a> {
    device: Option<&'a crate::device::Device>,
    files: Vec<&'a [u8]>,
    entries: Vec<Entry<'a>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Tensor<'a> {
    device: Option<&'a crate::device::Device>,
    data: &'a [u8],
    entry: Entry<'a>,
}

fn geometry(kind: u32) -> Result<(usize, usize)> {
    Ok(match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        6 => (32, 22),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        21 => (256, 110),
        23 => (256, 136),
        39 => (32, 17),
        _ => return Err(invalid("unsupported GGUF tensor encoding")),
    })
}

impl<'a> Weights<'a> {
    /// Index the installed model's tensor encodings. Each validated extent borrows the caller's mapping.
    pub fn open(file: &'a [u8]) -> Result<Self> {
        let (mut c, nt, nk) = header(file)?;
        if nt > (file.len() - c.pos) / 32 {
            return Err(invalid("GGUF tensor count exceeds header capacity"));
        }
        let mut alignment = 32;
        let mut found_alignment = false;
        for _ in 0..nk {
            let name = c.string()?;
            let kind = c.u32()?;
            if name == "general.alignment" {
                if kind != 4 || found_alignment {
                    return Err(invalid("invalid GGUF alignment metadata"));
                }
                alignment = c.u32()? as usize;
                found_alignment = true;
            } else {
                c.skip(kind)?;
            }
        }
        if !alignment.is_power_of_two() {
            return Err(invalid("invalid GGUF alignment"));
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(nt).map_err(Error::other)?;
        for _ in 0..nt {
            let name = c.string()?;
            let rank = c.u32()? as usize;
            if name.is_empty() || !(1..=4).contains(&rank) {
                return Err(invalid("invalid GGUF tensor name or rank"));
            }
            let mut shape = [1; 4];
            for d in &mut shape[..rank] {
                *d = c.count()?;
                if *d == 0 {
                    return Err(invalid("zero GGUF tensor dimension"));
                }
            }
            let kind = c.u32()?;
            let start = c.count()?;
            let (block, size) = geometry(kind)?;
            if !shape[0].is_multiple_of(block) || !start.is_multiple_of(alignment) {
                return Err(invalid("misaligned GGUF row or tensor offset"));
            }
            let row_bytes = (shape[0] / block)
                .checked_mul(size)
                .ok_or_else(|| invalid("GGUF row size overflow"))?;
            let bytes = shape[1..rank]
                .iter()
                .try_fold(row_bytes, |n, &d| n.checked_mul(d))
                .ok_or_else(|| invalid("GGUF tensor size overflow"))?;
            let end = start
                .checked_add(bytes)
                .ok_or_else(|| invalid("GGUF tensor offset overflow"))?;
            entries.push(Entry {
                name,
                rank,
                shard: 0,
                shape,
                kind,
                row_bytes,
                start,
                end,
            });
        }
        let base = c
            .pos
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| invalid("GGUF data offset overflow"))?;
        let data = file
            .get(base..)
            .ok_or_else(|| invalid("truncated GGUF data"))?;
        entries.sort_unstable_by_key(|e| e.start);
        let mut end = 0;
        for entry in &entries {
            if entry.start < end || entry.end > data.len() {
                return Err(invalid("overlapping or truncated GGUF tensor"));
            }
            end = entry.end;
        }
        entries.sort_unstable_by_key(|e| e.name);
        if entries.windows(2).any(|v| v[0].name == v[1].name) {
            return Err(invalid("duplicate GGUF tensor name"));
        }
        Ok(Self {
            files: vec![data],
            entries,
            device: None,
        })
    }

    pub(crate) fn open_set<T: AsRef<[u8]>>(files: &'a [T]) -> Result<Self> {
        let (first, rest) = files
            .split_first()
            .ok_or_else(|| invalid("missing GGUF shards"))?;
        let mut set = Self::open(first.as_ref())?;
        for file in rest {
            let mut part = Self::open(file.as_ref())?;
            for entry in &mut part.entries {
                entry.shard = set.files.len();
            }
            set.files.append(&mut part.files);
            set.entries.append(&mut part.entries);
        }
        if !rest.is_empty() || set.entries.iter().all(|e| e.rank == 4) {
            // Four-dimensional GGUF exporters pad vectors, matrices and
            // expert banks with trailing singleton axes.
            for e in &mut set.entries {
                if e.rank == 4 {
                    while e.rank > 1 && e.shape[e.rank - 1] == 1 {
                        e.rank -= 1;
                    }
                }
            }
            set.entries.sort_unstable_by_key(|e| e.name);
            if set.entries.windows(2).any(|v| v[0].name == v[1].name) {
                return Err(invalid("duplicate GGUF tensor across shards"));
            }
        }
        Ok(set)
    }

    pub(crate) fn on_device(mut self, device: Option<&'a crate::device::Device>) -> Self {
        self.device = device;
        self
    }

    pub(crate) fn layouts(&self) -> impl Iterator<Item = (&str, &[usize], usize)> {
        self.entries
            .iter()
            .map(|e| (e.name, &e.shape[..e.rank], e.end - e.start))
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor<'a>> {
        let i = self
            .entries
            .binary_search_by(|e| e.name.cmp(name))
            .map_err(|_| invalid("missing GGUF tensor"))?;
        let entry = self.entries[i];
        Ok(Tensor {
            device: self.device,
            data: &self.files[entry.shard][entry.start..entry.end],
            entry,
        })
    }
}

#[inline]
fn half(bytes: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}

#[inline]
fn scale_min(scales: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}

#[inline]
fn iq_scale(b: &[u8], group: usize) -> f32 {
    let high = (u16::from_le_bytes([b[2], b[3]]) >> (2 * group)) & 3;
    let low = (b[4 + group / 2] >> (4 * (group % 2))) & 15;
    (i32::from(low | ((high as u8) << 4)) - 32) as f32
}

fn decode_affine<const HIGH: bool>(bytes: &[u8], out: &mut [f32]) {
    let block = if HIGH { 176 } else { 144 };
    for (b, y) in bytes.chunks_exact(block).zip(out.chunks_exact_mut(256)) {
        let d = half(b);
        let m = half(&b[2..]);
        for (g, gy) in y.chunks_exact_mut(32).enumerate() {
            let (s, min) = scale_min(&b[4..16], g);
            let ds = d * f32::from(s);
            let dm = m * f32::from(min);
            let low = &b[block - 128 + (g / 2) * 32..];
            for (j, v) in gy.iter_mut().enumerate() {
                let mut q = (low[j] >> (4 * (g % 2))) & 15;
                if HIGH {
                    q |= ((b[16 + j] >> g) & 1) << 4;
                }
                *v = ds * f32::from(q) - dm;
            }
        }
    }
}

pub(crate) fn decode_q8_0(bytes: &[u8], out: &mut [f32]) {
    for (b, y) in bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = half(b);
        for (v, &q) in y.iter_mut().zip(&b[2..]) {
            *v = d * f32::from(q as i8);
        }
    }
}

// OCP MXFP4 stores a shared E8M0 exponent and two groups of 16 E2M1
// values. The integer table folds the half unit into the block scale.
const E2M1_X2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
#[inline]
fn mx_scale(exponent: u8) -> f32 {
    match exponent {
        0 | 1 => f32::from_bits(1 << (21 + u32::from(exponent))),
        255 => f32::NAN,
        _ => f32::from_bits(u32::from(exponent - 1) << 23),
    }
}

const IQ3S: [u32; 512] = include!("../kernels/iq3s.in");

pub(crate) fn decode(kind: u32, bytes: &[u8], out: &mut [f32]) {
    match kind {
        0 => {
            for (b, y) in bytes.chunks_exact(4).zip(out) {
                *y = f32::from_le_bytes(b.try_into().unwrap());
            }
        }
        1 => {
            for (b, y) in bytes.chunks_exact(2).zip(out) {
                *y = half(b);
            }
        }
        30 => {
            for (b, y) in bytes.chunks_exact(2).zip(out) {
                *y = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            }
        }
        2 => {
            // Q4_0 stores the first half of each block in the low nibbles.
            for (b, y) in bytes.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = half(b);
                for (i, &q) in b[2..].iter().enumerate() {
                    y[i] = d * f32::from((q & 15) as i8 - 8);
                    y[i + 16] = d * f32::from((q >> 4) as i8 - 8);
                }
            }
        }
        6 => {
            for (b, dst) in bytes.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
                let d = half(b);
                for (i, x) in dst.iter_mut().enumerate() {
                    let lo = (b[6 + i % 16] >> (4 * (i / 16))) & 15;
                    let hi = (b[2 + i / 8] >> (i % 8)) & 1;
                    *x = d * ((lo | (hi << 4)) as f32 - 16.);
                }
            }
        }
        21 => {
            for (b, dst) in bytes.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
                for (g, y) in dst.chunks_exact_mut(32).enumerate() {
                    let d = half(b) * (1 + 2 * ((b[106 + g / 2] >> (4 * (g % 2))) & 15)) as f32;
                    for (l, group) in y.chunks_exact_mut(4).enumerate() {
                        let code =
                            b[2 + g * 8 + l] as usize | (((b[66 + g] >> l) & 1) as usize) << 8;
                        let mask = b[74 + g * 4 + l / 2] >> (4 * (l % 2));
                        for (i, (v, q)) in
                            group.iter_mut().zip(IQ3S[code].to_le_bytes()).enumerate()
                        {
                            *v = d
                                * (if mask & (1 << i) != 0 {
                                    -(q as f32)
                                } else {
                                    q as f32
                                });
                        }
                    }
                }
            }
        }
        39 => {
            for (b, dst) in bytes.chunks_exact(17).zip(out.chunks_exact_mut(32)) {
                let scale = mx_scale(b[0]);
                for (i, &q) in b[1..].iter().enumerate() {
                    dst[i] = scale * f32::from(E2M1_X2[(q & 15) as usize]);
                    dst[i + 16] = scale * f32::from(E2M1_X2[(q >> 4) as usize]);
                }
            }
        }
        8 => decode_q8_0(bytes, out),
        12 => decode_affine::<false>(bytes, out),
        13 => decode_affine::<true>(bytes, out),
        14 => {
            for (b, y) in bytes.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                let d = half(&b[208..]);
                for (g, group) in y.chunks_exact_mut(32).enumerate() {
                    let low = &b[64 * (g / 4) + 32 * (g % 2)..];
                    let high = &b[128 + 32 * (g / 4)..];
                    for (half, dst) in group.chunks_exact_mut(16).enumerate() {
                        let scale = d * f32::from(b[192 + 2 * g + half] as i8);
                        for (j, x) in dst.iter_mut().enumerate() {
                            let i = 16 * half + j;
                            let lo = (low[i] >> (4 * ((g / 2) % 2))) & 15;
                            let hi = (high[i] >> (2 * (g % 4))) & 3;
                            *x = scale * f32::from((lo | (hi << 4)) as i8 - 32);
                        }
                    }
                }
            }
        }
        23 => {
            for (b, y) in bytes.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
                let d = half(b);
                for (g, gy) in y.chunks_exact_mut(32).enumerate() {
                    let ds = d * iq_scale(b, g);
                    for (j, &q) in b[8 + 16 * g..8 + 16 * (g + 1)].iter().enumerate() {
                        gy[j] = ds * f32::from(IQ4[(q & 15) as usize]);
                        gy[j + 16] = ds * f32::from(IQ4[(q >> 4) as usize]);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Consecutive results for (matrix, output width, input suffix length).
/// Each map keeps its original batch shape, including a partial sparse tail.
pub(crate) fn attention<const N: usize>(
    input: &[f32],
    maps: [(&Tensor<'_>, usize, usize); N],
) -> Result<Vec<f32>> {
    let mut result = vec![0.; maps.iter().map(|(_, w, n)| w * n).sum()];
    if let Some(gpu) = maps[0].0.device()
        && maps
            .iter()
            .all(|(t, _, _)| t.device().is_some_and(|g| std::ptr::eq(gpu, g)))
        && gpu.cached_attention(input, &maps.map(|(t, w, n)| (t.bank(), w, n)), &mut result)?
    {
        return Ok(result);
    }
    let mut at = 0;
    for (t, width, batch) in maps {
        if batch != 0 {
            let count = width * batch;
            t.project_many(
                &input[input.len() - batch * t.dims()[0]..],
                0,
                width,
                &mut result[at..at + count],
            )?;
            at += count;
        }
    }
    Ok(result)
}

// A CPU-only bank may be borrowed by several Rayon workers. No CUDA
// context or mutable device cache crosses the thread boundary.
#[derive(Clone, Copy)]
pub(crate) struct HostBank<'a> {
    data: &'a [u8],
    entry: Entry<'a>,
}
impl HostBank<'_> {
    pub(crate) fn project(&self, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
        let t = Tensor {
            data: self.data,
            entry: self.entry,
            device: None,
        };
        let [width, rows, count, ..] = self.entry.shape;
        if expert >= count {
            return Err(invalid("bad expert index"));
        }
        let mut out = vec![0.; rows * (x.len() / width)];
        t.project_many(x, expert * rows, rows, &mut out)?;
        Ok(out)
    }
}

impl<'a> Tensor<'a> {
    pub(crate) fn host_bank(&self) -> HostBank<'a> {
        HostBank {
            data: self.data,
            entry: self.entry,
        }
    }

    pub(crate) fn on_device(mut self, device: &'a crate::device::Device) -> Self {
        self.device = Some(device);
        self
    }

    pub(crate) fn on_host(mut self) -> Self {
        self.device = None;
        self
    }

    pub(crate) fn device(&self) -> Option<&'a crate::device::Device> {
        self.device
    }
    pub(crate) fn bank(&self) -> crate::device::ExpertBank<'a> {
        crate::device::ExpertBank {
            data: self.data,
            kind: self.entry.kind,
            width: self.entry.shape[0],
            stride: self.entry.row_bytes,
            rows: self.entry.shape[1],
        }
    }
    /// GGML file order, with the contiguous input width first.
    pub(crate) fn first_rows(mut self, count: usize) -> Result<Self> {
        if self.entry.rank != 2 || count == 0 || count > self.entry.shape[1] {
            return Err(invalid("bad GGUF row prefix"));
        }
        let bytes = count * self.entry.row_bytes;
        self.data = &self.data[..bytes];
        self.entry.shape[1] = count;
        self.entry.end = self.entry.start + bytes;
        Ok(self)
    }

    pub fn dims(&self) -> &[usize] {
        &self.entry.shape[..self.entry.rank]
    }

    /// For [input, output, experts], row = expert * output + output_index.
    pub fn row(&self, flat_output_row: usize, out: &mut [f32]) -> Result<()> {
        if out.len() != self.entry.shape[0]
            || flat_output_row >= self.data.len() / self.entry.row_bytes
        {
            return Err(invalid("invalid GGUF row or output width"));
        }
        let start = flat_output_row * self.entry.row_bytes;
        decode(
            self.entry.kind,
            &self.data[start..start + self.entry.row_bytes],
            out,
        );
        Ok(())
    }

    pub(crate) fn gather(&self, ids: &[u32], out: &mut [f32]) -> Result<crate::Reads> {
        crate::gather::embeddings(
            self.data,
            self.entry.row_bytes,
            ids,
            out,
            self.entry.shape[0],
            |src, dst| decode(self.entry.kind, src, dst),
        )
    }

    pub fn project(&self, x: &[f32], first_row: usize, output: &mut [f32]) -> Result<()> {
        if x.len() != self.entry.shape[0] {
            return Err(invalid("invalid projection input width"));
        }
        self.project_many(x, first_row, output.len(), output)
    }

    /// Token-major input/output panels over the same consecutive flattened rows.
    pub fn project_many(
        &self,
        inputs: &[f32],
        first_row: usize,
        outputs_per_input: usize,
        output: &mut [f32],
    ) -> Result<()> {
        let width = self.entry.shape[0];
        let batch = inputs.len() / width;
        if !inputs.len().is_multiple_of(width)
            || batch.checked_mul(outputs_per_input) != Some(output.len())
            || first_row
                .checked_add(outputs_per_input)
                .is_none_or(|end| end > self.data.len() / self.entry.row_bytes)
        {
            return Err(invalid("invalid GGUF projection dimensions or row range"));
        }
        if output.is_empty() {
            return Ok(());
        }
        let packed = &self.data[first_row * self.entry.row_bytes
            ..(first_row + outputs_per_input) * self.entry.row_bytes];
        if let Some(gpu) = self.device
            && gpu.project(
                self.entry.kind,
                packed,
                width,
                self.entry.row_bytes,
                self.entry.rank == 3,
                inputs,
                output,
            )?
        {
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if width.is_multiple_of(32)
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            // Validated extents, whole 32-lane groups, and host ISA dispatch.
            let kind = self.entry.kind;
            let stride = self.entry.row_bytes;
            let project = |data: &[u8], target: &mut [f32]| unsafe {
                packed::project(kind, data, stride, width, inputs, target)
            };
            if packed.len() >= 512 * 1024
                && outputs_per_input >= 128
                && rayon::current_thread_index().is_none()
            {
                // Divide only between output rows, preserving every dot product.
                use rayon::prelude::*;
                let rows = outputs_per_input.div_ceil(rayon::current_num_threads().min(8));
                let chunks = packed.par_chunks(rows * stride);
                if batch == 1 {
                    chunks
                        .zip(output.par_chunks_mut(rows))
                        .for_each(|(data, y)| project(data, y));
                } else {
                    let stripes: Vec<_> = chunks
                        .map(|data| {
                            let mut y = vec![0.; batch * (data.len() / stride)];
                            project(data, &mut y);
                            y
                        })
                        .collect();
                    for (i, stripe) in stripes.iter().enumerate() {
                        let n = stripe.len() / batch;
                        for (dst, src) in output
                            .chunks_exact_mut(outputs_per_input)
                            .zip(stripe.chunks_exact(n))
                        {
                            dst[i * rows..i * rows + n].copy_from_slice(src);
                        }
                    }
                }
            } else {
                project(packed, output);
            }
            return Ok(());
        }
        let mut values = vec![0.0; width];
        for (r, row) in packed.chunks_exact(self.entry.row_bytes).enumerate() {
            decode(self.entry.kind, row, &mut values);
            for (x, y) in inputs
                .chunks_exact(width)
                .zip(output.chunks_exact_mut(outputs_per_input))
            {
                let mut sums = [0.0f32; 32];
                for (i, (&w, &v)) in values.iter().zip(x).enumerate() {
                    sums[i % 32] = w.mul_add(v, sums[i % 32]);
                }
                y[r] = (0..8)
                    .map(|i| (sums[i] + sums[8 + i]) + (sums[16 + i] + sums[24 + i]))
                    .sum();
            }
        }
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
mod packed {
    use super::{IQ4, iq_scale, scale_min};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "f16c")]
    unsafe fn h(b: &[u8]) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
            u16::from_le_bytes([b[0], b[1]]),
        ))))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn codes(v: __m128i) -> [__m256; 2] {
        [
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v))),
        ]
    }

    /// Emit four FP32 vectors in contiguous file-lane order.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn visit<const K: u32>(row: &[u8], mut emit: impl FnMut([__m256; 4])) {
        unsafe {
            if K == 8 {
                for b in row.chunks_exact(34) {
                    let d = _mm256_set1_ps(h(b));
                    let [a, b1] = codes(_mm_loadu_si128(b.as_ptr().add(2).cast()));
                    let [c, e] = codes(_mm_loadu_si128(b.as_ptr().add(18).cast()));
                    emit([a, b1, c, e].map(|x| _mm256_mul_ps(x, d)));
                }
            } else if K == 2 {
                let nibble = _mm_set1_epi8(15);
                let bias = _mm_set1_epi8(8);
                for b in row.chunks_exact(18) {
                    let d = _mm256_set1_ps(h(b));
                    let q = _mm_loadu_si128(b.as_ptr().add(2).cast());
                    let [a, b1] = codes(_mm_sub_epi8(_mm_and_si128(q, nibble), bias));
                    let [c, e] = codes(_mm_sub_epi8(
                        _mm_and_si128(_mm_srli_epi16::<4>(q), nibble),
                        bias,
                    ));
                    emit([a, b1, c, e].map(|x| _mm256_mul_ps(x, d)));
                }
            } else if K == 6 || K == 21 {
                // Expand each bit of four sign bytes (or the Q5 high-bit
                // plane) into a byte mask in the original lane order.
                let broadcast = _mm256_setr_epi8(
                    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
                    3, 3, 3, 3, 3, 3,
                );
                let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
                let mask = |word: &[u8]| {
                    let word = _mm256_set1_epi32(i32::from_le_bytes(word[..4].try_into().unwrap()));
                    _mm256_cmpeq_epi8(
                        _mm256_and_si256(_mm256_shuffle_epi8(word, broadcast), bits),
                        bits,
                    )
                };
                let lanes = |q: __m256i, d: f32| {
                    let [a, b] = codes(_mm256_castsi256_si128(q));
                    let [c, e] = codes(_mm256_extracti128_si256::<1>(q));
                    [a, b, c, e].map(|x| _mm256_mul_ps(x, _mm256_set1_ps(d)))
                };
                if K == 6 {
                    for b in row.chunks_exact(22) {
                        let q = _mm_loadu_si128(b.as_ptr().add(6).cast());
                        let lo = _mm256_and_si256(
                            _mm256_set_m128i(_mm_srli_epi16::<4>(q), q),
                            _mm256_set1_epi8(15),
                        );
                        let sub = _mm256_andnot_si256(mask(&b[2..]), _mm256_set1_epi8(16));
                        emit(lanes(_mm256_sub_epi8(lo, sub), h(b)));
                    }
                } else {
                    let flags = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
                    for b in row.chunks_exact(110) {
                        let scale = h(b);
                        for g in 0..8 {
                            let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                b.as_ptr().add(2 + 8 * g).cast(),
                            ));
                            let hi = _mm256_and_si256(flags, _mm256_set1_epi32(b[66 + g] as i32));
                            let code = _mm256_or_si256(
                                lo,
                                _mm256_and_si256(
                                    _mm256_cmpeq_epi32(hi, flags),
                                    _mm256_set1_epi32(256),
                                ),
                            );
                            // Every index contains exactly one high bit and eight low bits.
                            let q = _mm256_i32gather_epi32::<4>(super::IQ3S.as_ptr().cast(), code);
                            let sign = _mm256_or_si256(mask(&b[74 + g * 4..]), _mm256_set1_epi8(1));
                            let d =
                                scale * (1 + 2 * ((b[106 + g / 2] >> (4 * (g % 2))) & 15)) as f32;
                            emit(lanes(_mm256_sign_epi8(q, sign), d));
                        }
                    }
                }
            } else if K == 39 {
                let table = _mm_loadu_si128(super::E2M1_X2.as_ptr().cast());
                let mask = _mm_set1_epi8(15);
                for b in row.chunks_exact(17) {
                    let q = _mm_loadu_si128(b.as_ptr().add(1).cast());
                    let [a, b1] = codes(_mm_shuffle_epi8(table, _mm_and_si128(q, mask)));
                    let [c, e] = codes(_mm_shuffle_epi8(
                        table,
                        _mm_and_si128(_mm_srli_epi16::<4>(q), mask),
                    ));
                    let d = _mm256_set1_ps(super::mx_scale(b[0]));
                    emit([a, b1, c, e].map(|x| _mm256_mul_ps(x, d)));
                }
            } else if K == 23 {
                let table = _mm_loadu_si128(IQ4.as_ptr().cast());
                let mask = _mm_set1_epi8(15);
                for b in row.chunks_exact(136) {
                    let d = h(b);
                    for g in 0..8 {
                        let q = _mm_loadu_si128(b.as_ptr().add(8 + g * 16).cast());
                        let [a, b1] = codes(_mm_shuffle_epi8(table, _mm_and_si128(q, mask)));
                        let [c, e] = codes(_mm_shuffle_epi8(
                            table,
                            _mm_and_si128(_mm_srli_epi16::<4>(q), mask),
                        ));
                        let scale = _mm256_set1_ps(d * iq_scale(b, g));
                        emit([a, b1, c, e].map(|x| _mm256_mul_ps(x, scale)));
                    }
                }
            } else if K == 12 || K == 13 {
                let nibble = _mm_set1_epi8(15);
                let block = if K == 13 { 176 } else { 144 };
                for b in row.chunks_exact(block) {
                    let d = h(b);
                    let min = h(&b[2..]);
                    for g in 0..8 {
                        let (sc, m) = scale_min(&b[4..16], g);
                        let scale = _mm256_set1_ps(d * f32::from(sc));
                        let shift = _mm256_set1_ps(min * f32::from(m));
                        let bit = _mm_set1_epi8((1_u8 << g) as i8);
                        let mut w = [_mm256_setzero_ps(); 4];
                        for i in 0..2 {
                            let q = _mm_loadu_si128(
                                b.as_ptr().add(block - 128 + 32 * (g / 2) + 16 * i).cast(),
                            );
                            let low = _mm_and_si128(
                                if g % 2 == 0 {
                                    q
                                } else {
                                    _mm_srli_epi16::<4>(q)
                                },
                                nibble,
                            );
                            let q = if K == 13 {
                                let mask = _mm_loadu_si128(b.as_ptr().add(16 + 16 * i).cast());
                                let zero =
                                    _mm_cmpeq_epi8(_mm_and_si128(mask, bit), _mm_setzero_si128());
                                _mm_or_si128(low, _mm_andnot_si128(zero, _mm_set1_epi8(16)))
                            } else {
                                low
                            };
                            let pair = codes(q);
                            for j in 0..2 {
                                w[2 * i + j] = _mm256_sub_ps(_mm256_mul_ps(pair[j], scale), shift);
                            }
                        }
                        emit(w);
                    }
                }
            } else if K == 14 {
                let nibble = _mm_set1_epi8(15);
                let two = _mm_set1_epi8(3);
                for b in row.chunks_exact(210) {
                    let d = h(&b[208..]);
                    for g in 0..8 {
                        let mut w = [_mm256_setzero_ps(); 4];
                        for i in 0..2 {
                            let ql = _mm_loadu_si128(
                                b.as_ptr().add(64 * (g / 4) + 32 * (g % 2) + 16 * i).cast(),
                            );
                            let qh =
                                _mm_loadu_si128(b.as_ptr().add(128 + 32 * (g / 4) + 16 * i).cast());
                            let low = _mm_and_si128(
                                if (g / 2) % 2 == 0 {
                                    ql
                                } else {
                                    _mm_srli_epi16::<4>(ql)
                                },
                                nibble,
                            );
                            let high = match g % 4 {
                                0 => qh,
                                1 => _mm_srli_epi16::<2>(qh),
                                2 => _mm_srli_epi16::<4>(qh),
                                _ => _mm_srli_epi16::<6>(qh),
                            };
                            let levels =
                                _mm_or_si128(low, _mm_slli_epi16::<4>(_mm_and_si128(high, two)));
                            let pair = codes(_mm_sub_epi8(levels, _mm_set1_epi8(32)));
                            let ds = _mm256_set1_ps(d * f32::from(b[192 + 2 * g + i] as i8));
                            w[2 * i] = _mm256_mul_ps(ds, pair[0]);
                            w[2 * i + 1] = _mm256_mul_ps(ds, pair[1]);
                        }
                        emit(w);
                    }
                }
            } else if K == 0 {
                for b in row.chunks_exact(128) {
                    emit(std::array::from_fn(|i| {
                        _mm256_loadu_ps(b.as_ptr().add(32 * i).cast())
                    }));
                }
            } else {
                for b in row.chunks_exact(64) {
                    emit(std::array::from_fn(|i| {
                        let v = _mm_loadu_si128(b.as_ptr().add(16 * i).cast());
                        if K == 1 {
                            _mm256_cvtph_ps(v)
                        } else {
                            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v)))
                        }
                    }));
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn reduce(a: [__m256; 4]) -> f32 {
        let sum = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
        let mut lanes = [0.0; 8];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
        lanes.iter().sum()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn group<const K: u32, const N: usize>(
        row: &[u8],
        width: usize,
        x: &[f32],
        out: &mut [f32],
        stride: usize,
    ) {
        let mut acc = [[_mm256_setzero_ps(); 4]; N];
        let mut at = 0;
        unsafe {
            visit::<K>(row, |w| {
                for (t, sums) in acc.iter_mut().enumerate() {
                    for (j, sum) in sums.iter_mut().enumerate() {
                        let xv = _mm256_loadu_ps(x.as_ptr().add(t * width + at + 8 * j));
                        *sum = _mm256_fmadd_ps(w[j], xv, *sum);
                    }
                }
                at += 32;
            });
            for t in 0..N {
                out[t * stride] = reduce(acc[t]);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn widened<const N: usize>(values: &[f32], x: &[f32], out: &mut [f32], stride: usize) {
        let width = values.len();
        let mut acc = [[_mm256_setzero_ps(); 4]; N];
        for p in (0..width).step_by(32) {
            for j in [0, 1, 2, 3] {
                unsafe {
                    let w = _mm256_loadu_ps(values.as_ptr().add(p + 8 * j));
                    for (t, sums) in acc.iter_mut().enumerate() {
                        let xv = _mm256_loadu_ps(x.as_ptr().add(t * width + p + 8 * j));
                        sums[j] = _mm256_fmadd_ps(w, xv, sums[j]);
                    }
                }
            }
        }
        for t in 0..N {
            out[t * stride] = unsafe { reduce(acc[t]) };
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn rows<const K: u32>(
        packed: &[u8],
        row_bytes: usize,
        width: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let stride = packed.len() / row_bytes;
        let batch = x.len() / width;
        let mut scratch = if batch > 3 {
            vec![0.0; width]
        } else {
            Vec::new()
        };
        for (r, row) in packed.chunks_exact(row_bytes).enumerate() {
            unsafe {
                match batch {
                    1 => group::<K, 1>(row, width, x, &mut out[r..], stride),
                    2 => group::<K, 2>(row, width, x, &mut out[r..], stride),
                    3 => group::<K, 3>(row, width, x, &mut out[r..], stride),
                    _ => {
                        // Hold one widened row in L1 for larger panels. This bounds scratch
                        // by row width regardless of tensor size and prompt length.
                        let mut at = 0;
                        visit::<K>(row, |w| {
                            for (j, v) in w.into_iter().enumerate() {
                                _mm256_storeu_ps(scratch.as_mut_ptr().add(at + 8 * j), v);
                            }
                            at += 32;
                        });
                        for (g, inputs) in x.chunks(3 * width).enumerate() {
                            let target = &mut out[g * 3 * stride + r..];
                            match inputs.len() / width {
                                3 => widened::<3>(&scratch, inputs, target, stride),
                                2 => widened::<2>(&scratch, inputs, target, stride),
                                _ => widened::<1>(&scratch, inputs, target, stride),
                            }
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn project(
        kind: u32,
        data: &[u8],
        row_bytes: usize,
        width: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        unsafe {
            match kind {
                0 => rows::<0>(data, row_bytes, width, x, out),
                1 => rows::<1>(data, row_bytes, width, x, out),
                2 => rows::<2>(data, row_bytes, width, x, out),
                6 => rows::<6>(data, row_bytes, width, x, out),
                21 => rows::<21>(data, row_bytes, width, x, out),
                8 => rows::<8>(data, row_bytes, width, x, out),
                12 => rows::<12>(data, row_bytes, width, x, out),
                14 => rows::<14>(data, row_bytes, width, x, out),
                13 => rows::<13>(data, row_bytes, width, x, out),
                23 => rows::<23>(data, row_bytes, width, x, out),
                30 => rows::<30>(data, row_bytes, width, x, out),
                39 => rows::<39>(data, row_bytes, width, x, out),
                _ => unreachable!(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(entries: &[(&str, &[u64], u32, u64)], payload: &[u8]) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend((entries.len() as u64).to_le_bytes());
        bytes.extend(0_u64.to_le_bytes());
        for &(name, dims, kind, offset) in entries {
            bytes.extend((name.len() as u64).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(kind.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(payload);
        bytes
    }

    #[test]
    fn split_mxfp4_checks_shards_nibbles_and_projection() -> Result<()> {
        let header = fixture(&[("norm", &[1], 0, 0)], &1f32.to_le_bytes());
        let mut blocks = Vec::new();
        for exponent in [127, 128] {
            blocks.push(exponent);
            blocks.extend((0..16).map(|i| i | ((15 - i) << 4)));
        }
        let bank = fixture(&[("bank", &[32, 1, 2], 39, 0)], &blocks);
        assert!(Weights::open_set(&[&header, &header]).is_err());
        assert!(Weights::open_set(&[&header[..], &bank[..bank.len() - 1]]).is_err());
        let files = [header, bank];
        let set = Weights::open_set(&files)?;
        let t = set.tensor("bank")?;
        let mut row = [0.; 32];
        t.row(0, &mut row)?;
        assert_eq!(&row[0..8], &[0., 0.5, 1., 1.5, 2., 3., 4., 6.]);
        assert_eq!(&row[16..20], &[-6., -4., -3., -2.]);
        let mut x = [0.; 32];
        x[1] = 1.;
        x[16] = 1.;
        let mut y = [0.; 2];
        t.project(&x, 0, &mut y)?;
        assert_eq!(y, [-5.5, -11.]);
        Ok(())
    }

    #[test]
    fn iq3s_and_q5_0_high_bits_match_panel_projection() -> Result<()> {
        for (kind, width, bytes) in [(6, 32, 22), (21, 256, 110)] {
            let mut payload = (0..bytes * 2)
                .map(|i| (i * 73 + 52) as u8)
                .collect::<Vec<_>>();
            for b in payload.chunks_exact_mut(bytes) {
                b[..2].copy_from_slice(&f16::from_f32(-0.25).to_le_bytes());
            }
            let file = fixture(&[("w", &[width as u64, 2], kind, 0)], &payload);
            let t = Weights::open(&file)?.tensor("w")?;
            let mut x = vec![0.; width * width];
            for k in 0..width {
                x[k * width + k] = 1.;
            }
            let mut out = vec![0.; 2 * width];
            t.project_many(&x, 0, 2, &mut out)?;
            for i in 0..2 {
                let mut y = vec![0.; width];
                t.row(i, &mut y)?;
                for (lane, &v) in y.iter().enumerate() {
                    assert_eq!(v, out[lane * 2 + i]);
                }
            }
        }
        let mut block = [0u8; 110];
        block[..2].copy_from_slice(&f16::from_f32(1.).to_le_bytes());
        block[2] = 1;
        block[74] = 5;
        block[106] = 0x21;
        let mut y = [0.; 256];
        decode(21, &block, &mut y);
        assert_eq!(&y[..4], &[-9., 3., -3., 3.]);
        assert_eq!(y[32], 5.);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn iq3s_and_q5_0_cuda_match_host() -> Result<()> {
        let device = crate::device::Device::new(0, 16 << 20)?;
        for (kind, block, size) in [
            (2, 32, 18),
            (6, 32, 22),
            (12, 256, 144),
            (14, 256, 210),
            (21, 256, 110),
            (23, 256, 136),
        ] {
            let mut bytes = (0..128 * 256 / block * size)
                .map(|i| (i * 53 + i / 5 + 1) as u8)
                .collect::<Vec<_>>();
            for (i, b) in bytes.chunks_exact_mut(size).enumerate() {
                let at = if kind == 14 { 208 } else { 0 };
                b[at..at + 2].copy_from_slice(&f16::from_f32((i % 19) as f32 / 100.).to_le_bytes());
                if kind == 12 {
                    b[2..4].copy_from_slice(&f16::from_f32(0.015).to_le_bytes());
                }
            }
            let file = fixture(&[("w", &[256, 128], kind, 0)], &bytes);
            let tensor = Weights::open(&file)?.tensor("w")?;
            let before = device.stats().launches;
            for count in [1, 5, 16] {
                let x = (0..count * 256)
                    .map(|i| ((i * 13 % 41) as f32 - 20.) / 7.)
                    .collect::<Vec<_>>();
                let mut host = vec![0.; 128 * count];
                let mut gpu = host.clone();
                tensor.project_many(&x, 0, 128, &mut host)?;
                tensor
                    .on_device(&device)
                    .project_many(&x, 0, 128, &mut gpu)?;
                assert_eq!(host, gpu, "kind {kind}, batch {count}");
            }
            assert!(device.stats().launches >= before + 3);
            // The next GGUF can reuse this allocation and byte count
            // (Q4_0 and Q4_K). Retire the old mapping before dropping it.
            device.release_weight_copies();
        }
        Ok(())
    }
    #[test]
    fn q4_0_signed_halves_and_negative_scales_match_panel_projection() -> Result<()> {
        let mut bytes = Vec::new();
        for d in [-0.5, 0.25] {
            bytes.extend(f16::from_f32(d).to_le_bytes());
            bytes.extend((0..16u8).map(|i| i | ((15 - i) << 4)));
        }
        let gguf = fixture(&[("draft", &[32, 2], 2, 0)], &bytes);
        let t = Weights::open(&gguf)?.tensor("draft")?;
        let mut inputs = vec![0.; 32 * 32];
        for i in 0..32 {
            inputs[33 * i] = 1.;
        }
        let mut out = [0.; 64];
        t.project_many(&inputs, 0, 2, &mut out)?;
        for (r, d) in [-0.5, 0.25].into_iter().enumerate() {
            let mut row = [0.; 32];
            t.row(r, &mut row)?;
            for (i, x) in row.iter().enumerate() {
                let q = if i < 16 { i } else { 31 - i };
                assert_eq!(*x, (q as f32 - 8.) * d);
                assert_eq!(*x, out[2 * i + r]);
            }
        }
        Ok(())
    }

    #[test]
    fn complete_loss_refinement_recenters_large_equal_scores() {
        let bytes = (0..2 * 32)
            .flat_map(|_| {
                let mut block = [64_u8; 34];
                block[..2].copy_from_slice(&f16::from_f32(32768.).to_bits().to_le_bytes());
                block
            })
            .collect::<Vec<_>>();
        let gguf = fixture(&[("head", &[1024, 2], 8, 0)], &bytes);
        let head = Weights::open(&gguf).unwrap().tensor("head").unwrap();
        let table = crate::loss::LossTable::new();
        for value in [-4194304.0, 4194304.0] {
            let interval = table
                .token_loss_until(&head, &vec![value; 1024], 0, 1e-12, 2)
                .unwrap();
            assert_eq!(interval.canonical_rows, 2);
            assert!(
                interval.lower_nats <= std::f64::consts::LN_2
                    && interval.upper_nats >= std::f64::consts::LN_2
            );
            assert!(interval.upper_nats - interval.lower_nats < 1e-12);
        }
        let one = table.from_scores(&[f32::MAX], 0).unwrap();
        assert_eq!((one.lower_nats, one.upper_nats), (0.0, 0.0));
    }

    #[test]
    fn exact_greedy_recovers_a_quantized_tie_and_preserves_first_equal_maximum() {
        let mut payload = Vec::new();
        for row in 0..1027 {
            payload.extend_from_slice(&0x3c00_u16.to_le_bytes());
            let mut codes = [0_u8; 32];
            codes[0] = if row < 1023 { 0 } else { 1 };
            codes[1] = if row >= 1024 { 1 } else { 0 };
            codes[2] = 128; // signed -128
            payload.extend_from_slice(&codes);
        }
        let bytes = fixture(&[("head", &[32, 1027], 8, 0)], &payload);
        let weights = Weights::open(&bytes).unwrap();
        let head = weights.tensor("head").unwrap();
        let mut x = [0.0; 32];
        x[0] = 1.;
        x[1] = 0.003;
        let mut approximate = vec![0.; 1027];
        head.q8_rows()
            .unwrap()
            .project(&Q8Input::pack(&x).unwrap(), &mut approximate)
            .unwrap();
        assert_eq!(approximate[1023], approximate[1024]);
        let choice = crate::greedy::exact_greedy(&head, &x).unwrap();
        assert_eq!(choice.row, 1024);
        assert_eq!(choice.score.to_bits(), (1_f32 + x[1]).to_bits());
        assert!(choice.exact_rows < 16);
        for value in [0., f32::from_bits(1), 33_554_432.] {
            x.fill(value);
            let choice = crate::greedy::exact_greedy(&head, &x).unwrap();
            head.project(&x, 0, &mut approximate).unwrap();
            let best = (1..approximate.len()).fold(0, |a, b| {
                if approximate[b] > approximate[a] {
                    b
                } else {
                    a
                }
            });
            assert_eq!(
                (choice.row, choice.score.to_bits()),
                (best, approximate[best].to_bits())
            );
        }
    }

    #[test]
    fn greedy_uses_canonical_other_formats_and_finds_late_invalid_scales() {
        let bytes = fixture(
            &[("float", &[2, 3], 0, 0)],
            &[1_f32, 1., 3., -2., 3., -2.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let w = Weights::open(&bytes).unwrap();
        let f = w.tensor("float").unwrap();
        let choice = crate::greedy::exact_greedy(&f, &[2., 0.]).unwrap();
        assert_eq!((choice.row, choice.score, choice.exact_rows), (1, 6., 3));
        assert!(crate::greedy::exact_greedy(&f, &[f32::NAN, 0.]).is_err());
        assert!(crate::greedy::exact_greedy(&f, &[]).is_err());
        let mut bad = vec![0_u8; 1025 * 34];
        bad[1024 * 34..1024 * 34 + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let bytes = fixture(&[("q8", &[32, 1025], 8, 0)], &bad);
        let w = Weights::open(&bytes).unwrap();
        assert!(crate::greedy::exact_greedy(&w.tensor("q8").unwrap(), &[0.; 32]).is_err());
    }

    #[test]
    fn checked_rows_expert_stride_and_projection_ranges() {
        let values: Vec<_> = (0..24)
            .flat_map(|i| (i as f32 - 3.0).to_le_bytes())
            .collect();
        let bytes = fixture(&[("test", &[3, 2, 4], 0, 0)], &values);
        let dir = Weights::open(&bytes).unwrap();
        assert!(dir.tensor("missing").is_err());
        let t = dir.tensor("test").unwrap();
        assert_eq!(t.dims(), [3, 2, 4]);
        let mut row = [0.; 3];
        t.row(4, &mut row).unwrap();
        assert_eq!(row, [9., 10., 11.]);
        assert!(t.row(8, &mut row).is_err());
        assert!(t.row(3, &mut row[..2]).is_err());
        let mut gathered = [0.; 15];
        let ids = [7, 4, 5, 4, 7];
        assert_eq!(
            t.gather(&ids, &mut gathered).unwrap(),
            crate::Reads { rows: 3, runs: 2 }
        );
        let before = gathered;
        assert!(t.gather(&[0, 1, 8, 4, 5], &mut gathered).is_err());
        assert!(t.gather(&ids, &mut gathered[1..]).is_err());
        assert_eq!(gathered, before);
        for (&id, got) in ids.iter().zip(gathered.chunks_exact(3)) {
            t.row(id as usize, &mut row).unwrap();
            assert_eq!(got, row);
        }
        let mut dst = [-1.; 4];
        t.project_many(&[1., 2., 3., -1., -2., -3.], 4, 2, &mut dst)
            .unwrap();
        assert_eq!(dst, [62., 80., -62., -80.]);
        assert!(t.project_many(&[1.; 6], 7, 2, &mut dst).is_err());
        assert!(t.project_many(&[1.; 6], usize::MAX, 2, &mut dst).is_err());
        assert!(t.project_many(&[1.; 5], 0, 2, &mut dst).is_err());
        assert!(t.project(&[0.; 2], 0, &mut dst).is_err());
        assert_eq!(dst, [62., 80., -62., -80.]);
        assert!(Weights::open(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn k_formats_at_nonzero_tensor_and_expert_offsets() {
        // Both tensors start past padding. The selected Q6 row is expert 1, output 1.
        let mut payload = vec![0; 192 + 4 * 210];
        let q4 = &mut payload[32..32 + 144];
        q4[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q4[2..4].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q4[4..6].copy_from_slice(&[3, 4]);
        q4[8..10].copy_from_slice(&[2, 1]);
        q4[16] = 0xfe;
        let q6 = &mut payload[192 + 3 * 210..];
        q6[0] = 0xa3;
        q6[32] = 0x7f;
        q6[128] = 0xe4;
        q6[192..200].copy_from_slice(&[254, 3, 4, 0, 5, 0, 255, 0]);
        q6[208..].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let gguf = fixture(
            &[("deep", &[256, 2, 2], 14, 192), ("gate", &[256], 12, 32)],
            &payload,
        );
        let dir = Weights::open(&gguf).unwrap();
        let mut row = [0.; 256];
        dir.tensor("gate").unwrap().row(0, &mut row).unwrap();
        assert_eq!([row[0], row[32]], [40., 59.]);
        let deep = dir.tensor("deep").unwrap();
        deep.row(3, &mut row).unwrap();
        assert_eq!([row[0], row[32], row[64], row[96]], [58., -4., 50., -23.]);
        let mut x = vec![0.; 4 * 256];
        for t in 0..4 {
            x[t * 256 + t * 32] = 1.;
        }
        let mut out = [0.; 4];
        deep.project_many(&x, 3, 1, &mut out).unwrap();
        assert_eq!(out, [58., -4., 50., -23.]);
    }

    #[test]
    fn invalid_directory_never_yields_a_view() {
        for entries in [
            vec![("x", &[32][..], 8, 0), ("x", &[1], 0, 64)],
            vec![("x", &[32], 8, 0), ("y", &[1], 0, 32)],
            vec![("x", &[31], 8, 0)],
            vec![("x", &[32], 8, 1)],
            vec![("x", &[0], 0, 0)],
            vec![("x", &[], 0, 0)],
            vec![("x", &[u64::MAX, 2], 0, 0)],
            vec![("x", &[1], 0, u64::MAX - 31)],
        ] {
            assert!(Weights::open(&fixture(&entries, &[0; 128])).is_err());
        }
    }
}
