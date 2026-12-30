//! SmolLM2's frozen ordered CPU profile. The ordinary decoder owns the
//! sequence, cache, residual path, tensor views and tied output projection.
use super::{Config, LayerState, Result, Tensors, bf16};
use safetensors::Dtype;

pub(super) struct Profile {
    a: Vec<f32>,
    b: Vec<f32>,
    frequencies: [f64; 32],
}

impl Profile {
    pub(super) fn load(cfg: &Config, tensors: &Tensors<'_>) -> Result<Self> {
        if cfg.model_type != "llama"
            || cfg.hidden_size != 576
            || cfg.intermediate_size != 1536
            || cfg.num_attention_heads != 9
            || cfg.num_key_value_heads != 3
            || cfg.dim() != 64
            || cfg.num_hidden_layers != 30
            || cfg.vocab_size != 49152
            || cfg.max_position_embeddings != 8192
            || cfg.rms_norm_eps != 1e-5
            || cfg.rope_theta != 100000.
            || !cfg.tie_word_embeddings
            || tensors.len() != 274
        {
            return Err("unsupported Talon SmolLM2 configuration".into());
        }
        for (name, tensor) in tensors {
            if !matches!(name.as_str(), "adapter.A" | "adapter.B")
                && (tensor.dtype() != Dtype::BF16
                    || tensor
                        .data()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .any(|&b| u16::from_le_bytes(b) & 0x7f80 == 0x7f80))
            {
                return Err(format!("invalid Talon BF16 tensor {name}").into());
            }
        }
        let factor = |name: &str, shape: [usize; 2]| -> Result<Vec<f32>> {
            let v = tensors.get(name).ok_or("missing Talon adapter factor")?;
            if v.dtype() != Dtype::F32 || v.shape() != shape {
                return Err(format!("invalid factor {name}").into());
            }
            let values: Vec<_> = v
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            finite(&values)?;
            Ok(values)
        };
        Ok(Self {
            a: factor("adapter.A", [4, 576])?,
            b: factor("adapter.B", [192, 4])?,
            frequencies: std::array::from_fn(|j| libm::pow(100000., -(2. * j as f64) / 64.)),
        })
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(self) + 4 * (self.a.capacity() + self.b.capacity())
    }

    pub(super) fn phases(&self, position: usize) -> Vec<(f32, f32)> {
        self.frequencies
            .iter()
            .map(|inv| {
                let phase = position as f64 * inv;
                (libm::sin(phase) as f32, libm::cos(phase) as f32)
            })
            .collect()
    }

    // Compute W x + B (A x) before appending to the last-layer value cache.
    // A folded BF16 weight or a correction after attention rounds differently.
    pub(super) fn adapt(&self, input: &[f32], values: &mut [f32]) -> Result<()> {
        let dot =
            |row: &[f32], x: &[f32]| row.iter().zip(x).fold(0f32, |s, (&w, &v)| v.mul_add(w, s));
        for (x, out) in input.chunks_exact(576).zip(values.chunks_exact_mut(192)) {
            let h: [f32; 4] = std::array::from_fn(|i| dot(&self.a[i * 576..(i + 1) * 576], x));
            finite(&h)?;
            for (v, b) in out.iter_mut().zip(self.b.chunks_exact(4)) {
                *v += dot(b, &h);
            }
        }
        finite(values)
    }
}

fn finite(values: &[f32]) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err("non-finite Talon value".into());
    }
    Ok(())
}

// One FP32 accumulator for each output. The host's ordinary BF16 kernel
// has eight lane sums and a different final reduction.
pub(super) fn project(data: &[u8], cols: usize, x: &[f32]) -> Result<Vec<f32>> {
    let mut result = Vec::with_capacity((data.len() / (2 * cols)) * (x.len() / cols));
    for input in x.chunks_exact(cols) {
        for w in data.chunks_exact(2 * cols) {
            let value = input
                .iter()
                .zip(w.as_chunks::<2>().0)
                .fold(0f32, |s, (&v, &[lo, hi])| v.mul_add(bf16(lo, hi), s));
            result.push(value);
        }
    }
    finite(&result)?;
    Ok(result)
}

pub(super) fn rms(x: &mut [f32], weights: &[f32], eps: f32) {
    let square: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let inv = 1. / libm::sqrt(square / x.len() as f64 + eps as f64);
    for (v, &weight) in x.iter_mut().zip(weights) {
        *v = (*v as f64 * inv) as f32 * weight;
    }
}

pub(super) fn attention(q: &[f32], cache: &LayerState, len: usize) -> Result<Vec<f32>> {
    let mut output = vec![0.; q.len()];
    let mut p = vec![0.; len];
    for (head, (query, dst)) in q
        .chunks_exact(64)
        .zip(output.chunks_exact_mut(64))
        .enumerate()
    {
        let offset = (head / 3) * 64;
        let mut high = f64::NEG_INFINITY;
        for (i, score) in p.iter_mut().enumerate() {
            let dot = query.iter().enumerate().fold(0f32, |sum, (j, &v)| {
                v.mul_add(cache.keys.at(i, 192, offset + j), sum)
            });
            if !dot.is_finite() {
                return Err("non-finite Talon attention".into());
            }
            *score = dot as f64 / 8.;
            high = high.max(*score);
        }
        let mut total = 0.;
        for score in &mut p {
            *score = libm::exp(*score - high);
            total += *score;
        }
        for score in &mut p {
            *score /= total;
        }
        for (j, v) in dst.iter_mut().enumerate() {
            *v = p
                .iter()
                .enumerate()
                .map(|(i, &weight)| weight * cache.values.at(i, 192, offset + j) as f64)
                .sum::<f64>() as f32;
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_is_added_before_cache_without_a_bf16_merge() -> Result<()> {
        let mut profile = Profile {
            a: vec![0.; 4 * 576],
            b: vec![0.; 192 * 4],
            frequencies: [0.; 32],
        };
        profile.a[0] = 1.;
        profile.b[0] = 1. / 512.;
        let mut values = vec![1.; 384];
        let mut x = vec![0.; 1152];
        x[0] = 1.;
        x[576] = -2.;
        profile.adapt(&x, &mut values)?;
        assert_eq!(values[0], 1. + 1. / 512.);
        assert_eq!(half::bf16::from_f32(values[0]).to_f32(), 1.);
        assert_eq!(values[192], 1. - 1. / 256.);
        assert_eq!(values[1], 1.);
        Ok(())
    }

    #[test]
    fn ordered_accumulator_is_not_an_eight_lane_sum() -> Result<()> {
        let w = [0u8, 0x3f].repeat(16);
        let mut x = [0.; 16];
        x[0] = 33554432.;
        x[1] = 1.;
        x[8] = -33554432.;
        // A lane sum cancels 0 with 8 and leaves 0.5 from lane 1.
        assert_eq!(project(&w, 16, &x)?, [0.]);
        Ok(())
    }
}
