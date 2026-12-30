//! Learned Mistral sparse attention. The 2,048 bound applies to the
//! selected keys of one query. Every earlier position stays eligible.
use super::{BlockWeights, Config, LayerState, Matrix, Result, Rows};
use crate::{decoder::attend_at, pack::quant::round_e4m3};

pub(super) const DIM: usize = 128;
const HEAD: usize = 256;
const K: usize = 2048;
const STRIDE: usize = HEAD + DIM;

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl Norm {
    fn apply(&self, rows: &mut [f32]) {
        for row in rows.chunks_exact_mut(self.gain.len()) {
            let mean = row.iter().sum::<f32>() / row.len() as f32;
            let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / row.len() as f32;
            let inv = (var + self.eps).sqrt().recip();
            for ((x, g), b) in row.iter_mut().zip(&self.gain).zip(&self.bias) {
                *x = (*x - mean) * inv * g + b;
            }
        }
    }
}

// The indexer's E4M3 rows have one power-of-two scale per head. Store
// their decoded values in the regular FP32 checkpoint representation.
fn round_row(row: &mut [f32]) -> Result<()> {
    if row.iter().any(|x| !x.is_finite()) {
        return Err("non-finite sparse index projection".into());
    }
    let max = row.iter().fold(0f32, |m, x| m.max(x.abs()));
    if max == 0. {
        return Ok(());
    }
    let scale = f32::from_bits((((max / 448.).to_bits() + 0x7f_ffff) & 0x7f80_0000).max(1 << 23));
    for x in row {
        *x = round_e4m3(*x / scale) * scale;
    }
    Ok(())
}

fn select(keys: &[f32], q: &[f32], weights: &[f32]) -> Result<Vec<usize>> {
    // The shared positive head scale is constant across keys and cancels
    // under top-k. Rounding it into each gate can break exact score ties.
    let mut scores = Vec::with_capacity(keys.len() / STRIDE);
    for (i, row) in keys.chunks_exact(STRIDE).enumerate() {
        let key = &row[HEAD..];
        let mut score = 0.;
        for (query, w) in q.chunks_exact(DIM).zip(weights) {
            let dot = query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>();
            score += w * dot.max(0.);
        }
        if !score.is_finite() {
            return Err("non-finite sparse index score".into());
        }
        scores.push((i, score));
    }
    if scores.len() > K {
        // Resolve equal scores by the original position, including the
        // cutoff tie. Accumulate selected values in chronological order.
        scores.select_nth_unstable_by(K, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scores.truncate(K);
        scores.sort_unstable_by_key(|x| x.0);
    }
    Ok(scores.into_iter().map(|p| p.0).collect())
}

pub(super) struct Indexer<'a> {
    query: Matrix<'a>,
    key: Matrix<'a>,
    weights: Matrix<'a>,
    input_norm: Norm,
    key_norm: Norm,
    heads: usize,
}

impl<'a> Indexer<'a> {
    pub(super) fn load(b: &BlockWeights<'_, 'a>, cfg: &Config) -> Result<Self> {
        let n = cfg.hidden_size;
        let heads = cfg.num_attention_heads / 4;
        let eps = cfg
            .index_norm_eps
            .ok_or("missing Mistral indexer epsilon")?;
        Ok(Self {
            heads,
            query: b.matrix("indexer.attn_q_b.weight", n, heads * DIM)?,
            key: b.matrix("indexer.attn_k.weight", n, DIM)?,
            weights: b.matrix("indexer.proj.weight", n, heads)?,
            input_norm: Norm {
                gain: b.vector("indexer.q_norm.weight", n)?,
                bias: b.vector("indexer.q_norm.bias", n)?,
                eps,
            },
            key_norm: Norm {
                gain: b.vector("indexer.k_norm.weight", DIM)?,
                bias: b.vector("indexer.k_norm.bias", DIM)?,
                eps,
            },
        })
    }

    pub(super) fn place(&mut self, visit: &mut impl FnMut(&mut Matrix<'a>)) {
        visit(&mut self.query);
        visit(&mut self.key);
        visit(&mut self.weights);
    }

    pub(super) fn attend(
        &self,
        input: &[f32],
        pos: usize,
        state: &mut LayerState,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Result<Vec<f32>> {
        let n = self.input_norm.gain.len();
        let mut ik = self.key.matvec(input)?;
        self.key_norm.apply(&mut ik);
        // Dense rows still need their keys cached for future sparse queries.
        let first = K.saturating_sub(pos).min(input.len() / n);
        let suffix = &input[first * n..];
        let (queries, gates) = if suffix.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut x = suffix.to_vec();
            self.input_norm.apply(&mut x);
            let mut queries = self.query.matvec(&x)?;
            for head in queries.chunks_exact_mut(DIM) {
                round_row(head)?;
            }
            (queries, self.weights.matvec(suffix)?)
        };
        let mut out = Vec::with_capacity(q.len());
        for (i, row) in q.chunks_exact(self.heads * 4 * HEAD).enumerate() {
            let end = pos + i + 1;
            let index_key = &mut ik[i * DIM..(i + 1) * DIM];
            round_row(index_key)?;
            let Rows::Source(keys) = &mut state.keys else {
                return Err("expected Mistral source KV".into());
            };
            keys.extend_from_slice(&k[i * HEAD..(i + 1) * HEAD]);
            keys.extend_from_slice(index_key);
            state.values.append(&v[i * HEAD..(i + 1) * HEAD]);
            let scale = (HEAD as f32).sqrt().recip();
            if i < first {
                out.extend(attend_at(row, state, HEAD, HEAD, STRIDE, 0..end, scale));
            } else {
                let off = (i - first) * self.heads;
                let selected = select(
                    keys,
                    &queries[off * DIM..(off + self.heads) * DIM],
                    &gates[off..off + self.heads],
                )?;
                out.extend(attend_at(
                    row,
                    state,
                    HEAD,
                    HEAD,
                    STRIDE,
                    selected.into_iter(),
                    scale,
                ));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_uses_signed_gate_after_relu_and_matches_sort_for_both_sizes() -> Result<()> {
        for heads in [4, 8] {
            let mut rows = vec![0.; STRIDE * (K + 73)];
            let mut expected = Vec::new();
            let mut query = vec![0.; heads * DIM];
            let mut weights = vec![0.; heads];
            for h in 0..heads {
                query[DIM * h + h] = 1.;
                weights[h] = if h % 2 == 0 { 2. } else { -1. };
            }
            for (i, row) in rows.chunks_exact_mut(STRIDE).enumerate() {
                let mut rank = 0i32;
                for h in 0..heads {
                    let x = ((37 * i + h * h * 13) % 109) as i32 - 49;
                    row[HEAD + h] = x as f32;
                    rank += x.max(0) * weights[h] as i32;
                }
                expected.push((-rank, i));
            }
            expected.sort_unstable();
            let mut active: Vec<_> = expected[..K].iter().map(|p| p.1).collect();
            active.sort_unstable();
            assert_eq!(select(&rows, &query, &weights)?, active);
            assert_eq!(
                select(&rows, &query, &vec![0.; heads])?,
                (0..K).collect::<Vec<_>>()
            );
        }
        Ok(())
    }

    #[test]
    fn the_2049th_key_can_replace_an_old_key_but_cannot_change_earlier_rows() -> Result<()> {
        let mut keys = vec![0.; STRIDE * (K + 1)];
        let mut values = vec![0.; HEAD * (K + 1)];
        keys[K * STRIDE + HEAD] = 8.;
        values[K * HEAD] = K as f32;
        let cold = select(&keys[..K * STRIDE], &[1.; DIM], &[1.])?;
        let warm = select(&keys, &[1.; DIM], &[1.])?;
        assert_eq!(cold, (0..K).collect::<Vec<_>>());
        assert_eq!(&warm[K - 2..], &[K - 2, K]);
        let layer = LayerState {
            keys: Rows::Source(keys),
            values: Rows::Source(values),
        };
        for (ids, expected) in [(cold, 0.), (warm, 1.)] {
            let result = attend_at(
                &[0.; HEAD],
                &layer,
                HEAD,
                HEAD,
                STRIDE,
                ids.into_iter(),
                1. / 16.,
            );
            assert_eq!(result[0], expected);
            assert!(result[1..].iter().all(|v| *v == 0.));
        }
        Ok(())
    }

    #[test]
    fn index_projection_caches_dense_keys_and_selects_long_context_values() -> Result<()> {
        fn projection(data: &[u8]) -> Matrix<'_> {
            Matrix {
                prefix: None,
                data,
                cols: 8,
                compact: None,
                device: None,
            }
        }
        let norm = |width| Norm {
            gain: vec![1.; width],
            bias: vec![0.; width],
            eps: 1e-6,
        };
        // The single active hidden dimension projects to the first entry
        // of both index vectors. Every historical score starts at zero.
        let mut bytes = vec![0; 2 * 8 * DIM];
        bytes[..2].copy_from_slice(&0x3f80u16.to_le_bytes());
        let index = Indexer {
            heads: 1,
            query: projection(&bytes),
            key: projection(&bytes),
            weights: projection(&bytes[..16]),
            input_norm: norm(8),
            key_norm: norm(DIM),
        };
        let mut layer = LayerState {
            keys: Rows::Source(vec![0.; (K - 1) * STRIDE]),
            values: Rows::Source(vec![0.; (K - 1) * HEAD]),
        };
        let query = [0.; HEAD * 4];
        let mut value = [0.; HEAD];
        let mut x = [0.; 8];
        x[0] = 1.;
        value[0] = K as f32;
        let first = index.attend(&x, K - 1, &mut layer, &query, &[0.; HEAD], &value)?;
        let second = index.attend(&x, K, &mut layer, &query, &[0.; HEAD], &value)?;
        let Rows::Source(keys) = &layer.keys else {
            unreachable!()
        };
        assert_eq!(keys.len(), (K + 1) * STRIDE);
        assert!(keys[(K - 1) * STRIDE + HEAD] > 0.);
        for head in 0..4 {
            assert_eq!(first[head * HEAD], 1.);
            assert_eq!(second[head * HEAD], 2.);
        }
        Ok(())
    }

    #[test]
    fn index_rows_use_signed_power_of_two_fp8_scales() -> Result<()> {
        let mut row = [-896., 0., 64., 2.13, -0.0001];
        round_row(&mut row)?;
        assert_eq!(row, [-896., 0., 64., 2.25, -0.]);
        assert!(round_row(&mut [f32::NAN]).is_err());
        let mut x = [1., 3., 4., 4.];
        Norm {
            gain: vec![3., 4.],
            bias: vec![-1., 1.],
            eps: 1e-8,
        }
        .apply(&mut x);
        assert_eq!(x, [-4., 5., -1., 1.]);
        Ok(())
    }
}
