//! Qwen3.5 text path. The GGUF uses physical value-head order (the
//! corresponding query/key group is h % 16), one full-attention block
//! after three Gated DeltaNet blocks, and 64 rotary lanes per GQA head.
use super::{Config, LayerState, Matrix, Result, Rows, Weights, attention, rms, rotate};
use crate::activation::{multiply, sigmoid};

const WIDTH: usize = 128;
const KEYS: usize = 16 * WIDTH;
const ROTARY: usize = 64;

struct Delta<'a> {
    qkv: Matrix<'a>,
    gate: Matrix<'a>,
    alpha: Matrix<'a>,
    beta: Matrix<'a>,
    out: Matrix<'a>,
    conv: [Vec<f32>; 4],
    a: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
}

struct Full<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    out: Matrix<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum Attention<'a> {
    Delta(Box<Delta<'a>>),
    Full(Box<Full<'a>>),
}

struct Block<'a> {
    norm: Vec<f32>,
    attention: Attention<'a>,
    post: Vec<f32>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

pub(super) struct Model<'a> {
    blocks: Vec<Block<'a>>,
}

impl<'a> Model<'a> {
    pub(super) fn load(cfg: &Config, weights: &Weights<'a>) -> Result<Self> {
        let n = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let width = cfg.dim();
        let inner = cfg.num_attention_heads * width;
        let values = inner / WIDTH;
        let channels = 2 * KEYS + inner;
        let kv = cfg.kv_width();
        let mut blocks = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let weights = super::BlockWeights {
                w: weights,
                prefix: format!("blk.{i}."),
            };
            let matrix = |name, cols, rows| weights.matrix(name, cols, rows);
            let vector = |name, len| weights.vector(name, len);
            let attention = if i % 4 == 3 {
                Attention::Full(Box::new(Full {
                    q: matrix("attn_q.weight", n, inner * 2)?,
                    k: matrix("attn_k.weight", n, kv)?,
                    v: matrix("attn_v.weight", n, kv)?,
                    out: matrix("attn_output.weight", inner, n)?,
                    q_norm: vector("attn_q_norm.weight", width)?,
                    k_norm: vector("attn_k_norm.weight", width)?,
                }))
            } else {
                let conv = weights.convolution(channels)?;
                let dt = if weights.w.tensor(&format!("blk.{i}.ssm_dt.bias")).is_ok() {
                    "ssm_dt.bias"
                } else {
                    "ssm_dt"
                };
                Attention::Delta(Box::new(Delta {
                    qkv: matrix("attn_qkv.weight", n, channels)?,
                    gate: matrix("attn_gate.weight", n, inner)?,
                    alpha: matrix("ssm_alpha.weight", n, values)?,
                    beta: matrix("ssm_beta.weight", n, values)?,
                    out: matrix("ssm_out.weight", inner, n)?,
                    conv,
                    a: vector("ssm_a", values)?,
                    dt: vector(dt, values)?,
                    norm: vector("ssm_norm.weight", WIDTH)?,
                }))
            };
            blocks.push(Block {
                norm: vector("attn_norm.weight", n)?,
                attention,
                post: vector("post_attention_norm.weight", n)?,
                gate: matrix("ffn_gate.weight", n, f)?,
                up: matrix("ffn_up.weight", n, f)?,
                down: matrix("ffn_down.weight", f, n)?,
            });
        }
        Ok(Self { blocks })
    }

    pub(super) fn place(&mut self, mut visit: impl FnMut(&mut Matrix<'a>)) {
        for b in &mut self.blocks {
            match &mut b.attention {
                Attention::Delta(d) => {
                    for m in [
                        &mut d.qkv,
                        &mut d.gate,
                        &mut d.alpha,
                        &mut d.beta,
                        &mut d.out,
                    ] {
                        visit(m);
                    }
                }
                Attention::Full(a) => {
                    for m in [&mut a.q, &mut a.k, &mut a.v, &mut a.out] {
                        visit(m);
                    }
                }
            }
            for m in [&mut b.gate, &mut b.up, &mut b.down] {
                visit(m);
            }
        }
    }

    pub(super) fn run(
        &self,
        cfg: &Config,
        pos: usize,
        x: &mut [f32],
        history: &mut [LayerState],
    ) -> Result<()> {
        let n = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let angle: Vec<_> = (0..ROTARY / 2)
            .map(|j| cfg.rope_theta.powf(-(2.0 * j as f32 / ROTARY as f32)))
            .collect();
        let phases: Vec<Vec<_>> = (pos..pos + x.len() / n)
            .map(|t| angle.iter().map(|f| (t as f32 * f).sin_cos()).collect())
            .collect();
        for (block, state) in self.blocks.iter().zip(history) {
            let mut y = x.to_vec();
            for row in y.chunks_exact_mut(n) {
                rms(row, &block.norm, eps);
            }
            let update = match &block.attention {
                Attention::Full(a) => a.run(cfg, &y, pos, &phases, state)?,
                Attention::Delta(d) => d.run(cfg, &y, state)?,
            };
            for (v, u) in x.iter_mut().zip(update) {
                *v += u;
            }
            y.copy_from_slice(x);
            for row in y.chunks_exact_mut(n) {
                rms(row, &block.post, eps);
            }
            let mut gate = block.gate.matvec(&y)?;
            multiply(&mut gate, None);
            for (g, u) in gate.iter_mut().zip(block.up.matvec(&y)?) {
                *g *= u;
            }
            for (v, u) in x.iter_mut().zip(block.down.matvec(&gate)?) {
                *v += u;
            }
        }
        Ok(())
    }
}

impl Full<'_> {
    fn run(
        &self,
        cfg: &Config,
        y: &[f32],
        pos: usize,
        phases: &[Vec<(f32, f32)>],
        state: &mut LayerState,
    ) -> Result<Vec<f32>> {
        let d = cfg.dim();
        let inner = cfg.num_attention_heads * d;
        let kv = cfg.kv_width();
        let qg = self.q.matvec(y)?;
        let mut keys = self.k.matvec(y)?;
        let values = self.v.matvec(y)?;
        let mut out = Vec::with_capacity(qg.len() / 2);
        for (i, phase) in phases.iter().enumerate() {
            let mut query = Vec::with_capacity(inner);
            let mut gate = Vec::with_capacity(inner);
            for row in qg[i * inner * 2..(i + 1) * inner * 2].chunks_exact(2 * d) {
                query.extend_from_slice(&row[..d]);
                gate.extend_from_slice(&row[d..]);
            }
            let key = &mut keys[i * kv..(i + 1) * kv];
            for (xs, gain) in [(&mut query[..], &self.q_norm), (&mut *key, &self.k_norm)] {
                for head in xs.chunks_exact_mut(d) {
                    rms(head, gain, cfg.rms_norm_eps);
                    rotate(&mut head[..ROTARY], ROTARY, phase);
                }
            }
            state.keys.append(key);
            state.values.append(&values[i * kv..(i + 1) * kv]);
            let mut heads = attention(&query, state, cfg, pos + i + 1);
            multiply(&mut heads, Some(&gate));
            out.extend(heads);
        }
        self.out.matvec(&out)
    }
}

impl Delta<'_> {
    fn run(&self, cfg: &Config, y: &[f32], state: &mut LayerState) -> Result<Vec<f32>> {
        use rayon::prelude::*;
        let heads = self.dt.len();
        let width = heads * WIDTH;
        let channels = 2 * KEYS + width;
        let (Rows::Source(history), Rows::Source(memory)) = (&mut state.keys, &mut state.values)
        else {
            return Err("expected FP32 DeltaNet state".into());
        };
        history.resize(3 * channels, 0.);
        memory.resize(width * WIDTH, 0.);
        let alpha = self.alpha.matvec(y)?;
        let beta = self.beta.matvec(y)?;
        let mut gated = self.gate.matvec(y)?;
        multiply(&mut gated, None);
        let qkv = self.qkv.matvec(y)?;
        let mut input = vec![0.; channels];
        for (t, row) in qkv.chunks_exact(channels).enumerate() {
            for (i, x) in input.iter_mut().enumerate() {
                *x = history[i] * self.conv[0][i]
                    + history[channels + i] * self.conv[1][i]
                    + history[channels * 2 + i] * self.conv[2][i]
                    + row[i] * self.conv[3][i];
            }
            history.copy_within(channels.., 0);
            history[2 * channels..].copy_from_slice(row);
            multiply(&mut input, None);
            let (q, kv) = input.split_at_mut(KEYS);
            let (k, v) = kv.split_at_mut(KEYS);
            crate::delta::normalize_heads(q, (WIDTH as f32).sqrt().recip());
            crate::delta::normalize_heads(k, 1.);
            let (dt, a, norm) = (&self.dt, &self.a, &self.norm);
            memory
                .par_chunks_exact_mut(WIDTH * WIDTH)
                .zip(gated[t * width..(t + 1) * width].par_chunks_exact_mut(WIDTH))
                .enumerate()
                .for_each(|(h, (matrix, gate))| {
                    let j = h * WIDTH % KEYS;
                    let idx = t * heads + h;
                    let time = alpha[idx] + dt[h];
                    let decay = (a[h] * (time.max(0.) + (-time.abs()).exp().ln_1p())).exp();
                    let mut out = step::<WIDTH>(
                        matrix,
                        &q[j..j + WIDTH],
                        &k[j..j + WIDTH],
                        &v[h * WIDTH..(h + 1) * WIDTH],
                        decay,
                        sigmoid(beta[idx]),
                    );
                    rms(&mut out, norm, cfg.rms_norm_eps);
                    for (g, value) in gate.iter_mut().zip(out) {
                        *g *= value;
                    }
                });
        }
        self.out.matvec(&gated)
    }
}

// Each head stores a [key, value] matrix. Read the decayed prediction
// before applying the correction. The query sees the updated state.
pub(super) fn step<const V: usize>(
    matrix: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
) -> [f32; V] {
    let mut delta = [0.; V];
    for (row, &key) in matrix.chunks_exact_mut(V).zip(k) {
        for j in 0..V {
            row[j] *= decay;
            delta[j] += key * row[j];
        }
    }
    for j in 0..V {
        delta[j] = (v[j] - delta[j]) * beta;
    }
    let mut out = [0.; V];
    for ((row, &key), &query) in matrix.chunks_exact_mut(V).zip(k).zip(q) {
        for j in 0..V {
            row[j] += key * delta[j];
            out[j] += query * row[j];
        }
    }
    out
}

pub(super) fn state_widths(cfg: &Config, i: usize, len: usize) -> (usize, usize) {
    if i % 4 == 3 {
        let kv = cfg.kv_width().saturating_mul(len);
        (kv, kv)
    } else {
        let inner = cfg.num_attention_heads * cfg.dim();
        (3 * (2 * KEYS + inner), inner * WIDTH)
    }
}

#[test]
fn decay_prediction_correction_then_read() {
    let mut matrix = vec![0.; WIDTH * WIDTH];
    let mut k = [0.; WIDTH];
    k[2] = 1.;
    let mut v = [0.; WIDTH];
    v[5] = 8.;
    assert_eq!(step::<WIDTH>(&mut matrix, &k, &k, &v, 1., 0.5)[5], 4.);
    assert_eq!(step::<WIDTH>(&mut matrix, &k, &k, &v, 0.5, 0.25)[5], 3.5);
    assert_eq!(matrix[2 * WIDTH + 5], 3.5);
    k[2] = 0.;
    k[3] = 1.;
    assert_eq!(step::<WIDTH>(&mut matrix, &k, &k, &v, 0.5, 0.25)[5], 2.);
    assert_eq!(matrix[2 * WIDTH + 5], 1.75);
}
