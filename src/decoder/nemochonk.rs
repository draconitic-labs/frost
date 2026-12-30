//! Mistral 5 Nano and Flash, text only. The indexer selects past KV
//! entries for long contexts. Only routed expert slices are touched.
mod sparse;
use super::{BlockWeights, Config, LayerState, Matrix, Result, Rows, Weights, rms};
use crate::activation::{multiply, sigmoid};
use crate::weights::HostBank;
use rayon::prelude::*;

const KEY: usize = 128;
const VALUE: usize = 64;
const UPDATES: usize = 3;
const EXPERTS: usize = 512;
const TOP: usize = 10;

// (has FFN, has routed shortcut, uses multi-query attention)
pub(crate) fn layer(depth: usize, i: usize) -> (bool, bool, bool) {
    let mqa = match depth {
        40 => [3, 7, 12, 17, 22, 27, 32, 36].contains(&i),
        52 => [3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48].contains(&i),
        _ => false,
    };
    let dense = i < 2 || i + 2 >= depth;
    let routed = !dense
        && !match depth {
            40 => [2, 6, 11, 16, 21, 26, 31, 35].contains(&i),
            _ => [2, 6, 10, 14, 18, 22, 26, 31, 35, 39, 43, 47].contains(&i),
        };
    (dense || routed, routed, mqa)
}

fn groups(cfg: &Config) -> usize {
    if cfg.num_hidden_layers == 40 { 24 } else { 40 }
}
fn channels(g: usize) -> usize {
    g * (KEY + UPDATES * (KEY + VALUE))
}
pub(super) fn state_widths(cfg: &Config, i: usize, len: usize) -> (usize, usize) {
    if layer(cfg.num_hidden_layers, i).2 {
        let width = cfg.kv_width().saturating_mul(len);
        (width.saturating_add(len.saturating_mul(sparse::DIM)), width)
    } else {
        let g = groups(cfg);
        (3 * channels(g), g * KEY * VALUE)
    }
}

struct Read {
    gains: Vec<f32>,
    norm: Vec<f32>,
}
struct Connection {
    read: Read,
    write: Vec<f32>,
    mix: [[f32; 3]; 3],
}

struct DeltaProduct<'a> {
    gate: Matrix<'a>,
    alpha: Matrix<'a>,
    beta: Matrix<'a>,
    conv: [Vec<f32>; 4],
    dt: Vec<f32>,
    a: Vec<f32>,
    gain: Vec<f32>,
    decay_floor: f32,
}
enum Mixing<'a> {
    Delta(DeltaProduct<'a>),
    Sparse(sparse::Indexer<'a>),
}
struct Mixer<'a> {
    connection: Connection,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    out: Matrix<'a>,
    mixing: Mixing<'a>,
}
struct Shortcut<'a> {
    read: Read,
    router: Matrix<'a>,
    logit_bias: bool,
    bias: Vec<f32>,
    latent_down: Matrix<'a>,
    latent_up: Matrix<'a>,
    norm: Vec<f32>,
    up: HostBank<'a>,
    down: HostBank<'a>,
}
struct Ffn<'a> {
    connection: Connection,
    up: Matrix<'a>,
    down: Matrix<'a>,
    shortcut: Option<Shortcut<'a>>,
}
pub(super) struct Model<'a> {
    blocks: Vec<(Mixer<'a>, Option<Ffn<'a>>)>,
    head: Vec<f32>,
}

impl Connection {
    fn load(b: &BlockWeights<'_, '_>, kind: &str, n: usize) -> Result<Self> {
        // The GGUF stores the transformed factors, including the retention
        // matrix. Applying the training-time sigmoid again changes the model.
        let mut mix = [[0.; 3]; 3];
        let t = b.get(&format!("hc_{kind}_mix.weight"), &[3, 3])?;
        for (i, v) in mix.iter_mut().enumerate() {
            t.row(i, v)?;
            if v.iter().any(|f| !f.is_finite()) {
                return Err("invalid stream mix".into());
            }
        }
        Ok(Self {
            read: Read {
                gains: b.vector(&format!("hc_{kind}_read.weight"), 3)?,
                norm: b.vector(&format!("{kind}_norm.weight"), n)?,
            },
            write: b.vector(&format!("hc_{kind}_write.weight"), 3)?,
            mix,
        })
    }
    fn write(&self, streams: &mut [Vec<f32>; 3], update: &[f32]) {
        for (i, &x) in update.iter().enumerate() {
            let old = [streams[0][i], streams[1][i], streams[2][i]];
            for (j, target) in streams.iter_mut().enumerate() {
                let [a, b, c] = self.mix[j];
                target[i] = a * old[0] + b * old[1] + c * old[2] + self.write[j] * x;
            }
        }
    }
}

fn combine(streams: &[Vec<f32>; 3], gains: &[f32], out: &mut [f32]) {
    for (i, v) in out.iter_mut().enumerate() {
        *v = streams[0][i] * gains[0] + streams[1][i] * gains[1] + streams[2][i] * gains[2];
    }
}
impl Read {
    fn apply(&self, streams: &[Vec<f32>; 3], eps: f32) -> Vec<f32> {
        let mut out = vec![0.; streams[0].len()];
        combine(streams, &self.gains, &mut out);
        for row in out.chunks_exact_mut(self.norm.len()) {
            rms(row, &self.norm, eps);
        }
        out
    }
}

impl<'a> Model<'a> {
    pub(super) fn load(cfg: &Config, w: &Weights<'a>) -> Result<Self> {
        let n = cfg.hidden_size;
        let g = groups(cfg);
        let depth = cfg.num_hidden_layers;
        let flash = depth == 52;
        let latent = if flash { 1536 } else { 768 };
        let intermediate = if flash { 7168 } else { 4096 };
        let head = BlockWeights {
            w,
            prefix: String::new(),
        }
        .vector("hc_head_read.weight", 3)?;
        let mut blocks = Vec::new();
        for i in 0..depth {
            let (has_ffn, routed, mqa) = layer(depth, i);
            let b = BlockWeights {
                w,
                prefix: format!("blk.{i}."),
            };
            let (qk, k, v, out, mixing) = if mqa {
                let inner = cfg.num_attention_heads * 256;
                (
                    inner,
                    256,
                    256,
                    inner,
                    Mixing::Sparse(sparse::Indexer::load(&b, cfg)?),
                )
            } else {
                let delta = DeltaProduct {
                    gate: b.matrix("attn_gate.weight", n, g * VALUE)?,
                    alpha: b.matrix("ssm_alpha.weight", n, g)?,
                    beta: b.matrix("ssm_beta.weight", n, g * UPDATES)?,
                    conv: b.convolution(channels(g))?,
                    dt: b.vector("ssm_dt.bias", g)?,
                    a: b.vector("ssm_a.weight", g)?,
                    gain: b.vector("ssm_norm.weight", g * VALUE)?,
                    decay_floor: if flash { -20. } else { f32::NEG_INFINITY },
                };
                (
                    g * KEY,
                    g * KEY * UPDATES,
                    g * VALUE * UPDATES,
                    g * VALUE,
                    Mixing::Delta(delta),
                )
            };
            let mixer = Mixer {
                connection: Connection::load(&b, "attn", n)?,
                q: b.matrix("attn_q.weight", n, qk)?,
                k: b.matrix("attn_k.weight", n, k)?,
                v: b.matrix("attn_v.weight", n, v)?,
                out: b.matrix("attn_output.weight", out, n)?,
                mixing,
            };
            let ffn = if has_ffn {
                let (up, down, shortcut) = if routed {
                    let bank = |name, cols, rows| -> Result<_> {
                        let t = b.get(name, &[cols, rows, EXPERTS])?;
                        if t.bank().kind != 39 {
                            return Err("expected MXFP4 expert banks".into());
                        }
                        Ok(t.host_bank())
                    };
                    let shortcut = Shortcut {
                        read: Read {
                            gains: b.vector("hc_moe_read.weight", 3)?,
                            norm: b.vector("ffn_pre_exp_norm.weight", n)?,
                        },
                        router: b.matrix("ffn_gate_inp.weight", n, EXPERTS)?,
                        logit_bias: flash,
                        bias: b.vector("exp_probs_b.bias", EXPERTS)?,
                        latent_down: b.matrix("ffn_latent_down.weight", n, latent)?,
                        latent_up: b.matrix("ffn_latent_up.weight", latent, n)?,
                        norm: b.vector("ffn_routed_norm.weight", latent)?,
                        up: bank("ffn_up_exps.weight", latent, intermediate)?,
                        down: bank("ffn_down_exps.weight", intermediate, latent)?,
                    };
                    (
                        b.matrix("ffn_up_shexp.weight", n, intermediate)?,
                        b.matrix("ffn_down_shexp.weight", intermediate, n)?,
                        Some(shortcut),
                    )
                } else {
                    (
                        b.matrix("ffn_up.weight", n, n * 4)?,
                        b.matrix("ffn_down.weight", n * 4, n)?,
                        None,
                    )
                };
                Some(Ffn {
                    connection: Connection::load(&b, "ffn", n)?,
                    up,
                    down,
                    shortcut,
                })
            } else {
                None
            };
            blocks.push((mixer, ffn));
        }
        Ok(Self { blocks, head })
    }

    pub(super) fn place(&mut self, mut visit: impl FnMut(&mut Matrix<'a>)) {
        for (attn, ffn) in &mut self.blocks {
            for m in [&mut attn.q, &mut attn.k, &mut attn.v, &mut attn.out] {
                visit(m);
            }
            match &mut attn.mixing {
                Mixing::Delta(d) => {
                    for m in [&mut d.gate, &mut d.alpha, &mut d.beta] {
                        visit(m);
                    }
                }
                Mixing::Sparse(index) => index.place(&mut visit),
            }
            if let Some(f) = ffn {
                visit(&mut f.up);
                visit(&mut f.down);
                if let Some(s) = &mut f.shortcut {
                    for m in [&mut s.router, &mut s.latent_down, &mut s.latent_up] {
                        visit(m);
                    }
                }
            }
        }
    }

    pub(super) fn run(
        &self,
        cfg: &Config,
        pos: usize,
        x: &mut [f32],
        past: &mut [LayerState],
    ) -> Result<()> {
        let mut streams = std::array::from_fn(|_| x.to_vec());
        let eps = cfg.rms_norm_eps;
        for ((attn, ffn), state) in self.blocks.iter().zip(past) {
            // The routed shortcut reads the input of this block. The shared
            // expert reads the residual after attention has written to it.
            let branch = ffn
                .as_ref()
                .and_then(|f| f.shortcut.as_ref())
                .map(|s| s.read.apply(&streams, eps));
            let y = attn.connection.read.apply(&streams, eps);
            let attention = attn.run(cfg, &y, pos, state)?;
            attn.connection.write(&mut streams, &attention);
            if let Some(ffn) = ffn {
                let y = ffn.connection.read.apply(&streams, eps);
                let mut up = ffn.up.matvec(&y)?;
                activate(&mut up);
                let mut update = ffn.down.matvec(&up)?;
                if let (Some(shortcut), Some(input)) = (&ffn.shortcut, branch) {
                    for (u, v) in update.iter_mut().zip(shortcut.run(&input, eps)?) {
                        *u += v;
                    }
                }
                ffn.connection.write(&mut streams, &update);
            }
        }
        combine(&streams, &self.head, x);
        Ok(())
    }
}

impl Mixer<'_> {
    fn run(&self, cfg: &Config, y: &[f32], pos: usize, state: &mut LayerState) -> Result<Vec<f32>> {
        let q = self.q.matvec(y)?;
        let k = self.k.matvec(y)?;
        let v = self.v.matvec(y)?;
        let output = match &self.mixing {
            Mixing::Delta(d) => d.run(cfg, y, state, &q, &k, &v)?,
            Mixing::Sparse(index) => index.attend(y, pos, state, &q, &k, &v)?,
        };
        self.out.matvec(&output)
    }
}

impl DeltaProduct<'_> {
    fn run(
        &self,
        cfg: &Config,
        y: &[f32],
        state: &mut LayerState,
        q: &[f32],
        k: &[f32],
        v: &[f32],
    ) -> Result<Vec<f32>> {
        let (Rows::Source(history), Rows::Source(memory)) = (&mut state.keys, &mut state.values)
        else {
            return Err("expected FP32 GDP state".into());
        };
        let g = self.a.len();
        let width = channels(g);
        history.resize(3 * width, 0.);
        memory.resize(g * KEY * VALUE, 0.);
        let mut gate = self.gate.matvec(y)?;
        multiply(&mut gate, None);
        let alpha = self.alpha.matvec(y)?;
        let beta = self.beta.matvec(y)?;
        let mut mixed = vec![0.; width];
        let (decay_floor, a, dt, gain) = (self.decay_floor, &self.a, &self.dt, &self.gain);
        let qw = g * KEY;
        let kw = qw * UPDATES;
        let vw = g * VALUE * UPDATES;
        for (t, output) in gate.chunks_exact_mut(g * VALUE).enumerate() {
            mixed[..qw].copy_from_slice(&q[t * qw..(t + 1) * qw]);
            mixed[qw..qw + kw].copy_from_slice(&k[t * kw..(t + 1) * kw]);
            mixed[qw + kw..].copy_from_slice(&v[t * vw..(t + 1) * vw]);
            for (j, x) in mixed.iter_mut().enumerate() {
                let raw = *x;
                *x = self.conv[0][j] * history[j]
                    + self.conv[1][j] * history[j + width]
                    + self.conv[2][j] * history[j + 2 * width]
                    + self.conv[3][j] * raw;
                history[j] = history[j + width];
                history[j + width] = history[j + 2 * width];
                history[j + 2 * width] = raw;
            }
            multiply(&mut mixed, None);
            let (queries, kv) = mixed.split_at_mut(qw);
            let (keys, values) = kv.split_at_mut(kw);
            crate::delta::normalize_heads(queries, (KEY as f32).sqrt().recip());
            crate::delta::normalize_heads(keys, 1.);
            memory
                .par_chunks_exact_mut(KEY * VALUE)
                .zip(output.par_chunks_exact_mut(VALUE))
                .enumerate()
                .for_each(|(h, (matrix, out))| {
                    let j = t * g + h;
                    let time = alpha[j] + dt[h];
                    let decay = (a[h] * (time.max(0.) + (-time.abs()).exp().ln_1p()))
                        .max(decay_floor)
                        .exp();
                    for u in 0..UPDATES {
                        // The GGUF exporter groups all heads of each
                        // Householder update together, including beta.
                        let i = u * g + h;
                        let read = super::qwen35::step::<VALUE>(
                            matrix,
                            &queries[h * KEY..(h + 1) * KEY],
                            &keys[i * KEY..(i + 1) * KEY],
                            &values[i * VALUE..(i + 1) * VALUE],
                            if u == 0 { decay } else { 1. },
                            sigmoid(beta[t * g * UPDATES + i]),
                        );
                        if u + 1 == UPDATES {
                            for (o, r) in out.iter_mut().zip(read) {
                                *o *= r;
                            }
                        }
                    }
                    rms(out, &gain[h * VALUE..(h + 1) * VALUE], cfg.rms_norm_eps);
                });
        }
        Ok(gate)
    }
}

fn activate(x: &mut [f32]) {
    for v in x {
        let a = 16. * (v.max(0.) / 16.).tanh();
        *v = a * a;
    }
}

impl Shortcut<'_> {
    fn run(&self, y: &[f32], eps: f32) -> Result<Vec<f32>> {
        let logits = self.router.matvec(y)?;
        let x = self.latent_down.matvec(y)?;
        let width = self.norm.len();
        let mut routes = vec![Vec::new(); EXPERTS];
        for (t, row) in logits.chunks_exact(EXPERTS).enumerate() {
            for (i, score) in super::sigmoid_route(row, &self.bias, self.logit_bias, TOP, 3.16)? {
                routes[i].push((t, score));
            }
        }
        let (up, down) = (self.up, self.down);
        let jobs: Vec<_> = routes
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .collect();
        let results = jobs
            .par_iter()
            .map(|&(expert, tokens)| -> Result<Vec<f32>> {
                let mut input = Vec::with_capacity(width * tokens.len());
                for &(t, _) in tokens {
                    input.extend_from_slice(&x[t * width..(t + 1) * width]);
                }
                let mut hidden = up.project(expert, &input)?;
                activate(&mut hidden);
                Ok(down.project(expert, &hidden)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut output = vec![0.; x.len()];
        for ((_, tokens), values) in jobs.into_iter().zip(results) {
            for (&(t, scale), row) in tokens.iter().zip(values.chunks_exact(width)) {
                for (dst, v) in output[t * width..(t + 1) * width].iter_mut().zip(row) {
                    *dst += scale * v;
                }
            }
        }
        for row in output.chunks_exact_mut(width) {
            rms(row, &self.norm, eps);
        }
        self.latent_up.matvec(&output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_schedules() {
        for (depth, experts, mqa) in [(40, 28, 8), (52, 36, 12)] {
            let blocks: Vec<_> = (0..depth).map(|i| layer(depth, i)).collect();
            assert_eq!(blocks.iter().filter(|b| b.1).count(), experts);
            assert_eq!(blocks.iter().filter(|b| b.2).count(), mqa);
            assert_eq!(blocks.iter().filter(|b| b.0 && !b.1).count(), 4);
        }
    }
    #[test]
    fn bias_changes_selection_but_not_mixture_weights() -> Result<()> {
        let mut logits = vec![0.; EXPERTS];
        let mut bias = vec![0.; EXPERTS];
        logits[..TOP].fill(2.);
        bias[TOP] = 1.;
        for flash in [true, false] {
            let top = super::super::sigmoid_route(&logits, &bias, flash, TOP, 3.16)?;
            assert_eq!(top.iter().any(|e| e.0 == TOP), !flash);
            assert!((top.iter().map(|e| e.1).sum::<f32>() - 3.16).abs() < 1e-5);
            if !flash {
                assert!(top[TOP - 1].1 < top[0].1);
            }
        }
        Ok(())
    }
}
