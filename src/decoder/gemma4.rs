//! Gemma 4 E4B text path. The final eighteen blocks consume the last
//! sliding/global KV pair. Their exported copies are never cached twice.
use super::{BlockWeights, Config, LayerState, Matrix, Result, Weights, attend, rms, rotate};

const INDEPENDENT: usize = 24;
const PLE: usize = 256;
fn global(i: usize) -> bool {
    i % 6 == 5
}
fn dim(i: usize) -> usize {
    if global(i) { 512 } else { 256 }
}
fn source(i: usize) -> usize {
    if i < INDEPENDENT {
        i
    } else if global(i) {
        23
    } else {
        22
    }
}
pub(super) fn state_widths(i: usize, len: usize) -> (usize, usize) {
    let n = if i < INDEPENDENT {
        len.saturating_mul(2 * dim(i))
    } else {
        0
    };
    (n, n)
}

struct Kv<'a> {
    k: Matrix<'a>,
    v: Matrix<'a>,
    norm: Vec<f32>,
}
struct Block<'a> {
    norm: Vec<f32>,
    q: Matrix<'a>,
    qnorm: Vec<f32>,
    kv: Option<Kv<'a>>,
    out: Matrix<'a>,
    attn_post: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
    ffn_post: Vec<f32>,
    input: Matrix<'a>,
    project: Matrix<'a>,
    post: Vec<f32>,
    scale: f32,
}
pub(super) struct Model<'a> {
    blocks: Vec<Block<'a>>,
    per_token: Matrix<'a>,
    projection: Matrix<'a>,
    projection_norm: Vec<f32>,
    freq: [Vec<f32>; 2],
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978846 * x * (1.0 + 0.044715 * x * x)).tanh())
}

impl<'a> Model<'a> {
    pub(super) fn load(cfg: &Config, w: &Weights<'a>) -> Result<Self> {
        let n = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let root = BlockWeights {
            w,
            prefix: String::new(),
        };
        let factors = root.vector("rope_freqs.weight", 256)?;
        if factors.iter().any(|&v| v <= 0.) {
            return Err("invalid Gemma frequency factors".into());
        }
        let freq = [
            (0..128)
                .map(|j| 10000_f32.powf(-(j as f32) / 128.))
                .collect(),
            (0..256)
                .map(|j| cfg.rope_theta.powf(-(j as f32) / 256.) / factors[j])
                .collect(),
        ];
        let mut blocks = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let b = BlockWeights {
                w,
                prefix: format!("blk.{i}."),
            };
            let d = dim(i);
            let inner = d * cfg.num_attention_heads;
            let kw = d * cfg.num_key_value_heads;
            let kv = Kv {
                k: b.matrix("attn_k.weight", n, kw)?,
                v: b.matrix("attn_v.weight", n, kw)?,
                norm: b.vector("attn_k_norm.weight", d)?,
            };
            blocks.push(Block {
                norm: b.vector("attn_norm.weight", n)?,
                q: b.matrix("attn_q.weight", n, inner)?,
                qnorm: b.vector("attn_q_norm.weight", d)?,
                kv: (i < INDEPENDENT).then_some(kv),
                out: b.matrix("attn_output.weight", inner, n)?,
                attn_post: b.vector("post_attention_norm.weight", n)?,
                ffn_norm: b.vector("ffn_norm.weight", n)?,
                gate: b.matrix("ffn_gate.weight", n, f)?,
                up: b.matrix("ffn_up.weight", n, f)?,
                down: b.matrix("ffn_down.weight", f, n)?,
                ffn_post: b.vector("post_ffw_norm.weight", n)?,
                input: b.matrix("inp_gate.weight", n, PLE)?,
                project: b.matrix("proj.weight", PLE, n)?,
                post: b.vector("post_norm.weight", n)?,
                scale: b.vector("layer_output_scale.weight", 1)?[0],
            });
        }
        let width = cfg.num_hidden_layers * PLE;
        Ok(Self {
            blocks,
            per_token: root.matrix("per_layer_token_embd.weight", width, cfg.vocab_size)?,
            projection: root.matrix("per_layer_model_proj.weight", n, width)?,
            projection_norm: root.vector("per_layer_proj_norm.weight", PLE)?,
            freq,
        })
    }
    pub(super) fn place(&mut self, mut visit: impl FnMut(&mut Matrix<'a>)) {
        visit(&mut self.projection);
        for b in &mut self.blocks {
            for m in [
                &mut b.q,
                &mut b.out,
                &mut b.gate,
                &mut b.up,
                &mut b.down,
                &mut b.input,
                &mut b.project,
            ] {
                visit(m);
            }
            if let Some(kv) = &mut b.kv {
                visit(&mut kv.k);
                visit(&mut kv.v);
            }
        }
    }

    pub(super) fn run(
        &self,
        cfg: &Config,
        pos: usize,
        ids: &[u32],
        x: &mut [f32],
        history: &mut [LayerState],
    ) -> Result<()> {
        let n = cfg.hidden_size;
        let width = PLE * self.blocks.len();
        let eps = cfg.rms_norm_eps;
        let norm = |v: &mut [f32], w: &[f32]| {
            for row in v.chunks_exact_mut(w.len()) {
                rms(row, w, eps);
            }
        };
        let add = |x: &mut [f32], mut y: Vec<f32>, w: &[f32]| {
            norm(&mut y, w);
            for (a, b) in x.iter_mut().zip(y) {
                *a += b;
            }
        };
        let scale = (n as f32).sqrt();
        for v in x.iter_mut() {
            *v *= scale;
        }
        let mut inputs = self.projection.matvec(x)?;
        for v in &mut inputs {
            *v /= scale;
        }
        norm(&mut inputs, &self.projection_norm);
        for (a, b) in inputs.iter_mut().zip(self.per_token.embeddings(ids)?) {
            *a = (*a + 16. * b) * std::f32::consts::FRAC_1_SQRT_2;
        }
        let phases = self.freq.each_ref().map(|freq| {
            (pos..pos + ids.len())
                .map(|t| {
                    freq.iter()
                        .map(|f| (*f * t as f32).sin_cos())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        });
        let unit = [1.; 512];
        for (i, b) in self.blocks.iter().enumerate() {
            let d = dim(i);
            let inner = d * cfg.num_attention_heads;
            let kw = d * cfg.num_key_value_heads;
            let phase = &phases[usize::from(global(i))];
            let mut y = x.to_vec();
            norm(&mut y, &b.norm);
            let mut q = b.q.matvec(&y)?;
            norm(&mut q, &b.qnorm);
            if let Some(kv) = &b.kv {
                let mut k = kv.k.matvec(&y)?;
                let mut v = kv.v.matvec(&y)?;
                norm(&mut k, &kv.norm);
                norm(&mut v, &unit[..d]);
                for ((key, val), p) in k.chunks_exact_mut(kw).zip(v.chunks_exact(kw)).zip(phase) {
                    rotate(key, d, p);
                    history[i].keys.append(key);
                    history[i].values.append(val);
                }
            }
            let mut attn = Vec::with_capacity(q.len());
            for (t, query) in q.chunks_exact_mut(inner).enumerate() {
                rotate(query, d, &phase[t]);
                let end = pos + t + 1;
                let first = if global(i) {
                    0
                } else {
                    end.saturating_sub(512)
                };
                attn.extend(attend(query, &history[source(i)], d, kw, first..end, 1.));
            }
            add(x, b.out.matvec(&attn)?, &b.attn_post);
            y.copy_from_slice(x);
            norm(&mut y, &b.ffn_norm);
            let mut gate = b.gate.matvec(&y)?;
            for (a, u) in gate.iter_mut().zip(b.up.matvec(&y)?) {
                *a = gelu(*a) * u;
            }
            add(x, b.down.matvec(&gate)?, &b.ffn_post);
            let mut g = b.input.matvec(x)?;
            for (row, token) in g.chunks_exact_mut(PLE).zip(inputs.chunks_exact(width)) {
                for (a, u) in row.iter_mut().zip(&token[i * PLE..][..PLE]) {
                    *a = gelu(*a) * u;
                }
            }
            add(x, b.project.matvec(&g)?, &b.post);
            for v in x.iter_mut() {
                *v *= b.scale;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_history_only_reads_the_correct_window() {
        for i in 0..42 {
            let from = source(i);
            assert_eq!(global(i), global(from));
            assert!(from <= i && from < 24);
            assert_eq!(state_widths(i, 7).0 == 0, i >= 24);
        }
        assert_eq!(source(24), 22);
        assert_eq!(source(41), 23);
    }
}
