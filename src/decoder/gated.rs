//! Sigmoid-gated GQA and SwiGLU. MiniCPM5 mixes shared and routed
//! experts. Glimmer uses post-normalization and alternating RoPE/NoPE.
use super::{
    BlockWeights, Config, LayerState, Matrix, Result, Tensor, Weights, attend, rms, rotate,
    sigmoid_route,
};
use crate::activation::multiply;

const ACTIVE: usize = 16;
const EXPERTS: usize = 160;

struct Experts<'a> {
    router: Matrix<'a>,
    bias: Vec<f32>,
    banks: [Tensor<'a>; 3],
}

struct Glimmer {
    q: Vec<f32>,
    k: Vec<f32>,
    attention: Vec<f32>,
    feedforward: Vec<f32>,
    local: bool,
}
struct Block<'a> {
    glimmer: Option<Glimmer>,
    norm: Vec<f32>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    out: Matrix<'a>,
    gate: Matrix<'a>,
    post: Vec<f32>,
    up: Matrix<'a>,
    ffn_gate: Matrix<'a>,
    down: Matrix<'a>,
    experts: Option<Experts<'a>>,
}

pub(super) struct Model<'a> {
    blocks: Vec<Block<'a>>,
    freq: Vec<f32>,
}

impl<'a> Model<'a> {
    pub(super) fn load(cfg: &Config, w: &Weights<'a>) -> Result<Self> {
        let glimmer = cfg.model_type == "muse-glimmer";
        let n = cfg.hidden_size;
        let inner = cfg.num_attention_heads * cfg.dim();
        let kv = cfg.kv_width();
        let mut blocks = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let b = BlockWeights {
                w,
                prefix: format!("blk.{i}."),
            };
            let (suffix, f, experts) = if glimmer || i == 0 {
                ("", cfg.intermediate_size, None)
            } else {
                let banks = [
                    b.get("ffn_gate_exps.weight", &[n, 512, EXPERTS])?,
                    b.get("ffn_up_exps.weight", &[n, 512, EXPERTS])?,
                    b.get("ffn_down_exps.weight", &[512, n, EXPERTS])?,
                ];
                if banks
                    .iter()
                    .any(|t| !matches!(t.bank().kind, 8 | 12 | 13 | 14))
                {
                    return Err("unsupported MiniCPM5 expert encoding".into());
                }
                (
                    "_shexp",
                    512,
                    Some(Experts {
                        router: b.matrix("ffn_gate_inp.weight", n, EXPERTS)?,
                        bias: b.vector("exp_probs_b.bias", EXPERTS)?,
                        banks,
                    }),
                )
            };
            blocks.push(Block {
                glimmer: if glimmer {
                    Some(Glimmer {
                        q: b.vector("attn_q_norm.weight", cfg.dim())?,
                        k: b.vector("attn_k_norm.weight", cfg.dim())?,
                        attention: b.vector("post_attention_norm.weight", n)?,
                        feedforward: b.vector("post_ffw_norm.weight", n)?,
                        local: i % 4 != 3,
                    })
                } else {
                    None
                },
                norm: b.vector("attn_norm.weight", n)?,
                q: b.matrix("attn_q.weight", n, inner)?,
                k: b.matrix("attn_k.weight", n, kv)?,
                v: b.matrix("attn_v.weight", n, kv)?,
                out: b.matrix("attn_output.weight", inner, n)?,
                gate: b.matrix("attn_gate.weight", n, inner)?,
                post: b.vector("ffn_norm.weight", n)?,
                up: b.matrix(&format!("ffn_up{suffix}.weight"), n, f)?,
                ffn_gate: b.matrix(&format!("ffn_gate{suffix}.weight"), n, f)?,
                down: b.matrix(&format!("ffn_down{suffix}.weight"), f, n)?,
                experts,
            });
        }
        let freq = (0..cfg.dim() / 2)
            .map(|i| cfg.rope_theta.powf(-2. * i as f32 / cfg.dim() as f32))
            .collect();
        Ok(Self { blocks, freq })
    }

    pub(super) fn place(&mut self, mut visit: impl FnMut(&mut Matrix<'a>)) {
        for b in &mut self.blocks {
            for m in [
                &mut b.q,
                &mut b.k,
                &mut b.v,
                &mut b.out,
                &mut b.gate,
                &mut b.up,
                &mut b.ffn_gate,
                &mut b.down,
            ] {
                visit(m);
            }
            if let Some(e) = &mut b.experts {
                visit(&mut e.router);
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
        let d = cfg.dim();
        let inner = cfg.num_attention_heads * d;
        let kv = cfg.kv_width();
        let phases: Vec<Vec<_>> = (pos..pos + x.len() / n)
            .map(|t| {
                self.freq
                    .iter()
                    .map(|f| (*f * t as f32).sin_cos())
                    .collect()
            })
            .collect();
        let normalize = |rows: &mut [f32], w: &[f32], eps: f32| {
            for v in rows.chunks_exact_mut(w.len()) {
                rms(v, w, eps);
            }
        };
        if cfg.model_type == "muse-glimmer" {
            normalize(x, &vec![1.; n], cfg.rms_norm_eps);
        }
        for (b, state) in self.blocks.iter().zip(history) {
            let mut y = x.to_vec();
            for row in y.chunks_exact_mut(n) {
                rms(row, &b.norm, cfg.rms_norm_eps);
            }
            let mut q = b.q.matvec(&y)?;
            let mut k = b.k.matvec(&y)?;
            let v = b.v.matvec(&y)?;
            if let Some(g) = &b.glimmer {
                normalize(&mut q, &g.q, cfg.rms_norm_eps);
                normalize(&mut k, &g.k, cfg.rms_norm_eps);
            }
            let mut attn = Vec::with_capacity(q.len());
            for (t, phase) in phases.iter().enumerate() {
                let query = &mut q[t * inner..(t + 1) * inner];
                let key = &mut k[t * kv..(t + 1) * kv];
                if b.glimmer.as_ref().is_some_and(|g| g.local) {
                    // The GGUF projections store rotary pairs in adjacent rows.
                    for head in query.chunks_exact_mut(d).chain(key.chunks_exact_mut(d)) {
                        for (pair, &(s, c)) in head.chunks_exact_mut(2).zip(phase) {
                            (pair[0], pair[1]) =
                                (pair[0] * c - pair[1] * s, pair[1] * c + pair[0] * s);
                        }
                    }
                } else if b.glimmer.is_none() {
                    rotate(query, d, phase);
                    rotate(key, d, phase);
                }
                state.keys.append(key);
                state.values.append(&v[t * kv..(t + 1) * kv]);
                let end = pos + t + 1;
                let first = if b.glimmer.as_ref().is_some_and(|g| g.local) {
                    end.saturating_sub(2048)
                } else {
                    0
                };
                attn.extend(attend(
                    query,
                    state,
                    d,
                    kv,
                    first..end,
                    (d as f32).sqrt().recip(),
                ));
            }
            multiply(&mut attn, Some(&b.gate.matvec(&y)?));
            let mut delta = b.out.matvec(&attn)?;
            if let Some(g) = &b.glimmer {
                normalize(&mut delta, &g.attention, 1e-8);
            }
            for (v, u) in x.iter_mut().zip(delta) {
                *v += u;
            }
            y.copy_from_slice(x);
            for row in y.chunks_exact_mut(n) {
                rms(row, &b.post, cfg.rms_norm_eps);
            }
            let mut gate = b.ffn_gate.matvec(&y)?;
            multiply(&mut gate, None);
            for (v, u) in gate.iter_mut().zip(b.up.matvec(&y)?) {
                *v *= u;
            }
            let mut out = b.down.matvec(&gate)?;
            if let Some(e) = &b.experts {
                let mut ids = Vec::new();
                let mut weights = Vec::new();
                for row in e.router.matvec(&y)?.chunks_exact(EXPERTS) {
                    let routes = sigmoid_route(row, &e.bias, false, ACTIVE, 3.66)?;
                    ids.extend(routes.iter().map(|&(id, _)| id));
                    weights.push(std::array::from_fn::<_, ACTIVE, _>(|j| routes[j].1));
                }
                let gpu = e.banks[0]
                    .device()
                    .ok_or("expected MiniCPM5 CUDA expert device")?;
                let mut update = vec![0.; out.len()];
                if !gpu.routed(
                    e.banks.map(|t| t.bank()),
                    None,
                    &ids,
                    &weights,
                    &y,
                    &mut update,
                )? {
                    return Err(
                        "MiniCPM5 needs more CUDA room for the selected expert panel".into(),
                    );
                }
                for (v, u) in out.iter_mut().zip(update) {
                    *v += u;
                }
            }
            if let Some(g) = &b.glimmer {
                normalize(&mut out, &g.feedforward, 1e-8);
            }
            for (v, u) in x.iter_mut().zip(out) {
                *v += u;
            }
        }
        Ok(())
    }
}
