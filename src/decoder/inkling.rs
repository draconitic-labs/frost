//! Inkling 2 Mini. Six entry blocks, a twelve-block core traversed three
//! times with per-pass message gates, and six exit blocks. Each traversal
//! has independent KV and convolution history, sharing only the weights.
use super::{
    BlockWeights, Config, LayerState, Matrix, Result, Rows, Tensor, Weights, rms, sigmoid_route,
};
use crate::activation::multiply;

const N: usize = 2304;
const FF: usize = 1152;
const HEADS: usize = 24;
const D: usize = 128;
const Q: usize = HEADS * D;
const KV: usize = 8 * D;
const REL: usize = 16;
const WINDOW: usize = 1024;
const EXPERTS: usize = 128;
const ACTIVE: usize = 8;
const EPS: f32 = 1e-6;
const TAIL: usize = 3 * (KV + N);
const UNIT: [f32; N] = [1.; N];

fn full(i: usize) -> bool {
    i % 6 == 5
}
pub(super) fn state_widths(index: usize, len: usize) -> (usize, usize) {
    let slots = if full(index) { len } else { len.min(WINDOW) };
    let size = if len == 0 {
        0
    } else {
        slots.saturating_mul(KV).saturating_add(TAIL)
    };
    (size, size)
}
fn normalize(x: &mut [f32], weights: &[f32]) {
    for row in x.chunks_exact_mut(weights.len()) {
        rms(row, weights, EPS);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn probabilities(values: &mut [f32], sink: f32) {
    let max = values.iter().copied().fold(sink, f32::max);
    let mut sum = (sink - max).exp();
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in values {
        *v /= sum;
    }
}

// Completed residual blocks are already normalized. Queries are shared
// across the input panel. Return one token-major panel for each query.
fn pool(blocks: &[Vec<f32>], partial: &[f32], queries: &[f32]) -> Vec<Vec<f32>> {
    let mut last = partial.to_vec();
    normalize(&mut last, &UNIT);
    let mut scores = vec![0.; blocks.len() + 1];
    queries
        .chunks_exact(N)
        .map(|query| {
            let mut out = vec![0.; partial.len()];
            for (t, row) in out.chunks_exact_mut(N).enumerate() {
                let source = |i: usize| &blocks.get(i).unwrap_or(&last)[t * N..(t + 1) * N];
                for (i, v) in scores.iter_mut().enumerate() {
                    *v = dot(query, source(i)) / 48.;
                }
                probabilities(&mut scores, f32::NEG_INFINITY);
                for (i, p) in scores.iter().enumerate() {
                    for (x, v) in row.iter_mut().zip(source(i)) {
                        *x += p * v;
                    }
                }
            }
            out
        })
        .collect()
}

struct MessageGate<'a> {
    down: Matrix<'a>,
    forget: Matrix<'a>,
    gain: Matrix<'a>,
}
impl<'a> MessageGate<'a> {
    fn load(b: &BlockWeights<'_, 'a>, role: &str) -> Result<Self> {
        let project = |what: &str, cols, rows| {
            b.matrix(&format!("loop_{role}_ctrl_{what}.weight"), cols, rows)
        };
        Ok(Self {
            down: project("down", 2 * N, 64)?,
            forget: project("forget", 64, N)?,
            gain: project("gain", 64, N)?,
        })
    }
    fn apply(&self, x: &mut [f32], message: &[f32]) -> Result<()> {
        let mut paired = Vec::with_capacity(x.len() * 2);
        for (a, b) in x.chunks_exact(N).zip(message.chunks_exact(N)) {
            paired.extend_from_slice(a);
            paired.extend_from_slice(b);
        }
        normalize(&mut paired, &UNIT);
        let z = self.down.matvec(&paired)?;
        let forget = self.forget.matvec(&z)?;
        let gain = self.gain.matvec(&z)?;
        for (((a, b), f), g) in x.iter_mut().zip(message).zip(forget).zip(gain) {
            *a = (1. - f.tanh()) * *a + g.tanh() * b;
        }
        Ok(())
    }
}
struct Feedback<'a> {
    queries: Vec<f32>,
    gates: [MessageGate<'a>; 4],
}
struct Convolution<'a> {
    taps: [Vec<f32>; 4],
    dynamic: Option<Matrix<'a>>,
}
impl<'a> Convolution<'a> {
    fn load(b: &BlockWeights<'_, 'a>, role: &str, width: usize, dynamic: bool) -> Result<Self> {
        let t = b.get(&format!("{role}_conv.weight"), &[4, width])?;
        let mut taps = std::array::from_fn(|_| vec![0.; width]);
        for i in 0..width {
            let mut row = [0.; 4];
            t.row(i, &mut row)?;
            // Static depthwise kernels are stored oldest-to-current.
            // A dynamic kernel is indexed by lag, starting at the current token.
            if !dynamic {
                row.reverse();
            }
            for (tap, v) in taps.iter_mut().zip(row) {
                tap[i] = v;
            }
        }
        let dynamic = if dynamic {
            Some(b.matrix(&format!("{role}_conv_proj.weight"), N, 32)?)
        } else {
            None
        };
        Ok(Self { taps, dynamic })
    }

    fn apply(&self, x: &mut [f32], history: &mut [f32], input: &[f32]) -> Result<()> {
        let width = self.taps[0].len();
        let weights = self.dynamic.as_ref().map(|m| m.matvec(input)).transpose()?;
        let divisor = if weights.is_some() { 3. } else { 5_f32.sqrt() };
        let mut current = vec![0.; width];
        for (t, row) in x.chunks_exact_mut(width).enumerate() {
            current.copy_from_slice(row);
            let w = weights.as_ref().map(|v| &v[t * 32..(t + 1) * 32]);
            for (lag, tap) in self.taps.iter().enumerate() {
                let source = if lag == 0 {
                    &current[..]
                } else {
                    &history[(lag - 1) * width..lag * width]
                };
                for (j, (a, &v)) in row.iter_mut().zip(source).enumerate() {
                    let extra = w.map_or(0., |v| v[(j / D) * 4 + lag]);
                    *a += (tap[j] + extra) * v;
                }
            }
            for a in row {
                *a /= divisor;
            }
            history.copy_within(..2 * width, width);
            history[..width].copy_from_slice(&current);
        }
        Ok(())
    }
}

struct Block<'a> {
    attn_queries: Vec<f32>,
    ffn_query: Vec<f32>,
    norms: Vec<Vec<f32>>,
    ffn_norm: Vec<f32>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    gate: Matrix<'a>,
    out: Matrix<'a>,
    relative: Matrix<'a>,
    sink: Matrix<'a>,
    q_scale: Vec<f32>,
    rel_scale: Vec<f32>,
    rel_bias: Vec<f32>,
    key_conv: Convolution<'a>,
    value_conv: Convolution<'a>,
    post_attention: Convolution<'a>,
    post_ffn: Convolution<'a>,
    router: Matrix<'a>,
    bias: Vec<f32>,
    experts: [Tensor<'a>; 2],
    feedback: Option<Feedback<'a>>,
}

pub(super) struct Model<'a> {
    embedding_norm: Vec<f32>,
    blocks: Vec<Block<'a>>,
    output_query: Vec<f32>,
}

fn rows(b: &BlockWeights<'_, '_>, name: &str, width: usize, count: usize) -> Result<Vec<f32>> {
    if count == 1 {
        return b.vector(name, width);
    }
    let t = b.get(name, &[width, count])?;
    let mut out = vec![0.; width * count];
    for (i, row) in out.chunks_exact_mut(width).enumerate() {
        t.row(i, row)?;
    }
    if out.iter().any(|a| !a.is_finite()) {
        return Err("invalid Inkling coefficient".into());
    }
    Ok(out)
}

impl<'a> Model<'a> {
    pub(super) fn load(cfg: &Config, w: &Weights<'a>) -> Result<Self> {
        if cfg.num_hidden_layers != 48 || cfg.hidden_size != N {
            return Err("invalid Inkling pass geometry".into());
        }
        let root = BlockWeights {
            w,
            prefix: String::new(),
        };
        let embedding_norm = root.vector("token_embd_norm.weight", N)?;
        let output_query = root.vector("output_res_query.weight", N)?;
        let mut blocks = Vec::new();
        for i in 0..24 {
            let b = BlockWeights {
                w,
                prefix: format!("blk.{i}."),
            };
            let norms = if full(i) {
                ["q", "k", "v"]
                    .map(|r| b.vector(&format!("attn_{r}_inp_norm.weight"), N))
                    .into_iter()
                    .collect::<Result<Vec<_>>>()?
            } else {
                vec![b.vector("attn_norm.weight", N)?]
            };
            let feedback = if (6..18).contains(&i) {
                Some(Feedback {
                    queries: rows(&b, "loop_msg_query.weight", N, 4)?,
                    gates: [
                        MessageGate::load(&b, "q")?,
                        MessageGate::load(&b, "k")?,
                        MessageGate::load(&b, "v")?,
                        MessageGate::load(&b, "ffn")?,
                    ],
                })
            } else {
                None
            };
            let experts = [
                b.get("ffn_gate_up_exps.weight", &[N, FF * 2, EXPERTS])?,
                b.get("ffn_down_exps.weight", &[FF, N, EXPERTS])?,
            ];
            if !matches!(experts[0].bank().kind, 8 | 12) || !matches!(experts[1].bank().kind, 6 | 8)
            {
                return Err("unsupported Inkling expert encoding".into());
            }
            blocks.push(Block {
                attn_queries: if i == 0 {
                    Vec::new()
                } else {
                    rows(&b, "attn_res_query.weight", N, norms.len())?
                },
                ffn_query: b.vector("ffn_res_query.weight", N)?,
                norms,
                ffn_norm: b.vector("ffn_norm.weight", N)?,
                q: b.matrix("attn_q.weight", N, Q)?,
                k: b.matrix("attn_k.weight", N, KV)?,
                v: b.matrix("attn_v.weight", N, KV)?,
                gate: b.matrix("attn_gate.weight", N, Q)?,
                out: b.matrix("attn_output.weight", Q, N)?,
                relative: b.matrix("attn_rel.weight", N, HEADS * REL)?,
                sink: b.matrix("attn_sink_proj.weight", N, HEADS)?,
                q_scale: rows(&b, "attn_q_clip.weight", D, HEADS)?,
                rel_scale: rows(&b, "attn_rel_clip.weight", REL, HEADS)?,
                rel_bias: rows(&b, "attn_rel_bias.weight", REL, WINDOW)?,
                key_conv: Convolution::load(&b, "attn_k", KV, full(i))?,
                value_conv: Convolution::load(&b, "attn_v", KV, full(i))?,
                post_attention: Convolution::load(&b, "attn_post", N, false)?,
                post_ffn: Convolution::load(&b, "ffn_post", N, false)?,
                router: b.matrix("ffn_gate_inp.weight", N, EXPERTS)?,
                bias: b.vector("exp_probs_b.bias", EXPERTS)?,
                experts,
                feedback,
            });
        }
        Ok(Self {
            embedding_norm,
            blocks,
            output_query,
        })
    }

    pub(super) fn place(&mut self, mut visit: impl FnMut(&mut Matrix<'a>)) {
        for b in &mut self.blocks {
            for m in [
                &mut b.q,
                &mut b.k,
                &mut b.v,
                &mut b.out,
                &mut b.gate,
                &mut b.relative,
                &mut b.sink,
                &mut b.router,
            ] {
                visit(m);
            }
            for conv in [&mut b.key_conv, &mut b.value_conv] {
                if let Some(m) = &mut conv.dynamic {
                    visit(m);
                }
            }
            if let Some(f) = &mut b.feedback {
                for g in &mut f.gates {
                    visit(&mut g.down);
                    visit(&mut g.forget);
                    visit(&mut g.gain);
                }
            }
        }
    }
    pub(super) fn run(&self, pos: usize, x: &mut [f32], history: &mut [LayerState]) -> Result<()> {
        normalize(x, &self.embedding_norm);
        let mut blocks = Vec::new();
        for (i, state) in history[..6].iter_mut().enumerate() {
            self.blocks[i].run(i, pos, x, state, &mut blocks, None)?;
        }
        // Every pass starts from the same prefix. The previous pass feeds
        // back its two completed core segments through four learned queries.
        let prefix = x.to_vec();
        let boundary = blocks.len();
        for pass in 0..3 {
            let previous = if pass > 0 {
                let mut previous = blocks.split_off(boundary + 1);
                blocks.truncate(boundary);
                previous.push(x.to_vec());
                x.copy_from_slice(&prefix);
                Some(previous)
            } else {
                None
            };
            for i in 6..18 {
                let slot = if pass == 0 {
                    i
                } else {
                    24 + (pass - 1) * 12 + i - 6
                };
                self.blocks[i].run(
                    i,
                    pos,
                    x,
                    &mut history[slot],
                    &mut blocks,
                    previous.as_deref(),
                )?;
            }
        }
        for (i, state) in history[..24].iter_mut().enumerate().skip(18) {
            self.blocks[i].run(i, pos, x, state, &mut blocks, None)?;
        }
        x.copy_from_slice(&pool(&blocks, x, &self.output_query)[0]);
        Ok(())
    }
}

fn clip(x: &mut [f32], threshold: f32, scale: f32) {
    let factor = (threshold / (dot(x, x).sqrt() + 1e-6)).min(1.) * scale;
    for v in x {
        *v *= factor;
    }
}

fn cache(
    rows: &mut Rows,
    slot: usize,
    pos: usize,
    count: usize,
) -> Result<(&mut [f32], &mut [f32], &mut [f32])> {
    let Rows::Source(data) = rows else {
        return Err("expected Inkling FP32 state".into());
    };
    if data.len() != state_widths(slot, pos).0 {
        return Err("wrong Inkling KV or convolution extent".into());
    }
    data.resize(state_widths(slot, pos + count).0, 0.);
    let (tails, kv) = data.split_at_mut(TAIL);
    let (head, post) = tails.split_at_mut(3 * KV);
    Ok((head, post, kv))
}

impl Block<'_> {
    fn attend(
        &self,
        pos: usize,
        wide: bool,
        input: &[Vec<f32>],
        keys: &mut [f32],
        values: &mut [f32],
        (key_tail, value_tail): (&mut [f32], &mut [f32]),
    ) -> Result<Vec<f32>> {
        let query = &input[0];
        let key = input.get(1).unwrap_or(query);
        let value = input.get(2).unwrap_or(query);
        let mut q = self.q.matvec(query)?;
        let mut k = self.k.matvec(key)?;
        let mut v = self.v.matvec(value)?;
        let mut rel = self.relative.matvec(query)?;
        let sinks = self.sink.matvec(query)?;
        self.key_conv.apply(&mut k, key_tail, key)?;
        self.value_conv.apply(&mut v, value_tail, value)?;
        for head in k.chunks_exact_mut(D) {
            clip(head, 22.627417, 1.);
        }
        normalize(&mut v, &UNIT[..D]);

        let mut output = vec![0.; q.len()];
        let mut scores = Vec::new();
        let row = |t: usize| if wide { t } else { t % WINDOW };
        for t in 0..query.len() / N {
            let current = pos + t;
            let begin = if wide {
                0
            } else {
                (current + 1).saturating_sub(WINDOW)
            };
            let tau = if wide {
                1. + 0.1 * (((current + 1) as f32 / 8192.).max(1.)).ln()
            } else {
                1.
            };
            let dst = row(current) * KV;
            keys[dst..dst + KV].copy_from_slice(&k[t * KV..(t + 1) * KV]);
            values[dst..dst + KV].copy_from_slice(&v[t * KV..(t + 1) * KV]);
            for h in 0..HEADS {
                let offset = (t * HEADS + h) * D;
                let query = &mut q[offset..offset + D];
                let bias = &mut rel[(t * HEADS + h) * REL..][..REL];
                for (x, s) in query.iter_mut().zip(&self.q_scale[h * D..]) {
                    *x *= s;
                }
                for (x, s) in bias.iter_mut().zip(&self.rel_scale[h * REL..]) {
                    *x *= s;
                }
                clip(query, 22.627417, tau);
                clip(bias, 8., tau);
                let col = h / 3 * D;
                scores.clear();
                for j in begin..=current {
                    let start = row(j) * KV + col;
                    let mut s = dot(query, &keys[start..start + D]) * (D as f32).sqrt().recip();
                    let distance = current - j;
                    if distance < WINDOW {
                        s += dot(bias, &self.rel_bias[distance * REL..][..REL]);
                    }
                    scores.push(s);
                }
                probabilities(&mut scores, sinks[t * HEADS + h]);
                let target = &mut output[offset..offset + D];
                for (j, &weight) in (begin..=current).zip(&scores) {
                    let start = row(j) * KV + col;
                    for (y, v) in target.iter_mut().zip(&values[start..start + D]) {
                        *y += weight * v;
                    }
                }
            }
        }
        multiply(&mut output, Some(&self.gate.matvec(query)?));
        self.out.matvec(&output)
    }

    fn run(
        &self,
        index: usize,
        pos: usize,
        x: &mut [f32],
        state: &mut LayerState,
        blocks: &mut Vec<Vec<f32>>,
        previous: Option<&[Vec<f32>]>,
    ) -> Result<()> {
        let messages = match (previous, &self.feedback) {
            (Some([first, last]), Some(f)) => Some((
                &f.gates,
                pool(std::slice::from_ref(first), last, &f.queries),
            )),
            (None, _) => None,
            _ => return Err("invalid Inkling feedback boundary".into()),
        };
        let mut inputs = if index == 0 {
            vec![x.to_vec()]
        } else {
            pool(blocks, x, &self.attn_queries)
        };
        if let Some((gates, panels)) = &messages {
            inputs.resize(3, inputs[0].clone());
            for i in 0..3 {
                gates[i].apply(&mut inputs[i], &panels[i])?;
            }
        }
        for (i, input) in inputs.iter_mut().enumerate() {
            normalize(input, &self.norms[i % self.norms.len()]);
        }
        let count = x.len() / N;
        let (key_tail, post_a, keys) = cache(&mut state.keys, index, pos, count)?;
        let (value_tail, post_f, values) = cache(&mut state.values, index, pos, count)?;
        let mut delta = self.attend(
            pos,
            full(index),
            &inputs,
            keys,
            values,
            (key_tail, value_tail),
        )?;
        self.post_attention.apply(&mut delta, post_a, &[])?;
        if index.is_multiple_of(6) {
            normalize(x, &UNIT);
            blocks.push(x.to_vec());
            x.copy_from_slice(&delta);
        } else {
            for (a, b) in x.iter_mut().zip(delta) {
                *a += b;
            }
        }
        let mut y = pool(blocks, x, &self.ffn_query).pop().unwrap();
        if let Some((gates, panels)) = &messages {
            gates[3].apply(&mut y, &panels[3])?;
        }
        normalize(&mut y, &self.ffn_norm);
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        for logits in self.router.matvec(&y)?.chunks_exact(EXPERTS) {
            let route = sigmoid_route(logits, &self.bias, false, ACTIVE, 8.)?;
            ids.extend(route.iter().map(|&(i, _)| i));
            weights.push(std::array::from_fn(|j| route[j].1));
        }
        let mut result = vec![0.; y.len()];
        let gpu = self.experts[0]
            .device()
            .ok_or("expected Inkling CUDA expert device")?;
        if !gpu.routed_situ(
            self.experts.map(|t| t.bank()),
            &ids,
            &weights,
            &y,
            &mut result,
        )? {
            return Err("Inkling needs more CUDA room for the active expert panel".into());
        }
        self.post_ffn.apply(&mut result, post_f, &[])?;
        for (a, b) in x.iter_mut().zip(result) {
            *a += b;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_ring_wraps_but_global_cache_grows_across_all_passes() {
        for i in 0..48 {
            let (a, b) = state_widths(i, WINDOW + 9);
            assert_eq!(a, b);
            assert_eq!(a, TAIL + KV * (WINDOW + if i % 6 == 5 { 9 } else { 0 }));
            assert_eq!(state_widths(i, 0), (0, 0));
        }
    }
    #[test]
    fn causal_convolution_is_partition_invariant() -> Result<()> {
        let conv = Convolution {
            taps: [vec![1.], vec![2.], vec![3.], vec![4.]],
            dynamic: None,
        };
        let mut all = [1., 2., 3., 4., 5.];
        let mut split = all;
        let mut tail = [0.; 3];
        conv.apply(&mut all, &mut [0.; 3], &[])?;
        conv.apply(&mut split[..2], &mut tail, &[])?;
        conv.apply(&mut split[2..], &mut tail, &[])?;
        assert_eq!(all, split);
        assert_eq!(tail, [5., 4., 3.]);
        assert!((all[3] - 24. / 5f32.sqrt()).abs() < 1e-5);
        Ok(())
    }
}
