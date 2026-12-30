mod gated;
mod gemma4;
mod inkling;
pub(crate) mod nemochonk;
mod qwen35;
mod talon;

use crate::device::{
    DENSE_BF16, Device,
    dense::{Pages, Stage},
};
use crate::engine::Result;
use crate::pack::{
    Tensors,
    quant::{self, FP4, Q8},
};
use crate::weights::{Tensor, Weights};
use half::{bf16 as Bf16, f16};
use safetensors::Dtype;
use serde::Deserialize;
use std::convert::TryInto;
use std::sync::Arc;

#[derive(Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub head_dim: Option<usize>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub(crate) rms_norm_eps: f32,
    index_norm_eps: Option<f32>,
    rope_theta: f32,
    hidden_act: String,
    attention_bias: bool,
    pub tie_word_embeddings: bool,
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    rope_interleaved: bool,
    #[serde(default)]
    use_sliding_window: bool,
}

impl Config {
    pub fn dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub(crate) fn offload_only(&self) -> bool {
        matches!(
            self.model_type.as_str(),
            "qwen35" | "nemochonk" | "minicpm5_moe" | "gemma4" | "muse-glimmer" | "inkling2_loop"
        )
    }

    pub(crate) fn state_widths(&self, index: usize, len: usize) -> (usize, usize) {
        if self.model_type == "inkling2_loop" {
            return inkling::state_widths(index, len);
        }
        if self.model_type == "gemma4" {
            return gemma4::state_widths(index, len);
        }
        if self.model_type == "nemochonk" {
            return nemochonk::state_widths(self, index, len);
        }
        if self.model_type == "qwen35" {
            return qwen35::state_widths(self, index, len);
        }
        let width = len.saturating_mul(self.kv_width());
        (width, width)
    }

    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.dim()
    }
}

// The compact program shares sealed 16-position pages. A retained tail
// is copied only when another branch appends to the same page.
#[derive(Clone)]
pub enum Rows {
    Source(Vec<f32>),
    Packed(Vec<Arc<Vec<Bf16>>>),
}
impl Rows {
    pub fn new(packed: bool) -> Self {
        if packed {
            Self::Packed(Vec::new())
        } else {
            Self::Source(Vec::new())
        }
    }
    pub fn append(&mut self, row: &[f32]) {
        match self {
            Self::Source(v) => v.extend_from_slice(row),
            Self::Packed(pages) => {
                if pages.last().is_none_or(|p| p.len() == 16 * row.len()) {
                    pages.push(Arc::new(Vec::with_capacity(16 * row.len())));
                }
                let page = Arc::make_mut(pages.last_mut().unwrap());
                // A COW clone or restored partial page can have capacity=len.
                // Geometric growth here would retain up to 30 charged-as-16 rows.
                page.reserve_exact(16 * row.len() - page.len());
                page.extend(row.iter().map(|&x| Bf16::from_f32(x)));
            }
        }
    }
    fn truncate(&mut self, len: usize, width: usize) {
        match self {
            Self::Source(v) => v.truncate(len * width),
            Self::Packed(pages) => {
                pages.truncate(len.div_ceil(16));
                if !len.is_multiple_of(16) {
                    Arc::make_mut(pages.last_mut().unwrap()).truncate((len % 16) * width);
                }
            }
        }
    }
    fn at(&self, pos: usize, stride: usize, j: usize) -> f32 {
        match self {
            Self::Source(v) => v[pos * stride + j],
            Self::Packed(pages) => pages[pos / 16][(pos % 16) * stride + j].to_f32(),
        }
    }
}
#[derive(Clone)]
pub struct LayerState {
    pub keys: Rows,
    pub values: Rows,
}

#[derive(Clone)]
pub enum History {
    Host(Vec<LayerState>),
    Cuda(Vec<Pages>),
}

#[derive(Clone)]
pub struct State {
    pub past: History,
    pub len: usize,
    pub hidden: Vec<f32>,
}

pub(crate) enum Source<'a> {
    Safe(Tensors<'a>, bool, Option<&'a Device>),
    Talon(Tensors<'a>),
    Strata(&'a crate::strata::Store, &'a Device),
    Gguf(Weights<'a>),
}
#[derive(Clone, Copy)]
enum External<'a> {
    Talon,
    Strata(&'a crate::strata::Store, usize, &'a Device),
    Gguf(Tensor<'a>),
}
pub(crate) struct Matrix<'a> {
    prefix: Option<External<'a>>,
    pub(crate) device: Option<&'a Device>,
    pub(crate) compact: Option<(u32, usize, f32)>,
    pub(crate) data: &'a [u8],
    pub(crate) cols: usize,
}

fn bf16(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
}

impl<'a> Matrix<'a> {
    fn new(source: &Source<'a>, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let (tensors, packed, device) = match source {
            Source::Gguf(weights) => {
                let t = crate::gguf::tensor(weights, name, &[cols, rows])?;
                return Ok(Self {
                    prefix: Some(External::Gguf(t)),
                    device: t.device(),
                    compact: None,
                    data: t.bank().data,
                    cols,
                });
            }
            Source::Strata(store, device) => {
                let idx = store.index(name, &[rows, cols])?;
                return Ok(Self {
                    prefix: Some(External::Strata(store, idx, device)),
                    device: None,
                    data: &[],
                    compact: None,
                    cols,
                });
            }
            Source::Safe(t, packed, d) => (t, *packed, *d),
            Source::Talon(t) => (t, false, None),
        };
        let view = tensors.get(name).ok_or_else(|| format!("missing {name}"))?;
        if packed {
            if !cols.is_multiple_of(32) {
                return Err("unaligned compact matrix".into());
            }
            let (kind, stride, scale) =
                if matches!(name, "lm_head.weight" | "model.embed_tokens.weight") {
                    (Q8, cols / 32 * 34, 1.)
                } else {
                    let v = tensors
                        .get(&format!("{name}.scale"))
                        .ok_or("missing tensor scale")?;
                    if v.dtype() != Dtype::F32 || v.shape() != [1] {
                        return Err("invalid tensor scale".into());
                    }
                    (FP4, cols / 16 * 9, f32::from_le_bytes(v.data().try_into()?))
                };
            if view.dtype() != Dtype::U8
                || view.shape() != [rows, stride]
                || !scale.is_finite()
                || scale <= 0.
            {
                return Err(format!("invalid compact tensor {name}").into());
            }
            return Ok(Self {
                prefix: None,
                device,
                data: view.data(),
                cols,
                compact: Some((kind, stride, scale)),
            });
        }
        if view.dtype() != Dtype::BF16 || view.shape() != [rows, cols] {
            return Err(format!("unsupported type or shape for {name}").into());
        }
        Ok(Self {
            prefix: matches!(source, Source::Talon(_)).then_some(External::Talon),
            device,
            data: view.data(),
            compact: None,
            cols,
        })
    }

    // The GGUF directory already checked the block multiple, byte stride
    // and extent. Both existing CUDA entry points require full 32-lane rows.
    pub(crate) fn gguf_projection(&self) -> Option<crate::device::ExpertBank<'a>> {
        let Some(External::Gguf(t)) = self.prefix else {
            return None;
        };
        let b = t.bank();
        (b.width.is_multiple_of(32)
            && matches!(b.kind, 0 | 1 | 6 | 8 | 12 | 13 | 14 | 21 | 23 | 30))
        .then_some(b)
    }

    fn embeddings(&self, ids: &[u32]) -> Result<Vec<f32>> {
        // Strata rows can span variable-length chunks; its decoder runs
        // single inputs and manages its own file reads.
        if let Some(External::Strata(store, id, gpu)) = self.prefix {
            let mut x = Vec::with_capacity(ids.len() * self.cols);
            for &token in ids {
                x.extend(store.row(id, token as usize, gpu)?);
            }
            return Ok(x);
        }
        let mut x = vec![0.; ids.len() * self.cols];
        if let Some(External::Gguf(t)) = self.prefix {
            t.gather(ids, &mut x)?;
        } else {
            let stride = self.compact.map_or(self.cols * 2, |(_, stride, _)| stride);
            crate::gather::embeddings(self.data, stride, ids, &mut x, self.cols, |src, dst| {
                if let Some((kind, _, scale)) = self.compact {
                    quant::decode(src, kind, scale, dst);
                } else {
                    for (v, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
                        *v = bf16(b[0], b[1]);
                    }
                }
            })?;
        }
        Ok(x)
    }

    fn matvec(&self, x: &[f32]) -> Result<Vec<f32>> {
        match self.prefix {
            Some(External::Talon) => return talon::project(self.data, self.cols, x),
            Some(External::Strata(store, id, gpu)) => return store.project(id, gpu, x),
            Some(External::Gguf(t)) => {
                let rows = t.dims()[1];
                let mut out = vec![0.; rows * (x.len() / self.cols)];
                t.project_many(x, 0, rows, &mut out)?;
                return Ok(out);
            }
            None => {}
        }
        if let Some((kind, stride, scale)) = self.compact {
            if let Some(gpu) = self.device {
                let mut out = vec![0.; self.data.len() / stride * (x.len() / self.cols)];
                if gpu.project_compact(kind, self.data, self.cols, stride, scale, x, &mut out)? {
                    return Ok(out);
                }
            }
            return Ok(x
                .chunks_exact(self.cols)
                .flat_map(|v| quant::project(self.data, kind, scale, stride, v))
                .collect());
        }
        if let Some(gpu) = self.device {
            let mut out = vec![0.0; self.data.len() / (2 * self.cols)];
            if gpu.project(
                DENSE_BF16,
                self.data,
                self.cols,
                self.cols * 2,
                false,
                x,
                &mut out,
            )? {
                return Ok(out);
            }
        }
        debug_assert_eq!(self.cols, x.len());
        let dot = |row: &[u8]| {
            // Independent lanes keep the reduction order explicit and permit SIMD.
            let mut sums = [0.0f32; 8];
            let mut w = row.chunks_exact(16);
            let mut input = x.chunks_exact(8);
            for (block, xs) in w.by_ref().zip(input.by_ref()) {
                let block: &[u8; 16] = block.try_into().unwrap();
                let xs: &[f32; 8] = xs.try_into().unwrap();
                for i in 0..8 {
                    sums[i] += bf16(block[2 * i], block[2 * i + 1]) * xs[i];
                }
            }
            let mut sum = sums.iter().sum::<f32>();
            for (b, v) in w.remainder().chunks_exact(2).zip(input.remainder()) {
                sum += bf16(b[0], b[1]) * v;
            }
            sum
        };
        if self.data.len() >= 4 << 20 {
            use rayon::prelude::*;
            Ok(self.data.par_chunks_exact(2 * self.cols).map(dot).collect())
        } else {
            Ok(self.data.chunks_exact(2 * self.cols).map(dot).collect())
        }
    }
}

pub(crate) struct Layer<'a> {
    pub(crate) norm: Vec<f32>,
    pub(crate) post: Vec<f32>,
    pub(crate) q: Matrix<'a>,
    pub(crate) k: Matrix<'a>,
    pub(crate) v: Matrix<'a>,
    pub(crate) o: Matrix<'a>,
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) gate: Matrix<'a>,
    pub(crate) up: Matrix<'a>,
    pub(crate) down: Matrix<'a>,
    pub(crate) mix: Vec<[f32; 4]>,
}

// Selection bias acts on the router logits (Flash) or sigmoid scores
// (Nano and MiniCPM). Mixture coefficients always use the original scores.
fn sigmoid_route(
    logits: &[f32],
    bias: &[f32],
    logit_bias: bool,
    count: usize,
    scale: f32,
) -> Result<Vec<(usize, f32)>> {
    if count == 0 || count > logits.len() || logits.len() != bias.len() {
        return Err("bad expert route dimensions".into());
    }
    let mut candidates = Vec::with_capacity(logits.len());
    for (i, (&x, &b)) in logits.iter().zip(bias).enumerate() {
        if !x.is_finite() {
            return Err("nonfinite expert router output".into());
        }
        let score = crate::activation::sigmoid(x);
        let key = if logit_bias { x } else { score } + b;
        candidates.push((i, key, score));
    }
    candidates.select_nth_unstable_by(count - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let top = &mut candidates[..count];
    top.sort_unstable_by_key(|e| e.0);
    let sum = top.iter().map(|e| e.2).sum::<f32>();
    if sum <= 0. {
        return Err("empty expert weights".into());
    }
    Ok(top.iter().map(|&(i, _, s)| (i, s / sum * scale)).collect())
}

enum Specialized<'a> {
    Inkling(inkling::Model<'a>),
    Gemma(Box<gemma4::Model<'a>>),
    Gated(gated::Model<'a>),
    Qwen35(qwen35::Model<'a>),
    Mistral(nemochonk::Model<'a>),
}

// GGUF uses input-major dimensions. Validate each projection against its
// intended layer role before borrowing any of its bytes for inference.
struct BlockWeights<'w, 'a> {
    w: &'w Weights<'a>,
    prefix: String,
}
impl<'w, 'a> BlockWeights<'w, 'a> {
    fn get(&self, name: &str, dims: &[usize]) -> Result<Tensor<'a>> {
        let key = format!("{}{name}", self.prefix);
        let t = self
            .w
            .tensor(&key)
            .map_err(|_| format!("missing tensor {key}"))?;
        if t.dims() != dims {
            return Err(format!(
                "invalid shape of {key}, expected {dims:?}, found {:?}",
                t.dims()
            )
            .into());
        }
        Ok(t)
    }
    fn vector(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0.; n];
        self.get(name, &[n])?.row(0, &mut v)?;
        if v.iter().any(|x| !x.is_finite()) {
            return Err(format!("invalid vector {name}").into());
        }
        Ok(v)
    }
    fn matrix(&self, name: &str, cols: usize, rows: usize) -> Result<Matrix<'a>> {
        let t = self.get(name, &[cols, rows])?;
        Ok(Matrix {
            prefix: Some(External::Gguf(t)),
            device: t.device(),
            compact: None,
            data: t.bank().data,
            cols,
        })
    }
    fn convolution(&self, channels: usize) -> Result<[Vec<f32>; 4]> {
        let mut conv = std::array::from_fn(|_| vec![0.; channels]);
        let t = self.get("ssm_conv1d.weight", &[4, channels])?;
        for j in 0..channels {
            let mut row = [0.; 4];
            t.row(j, &mut row)?;
            for (tap, v) in conv.iter_mut().zip(row) {
                tap[j] = v;
            }
        }
        Ok(conv)
    }
}

pub struct Decoder<'a> {
    pub cfg: Config,
    pub packed: bool,
    pub(crate) embedding: Matrix<'a>,
    pub(crate) head: Matrix<'a>,
    pub(crate) norm: Vec<f32>,
    pub(crate) layers: Vec<Layer<'a>>,
    pub(crate) stages: Vec<Stage<'a>>,
    inv_freq: Vec<f32>,
    talon: Option<Box<talon::Profile>>,
    specialized: Option<Specialized<'a>>,
    head_scales: std::cell::OnceCell<Vec<f32>>,
}

fn norm_weights(source: &Source<'_>, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = match source {
        Source::Safe(t, _, _) | Source::Talon(t) => t,
        Source::Strata(s, _) => return s.norm(name, n),
        Source::Gguf(weights) => {
            let t = crate::gguf::tensor(weights, name, &[n])?;
            let mut values = vec![0.; n];
            t.row(0, &mut values)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("nonfinite norm {name}").into());
            }
            return Ok(values);
        }
    };
    let v = t.get(name).ok_or_else(|| format!("missing {name}"))?;
    if v.dtype() != Dtype::BF16 || v.shape() != [n] {
        return Err(format!("unsupported norm {name}").into());
    }
    let values: Vec<_> = v.data().chunks_exact(2).map(|b| bf16(b[0], b[1])).collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err(format!("nonfinite norm {name}").into());
    }
    Ok(values)
}

fn rms(x: &mut [f32], weights: &[f32], eps: f32) {
    let scale = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps)
        .sqrt()
        .recip();
    for (v, weight) in x.iter_mut().zip(weights) {
        *v = (*v * scale) * weight;
    }
}

fn rotate(x: &mut [f32], dim: usize, phases: &[(f32, f32)]) {
    for head in x.chunks_exact_mut(dim) {
        let (a, b) = head.split_at_mut(dim / 2);
        for ((lo, hi), &(s, c)) in a.iter_mut().zip(b).zip(phases) {
            (*lo, *hi) = (*lo * c - *hi * s, *hi * c + *lo * s);
        }
    }
}

fn attention(q: &[f32], cache: &LayerState, cfg: &Config, len: usize) -> Vec<f32> {
    let d = cfg.dim();
    attend(
        q,
        cache,
        d,
        cfg.kv_width(),
        0..len,
        (d as f32).sqrt().recip(),
    )
}

fn attend(
    q: &[f32],
    cache: &LayerState,
    d: usize,
    stride: usize,
    positions: std::ops::Range<usize>,
    scale: f32,
) -> Vec<f32> {
    attend_at(q, cache, d, stride, stride, positions, scale)
}

// Sparse MQA stores an index key beside each ordinary key. A selected
// position still refers to the original value row in the same cache.
fn attend_at(
    q: &[f32],
    cache: &LayerState,
    d: usize,
    stride: usize,
    key_stride: usize,
    positions: impl ExactSizeIterator<Item = usize> + Clone,
    scale: f32,
) -> Vec<f32> {
    let group = q.len() / stride;
    let mut out = vec![0.0; q.len()];
    let mut scores = vec![0.0; positions.len()];
    for (h, (query, dst)) in q.chunks_exact(d).zip(out.chunks_exact_mut(d)).enumerate() {
        let base = (h / group) * d;
        for (pos, score) in positions.clone().zip(&mut scores) {
            *score = query
                .iter()
                .enumerate()
                .map(|(j, a)| a * cache.keys.at(pos, key_stride, base + j))
                .sum::<f32>()
                * scale;
        }
        let high = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in &mut scores {
            *s = (*s - high).exp();
        }
        let denom: f32 = scores.iter().sum();
        for (pos, s) in positions.clone().zip(&scores) {
            let prob = *s / denom;
            for (j, acc) in dst.iter_mut().enumerate() {
                *acc += prob * cache.values.at(pos, stride, base + j);
            }
        }
    }
    out
}

impl<'a> Decoder<'a> {
    pub fn load(config: &[u8], tensors: Source<'a>) -> Result<Self> {
        let cfg: Config = serde_json::from_slice(config)?;
        let packed = matches!(tensors, Source::Safe(_, true, _));
        if (packed && cfg.model_type != "qwen3")
            || cfg.rope_theta <= 0.
            || cfg.rms_norm_eps <= 0.
            || cfg.num_hidden_layers > 1024
            || cfg.hidden_size > 1 << 20
            || cfg.intermediate_size > 1 << 20
            || cfg.vocab_size > 1 << 24
        {
            return Err("unsupported decoder bounds".into());
        }
        if !matches!(cfg.model_type.as_str(), "llama" | "qwen3") && !cfg.offload_only()
            || cfg.hidden_act
                != if cfg.model_type == "inkling2_loop" {
                    "situ"
                } else if cfg.model_type == "gemma4" {
                    "gelu_pytorch_tanh"
                } else if cfg.model_type == "nemochonk" {
                    "relu2"
                } else {
                    "silu"
                }
            || cfg.attention_bias
            || cfg.rope_interleaved
            || cfg.rope_scaling.is_some()
            || cfg.use_sliding_window
            || cfg.num_attention_heads == 0
            || cfg.num_key_value_heads == 0
            || cfg.num_hidden_layers == 0
            || cfg.vocab_size == 0
            || cfg.hidden_size == 0
            || cfg.intermediate_size == 0
            || cfg.max_position_embeddings == 0
            || !cfg
                .num_attention_heads
                .is_multiple_of(cfg.num_key_value_heads)
            || cfg.dim() == 0
            || !cfg.dim().is_multiple_of(2)
        {
            return Err("unsupported decoder geometry or configuration".into());
        }
        let talon = match &tensors {
            Source::Talon(t) => Some(Box::new(talon::Profile::load(&cfg, t)?)),
            _ => None,
        };
        let n = cfg.hidden_size;
        let f = cfg.intermediate_size;
        let d = cfg.dim();
        let nq = cfg
            .num_attention_heads
            .checked_mul(d)
            .ok_or("query width overflow")?;
        let nk = cfg
            .num_key_value_heads
            .checked_mul(d)
            .ok_or("KV width overflow")?;
        let embedding = Matrix::new(&tensors, "model.embed_tokens.weight", cfg.vocab_size, n)?;
        let head_name = if cfg.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let head = Matrix::new(&tensors, head_name, cfg.vocab_size, n)?;
        let norm = norm_weights(&tensors, "model.norm.weight", n)?;
        let specialized = if cfg.offload_only() {
            let Source::Gguf(w) = &tensors else {
                return Err("expected GGUF text tensors".into());
            };
            Some(match cfg.model_type.as_str() {
                "nemochonk" => Specialized::Mistral(nemochonk::Model::load(&cfg, w)?),
                "inkling2_loop" => Specialized::Inkling(inkling::Model::load(&cfg, w)?),
                "gemma4" => Specialized::Gemma(Box::new(gemma4::Model::load(&cfg, w)?)),
                "minicpm5_moe" | "muse-glimmer" => Specialized::Gated(gated::Model::load(&cfg, w)?),
                _ => Specialized::Qwen35(qwen35::Model::load(&cfg, w)?),
            })
        } else {
            None
        };
        let mut layers = Vec::new();
        let depth = if specialized.is_some() {
            0
        } else {
            cfg.num_hidden_layers
        };
        for i in 0..depth {
            let key = |name: &str| format!("model.layers.{i}.{name}.weight");
            let matrix = |name: &str, r, c| Matrix::new(&tensors, &key(name), r, c);
            let weight = |name: &str, size| norm_weights(&tensors, &key(name), size);
            let qwen_norm = |name: &str| {
                (cfg.model_type == "qwen3")
                    .then(|| weight(name, d))
                    .transpose()
            };
            let mut mix = Vec::new();
            if let Source::Safe(t, true, _) = &tensors
                && let Some(v) = t.get(&format!("model.layers.{i}.mlp.mix"))
            {
                if v.dtype() != Dtype::F16 || !(v.shape() == [f, 2] || v.shape() == [f, 4]) {
                    return Err("invalid pair geometry".into());
                }
                for row in v.data().chunks_exact(v.shape()[1] * 2) {
                    let at = |i: usize| f16::from_le_bytes([row[2 * i], row[2 * i + 1]]).to_f32();
                    let m = if row.len() == 4 {
                        [at(0), 0., 0., at(1)]
                    } else {
                        [at(0), at(1), at(2), at(3)]
                    };
                    if m.iter().any(|v| !v.is_finite()) {
                        return Err("nonfinite correction".into());
                    }
                    mix.push(m);
                }
            }
            layers.push(Layer {
                mix,
                norm: weight("input_layernorm", n)?,
                post: weight("post_attention_layernorm", n)?,
                q: matrix("self_attn.q_proj", nq, n)?,
                k: matrix("self_attn.k_proj", nk, n)?,
                v: matrix("self_attn.v_proj", nk, n)?,
                o: matrix("self_attn.o_proj", n, nq)?,
                q_norm: qwen_norm("self_attn.q_norm")?,
                k_norm: qwen_norm("self_attn.k_norm")?,
                gate: matrix("mlp.gate_proj", f, n)?,
                up: matrix("mlp.up_proj", f, n)?,
                down: matrix("mlp.down_proj", n, f)?,
            });
        }
        let head_scales = std::cell::OnceCell::new();
        if let Source::Safe(t, true, _) = &tensors {
            if let Some(v) = t.get("lm_head.max_scales") {
                if v.dtype() != Dtype::F32 || v.shape() != [n / 32] {
                    return Err("invalid head scale metadata".into());
                }
                let maxima = v
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect::<Vec<_>>();
                if maxima.iter().any(|v| !v.is_finite() || *v < 0.) {
                    return Err("invalid head scale bound".into());
                }
                head_scales.set(maxima).unwrap();
            }
            let count = usize::from(head_scales.get().is_some()) + layers.len() * 18 + 3
                - usize::from(cfg.tie_word_embeddings)
                + layers.iter().filter(|l| !l.mix.is_empty()).count();
            if t.len() != count {
                return Err("unexpected compact tensor set".into());
            }
        }
        let inv_freq = (0..d / 2)
            .map(|j| 1.0 / cfg.rope_theta.powf((2 * j) as f32 / d as f32))
            .collect();
        Ok(Self {
            cfg,
            packed,
            embedding,
            head,
            norm,
            layers,
            inv_freq,
            talon,
            specialized,
            head_scales,
            stages: Vec::new(),
        })
    }

    // A reference pass revisits every dense matrix on every token. Cycling
    // the entire model through an undersized LRU would upload every weight
    // again. Keep a fixed subset on CUDA and run the rest on the host.
    pub(crate) fn offload(
        &mut self,
        gpu: &'a Device,
        pool: &crate::engine::LoadPool<'_>,
    ) -> Result<(usize, usize)> {
        let mut remaining = pool
            .available_cuda(gpu)?
            .saturating_sub(self.reference_workspace().1)
            .min(gpu.hybrid_limits().1);
        let budget = remaining;
        let mut host = 0;
        let mut place = |m: &mut Matrix<'a>| {
            let bytes = m.data.len();
            let cuda_kind =
                !matches!(m.prefix, Some(External::Gguf(_))) || m.gguf_projection().is_some();
            if cuda_kind && bytes <= remaining && m.cols.is_multiple_of(32) && bytes >= 65536 {
                remaining -= bytes;
            } else {
                host += bytes;
                m.device = None;
                if let Some(External::Gguf(t)) = m.prefix {
                    m.prefix = Some(External::Gguf(t.on_host()));
                }
            }
        };
        place(&mut self.head);
        match &mut self.specialized {
            Some(Specialized::Qwen35(model)) => model.place(&mut place),
            Some(Specialized::Mistral(model)) => model.place(&mut place),
            Some(Specialized::Inkling(model)) => model.place(&mut place),
            Some(Specialized::Gemma(model)) => model.place(&mut place),
            Some(Specialized::Gated(model)) => model.place(&mut place),
            None => {}
        }
        for layer in &mut self.layers {
            for m in [
                &mut layer.q,
                &mut layer.k,
                &mut layer.v,
                &mut layer.o,
                &mut layer.gate,
                &mut layer.up,
                &mut layer.down,
            ] {
                place(m);
            }
        }
        if budget == remaining {
            return Err("no CUDA room for model projections after the desktop reserve".into());
        }
        if matches!(self.cfg.model_type.as_str(), "nemochonk" | "minicpm5_moe") {
            // Expert banks are read-only, demand-mapped slices. Budget the
            // active panel and scratch, never the complete bank at once.
            host += 512 << 20;
        } else if self.cfg.model_type == "inkling2_loop" {
            host += 1024 << 20;
        }
        Ok((budget - remaining, host))
    }

    pub(crate) fn reference_workspace(&self) -> (usize, usize) {
        let vocab = self.cfg.vocab_size;
        (
            (64 << 20) + 64 * vocab,
            (32 << 20) + 8 * crate::device::dense::PAGE * vocab,
        )
    }

    pub(crate) fn start_strata(&self, pool: &crate::engine::LoadPool<'_>) -> Result<()> {
        let Some(External::Strata(store, _, device)) = self.head.prefix else {
            return Err("missing Strata output head".into());
        };
        // The embedding uses individual rows. Only a matrix actually used as
        // the output head needs a full allocation when both names are present.
        let order = self
            .layers
            .iter()
            .flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down])
            .chain([&self.head])
            .filter_map(|matrix| match matrix.prefix {
                Some(External::Strata(_, id, _)) => Some(id),
                _ => None,
            })
            .collect();
        store.start(device, order, self.reference_workspace(), pool)
    }

    fn is_gguf(&self) -> bool {
        matches!(self.head.prefix, Some(External::Gguf(_)))
    }

    pub(crate) fn adapter_bytes(&self) -> usize {
        self.talon.as_deref().map_or(0, talon::Profile::bytes)
    }

    pub(crate) fn uses_bf16_kv(&self) -> bool {
        self.packed || !self.stages.is_empty()
    }

    pub(crate) fn supports_resident_gguf(&self) -> bool {
        self.specialized.is_none() && Stage::supports(&self.cfg)
            // Keep the output head eligible for the existing CUDA score path.
            && self.head.gguf_projection().is_some_and(|h| h.rows * h.width >= 32 * 1024)
            && self.layers.iter().all(|l| {
                [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]
                    .iter()
                    .all(|m| m.gguf_projection().is_some())
            })
    }

    // The host owns each handoff between complete stages.
    pub fn split(&mut self, at: usize, second: &'a Device) -> Result<()> {
        if (!self.packed && !self.is_gguf()) || at == 0 || at >= self.layers.len() {
            return Err("split requires a compact or GGUF model and two nonempty stages".into());
        }
        let bind = |matrix: &mut Matrix<'a>| {
            matrix.device = Some(second);
            if let Some(External::Gguf(t)) = matrix.prefix {
                matrix.prefix = Some(External::Gguf(t.on_device(second)));
            }
        };
        for l in &mut self.layers[at..] {
            for m in [
                &mut l.q,
                &mut l.k,
                &mut l.v,
                &mut l.o,
                &mut l.gate,
                &mut l.up,
                &mut l.down,
            ] {
                bind(m);
            }
        }
        bind(&mut self.head);
        Ok(())
    }
    // Reference launches use one matrix at a time. Treat the configured
    // cache as elastic while preserving every previously eligible projection.
    pub(crate) fn cache_floor(&self, device: &Device, configured: usize) -> usize {
        if let Some(External::Strata(store, _, gpu)) = self.head.prefix {
            debug_assert!(std::ptr::eq(gpu, device));
            return store.device_reservation(configured);
        }
        let matrices = self
            .layers
            .iter()
            .flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]);
        matrices
            .chain([&self.head])
            .filter_map(|m| {
                if !std::ptr::eq(m.device?, device) {
                    return None;
                }
                let bytes = m.data.len();
                (bytes <= configured).then_some(bytes)
            })
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn prepare_cuda(
        &mut self,
        required: bool,
        pool: &crate::engine::LoadPool<'_>,
        tokenizer_bytes: usize,
    ) -> Result<()> {
        // GGUF's auto/reference program keeps its FP32 host state. Native
        // opts into BF16 activation edges and KV with FP32 residuals, while
        // retaining the file's projection blocks and GGUF reduction order.
        let gguf = required && self.is_gguf();
        if (!self.packed && !gguf) || self.layers.first().is_none_or(|l| l.q.device.is_none()) {
            if required {
                return Err("resident CUDA requires a compact or GGUF Qwen3 model on CUDA".into());
            }
            return Ok(());
        }
        if gguf && !self.supports_resident_gguf() {
            return Err("unsupported resident GGUF projection format or geometry".into());
        }
        let ranges = self
            .layers
            .chunk_by(|a, b| std::ptr::eq(a.q.device.unwrap(), b.q.device.unwrap()));
        let specs = ranges
            .map(|part| {
                let last = std::ptr::eq(part.last().unwrap(), self.layers.last().unwrap());
                (
                    part[0].q.device.unwrap(),
                    part,
                    last.then_some(self.norm.as_slice()),
                    if last { self.head.data.len() } else { 0 },
                )
            })
            .collect::<Vec<_>>();
        if specs
            .iter()
            .any(|&(d, l, n, h)| !Stage::fits(d, &self.cfg, l, n, h))
        {
            if required {
                return Err("resident CUDA geometry or weight budget is insufficient".into());
            }
            return Ok(());
        }
        let relay = if specs.len() > 1 {
            2 * crate::device::dense::PANEL * self.cfg.hidden_size * 4
        } else {
            0
        };
        // Use the same pageable working set that the live handle will charge.
        // A refusal here must precede both peer evictions and body uploads.
        let host = crate::placement::dense_working_set(self, tokenizer_bytes, true);
        pool.check_host(host + relay, relay)?;
        // The score head and graph are lazy. Include their full promise
        // before reclaiming a single warm allocation from either stage.
        let reserve = if gguf {
            Stage::reserve_gguf
        } else {
            Stage::reserve
        };
        pool.make_room(specs.iter().map(|&(gpu, layers, norm, head)| {
            let body = Stage::body_bytes(layers, norm);
            (
                gpu,
                body + head + reserve(&self.cfg, head),
                body + Stage::workspace(&self.cfg, gguf),
            )
        }))?;
        self.stages = specs
            .into_iter()
            .map(|(d, l, n, h)| Stage::new(d, &self.cfg, l, n, h))
            .collect::<std::io::Result<_>>()?;
        Ok(())
    }

    pub fn empty(&self) -> State {
        let past = if self.stages.is_empty() {
            History::Host(
                (0..self.cfg.num_hidden_layers)
                    .map(|_| LayerState {
                        keys: Rows::new(self.packed),
                        values: Rows::new(self.packed),
                    })
                    .collect(),
            )
        } else {
            History::Cuda(self.stages.iter().map(Stage::empty).collect())
        };
        State {
            past,
            len: 0,
            hidden: Vec::new(),
        }
    }

    // A compact panel shares decoded weights. Append each row only when its
    // causal attention can see it. Return the requested final hidden rows.
    fn panel(&self, s: &mut State, ids: &[u32], all: bool) -> Result<Vec<f32>> {
        let w = self.cfg.hidden_size;
        if let Some(model) = &self.specialized {
            let History::Host(history) = &mut s.past else {
                return Err("expected FP32 host history".into());
            };
            if history.len() != self.cfg.num_hidden_layers {
                return Err("wrong host state depth".into());
            }
            let mut x = self.embedding.embeddings(ids)?;
            match model {
                Specialized::Qwen35(m) => m.run(&self.cfg, s.len, &mut x, history)?,
                Specialized::Mistral(m) => m.run(&self.cfg, s.len, &mut x, history)?,
                Specialized::Inkling(m) => m.run(s.len, &mut x, history)?,
                Specialized::Gemma(m) => m.run(&self.cfg, s.len, ids, &mut x, history)?,
                Specialized::Gated(m) => m.run(&self.cfg, s.len, &mut x, history)?,
            }
            if !all {
                x.drain(..x.len() - w);
            }
            for row in x.chunks_exact_mut(w) {
                rms(row, &self.norm, self.cfg.rms_norm_eps);
            }
            s.hidden.clear();
            s.hidden.extend_from_slice(&x[x.len() - w..]);
            s.len += ids.len();
            return Ok(x);
        }
        let d = self.cfg.dim();
        let kv = self.cfg.kv_width();
        let nq = self.cfg.num_attention_heads * d;
        let eps = self.cfg.rms_norm_eps;
        let normalize = if self.talon.is_some() {
            talon::rms
        } else {
            rms
        };
        let phases: Vec<Vec<_>> = (s.len..s.len + ids.len())
            .map(|pos| {
                if let Some(profile) = &self.talon {
                    return profile.phases(pos);
                }
                self.inv_freq
                    .iter()
                    .map(|v| (pos as f32 * v).sin_cos())
                    .collect()
            })
            .collect();
        let cast = |xs: &mut [f32]| {
            if self.uses_bf16_kv() {
                for x in xs {
                    *x = Bf16::from_f32(*x).to_f32();
                }
            }
        };
        let mut x = self.embedding.embeddings(ids)?;
        cast(&mut x);
        let past = match &mut s.past {
            History::Cuda(pages) => {
                if pages.len() != self.stages.len() {
                    return Err("wrong CUDA state partition".into());
                }
                let phase: Vec<f32> = phases
                    .iter()
                    .flatten()
                    .flat_map(|&(sin, cos)| [sin, cos])
                    .collect();
                if let ([first, last], [src, dst]) = (self.stages.as_slice(), pages.as_mut_slice())
                {
                    x = first.handoff(&self.cfg, src, s.len, &x, &phase, |slot| {
                        last.run(&self.cfg, dst, s.len, slot, &phase, all)
                    })?;
                } else {
                    for (stage, cache) in self.stages.iter().zip(pages) {
                        x = stage.run(&self.cfg, cache, s.len, &x, &phase, all)?;
                    }
                }
                s.hidden.clear();
                s.hidden.extend_from_slice(&x[x.len() - w..]);
                s.len += ids.len();
                return Ok(x);
            }
            History::Host(past) => past,
        };
        for (index, (layer, cache)) in self.layers.iter().zip(past).enumerate() {
            let mut y = x.clone();
            for row in y.chunks_exact_mut(w) {
                normalize(row, &layer.norm, eps)
            }
            cast(&mut y);
            // Last-layer prompt rows still owe K and V writes. Only the last
            // row needs a query and MLP when nobody requests intermediate scores.
            let skip = if !all && index + 1 == self.layers.len() {
                ids.len() - 1
            } else {
                0
            };
            let mut q = layer.q.matvec(&y[skip * w..])?;
            let mut k = layer.k.matvec(&y)?;
            let mut v = layer.v.matvec(&y)?;
            if index + 1 == self.layers.len()
                && let Some(profile) = &self.talon
            {
                profile.adapt(&y, &mut v)?;
            }
            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                for head in q.chunks_exact_mut(d) {
                    rms(head, qn, eps);
                }
                for head in k.chunks_exact_mut(d) {
                    rms(head, kn, eps);
                }
            }
            let mut attended = Vec::with_capacity(q.len());
            for (i, phase) in phases.iter().enumerate() {
                let key = &mut k[i * kv..(i + 1) * kv];
                rotate(key, d, phase);
                cache.keys.append(key);
                cache.values.append(&v[i * kv..(i + 1) * kv]);
                if i < skip {
                    continue;
                }
                let offset = (i - skip) * nq;
                let query = &mut q[offset..offset + nq];
                rotate(query, d, phase);
                cast(query);
                let len = s.len + i + 1;
                attended.extend(if self.talon.is_some() {
                    talon::attention(query, cache, len)?
                } else {
                    attention(query, cache, &self.cfg, len)
                });
            }
            if skip > 0 {
                x.drain(..skip * w);
            }
            cast(&mut attended);
            for (a, b) in x.iter_mut().zip(layer.o.matvec(&attended)?) {
                *a += b;
            }
            y.clone_from(&x);
            for row in y.chunks_exact_mut(w) {
                normalize(row, &layer.post, eps);
            }
            cast(&mut y);
            let mut gated = layer.gate.matvec(&y)?;
            for (i, (g, up)) in gated.iter_mut().zip(layer.up.matvec(&y)?).enumerate() {
                let (gate, up) =
                    if let Some(&[a, b, c, d]) = layer.mix.get(i % self.cfg.intermediate_size) {
                        (a * *g + b * up, c * *g + d * up)
                    } else {
                        (*g, up)
                    };
                *g = if self.talon.is_some() {
                    (gate * (1. / (1. + libm::exp(-(gate as f64)))) as f32) * up
                } else {
                    (gate / (1. + (-gate).exp())) * up
                };
            }
            cast(&mut gated);
            for (a, b) in x.iter_mut().zip(layer.down.matvec(&gated)?) {
                *a += b;
            }
        }
        for row in x.chunks_exact_mut(w) {
            normalize(row, &self.norm, eps);
        }
        cast(&mut x);
        s.hidden.clear();
        s.hidden.extend_from_slice(&x[x.len() - w..]);
        s.len += ids.len();
        Ok(x)
    }

    pub fn push(&self, s: &mut State, ids: &[u32], mut scores: Option<&mut [f32]>) -> Result<()> {
        if s.len
            .checked_add(ids.len())
            .is_none_or(|n| n > self.cfg.max_position_embeddings)
            || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size)
            || scores
                .as_ref()
                .is_some_and(|dest| ids.len().checked_mul(self.cfg.vocab_size) != Some(dest.len()))
        {
            return Err("invalid decoder token, context or score extent".into());
        }
        let size = if self.packed || self.is_gguf() { 16 } else { 1 };
        for (i, part) in ids.chunks(size).enumerate() {
            let rows = self.panel(s, part, scores.is_some())?;
            if let Some(out) = scores.as_deref_mut() {
                let at = i * size * self.cfg.vocab_size;
                let mut logits = self.head.matvec(&rows)?;
                self.scale_logits(&mut logits);
                out[at..at + logits.len()].copy_from_slice(&logits);
            }
        }
        Ok(())
    }

    // Verify on a private branch. On rejection retain exactly the consumed
    // inputs and the terminal hidden row that selected the new pending token.
    #[cfg(test)]
    pub fn verify(
        &self,
        s: &mut State,
        window: &[u32],
        policy: crate::sampling::TopKPolicy,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<u32>> {
        self.verify_panel(s, window, policy, None, stop)
    }

    pub fn verify_panel(
        &self,
        s: &mut State,
        window: &[u32],
        policy: crate::sampling::TopKPolicy,
        mut processed: Option<&mut crate::sampling::processed::Panel<'_>>,
        stop: impl Fn(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let mut branch = s.clone();
        let hidden = self.panel(&mut branch, window, true)?;
        // Share one head traversal even if the first proposal is rejected.
        // Only a reached row may report an invalid score or update state.
        let winners = if processed.is_none() && policy.count(self.cfg.vocab_size)? == 1 {
            self.greedy(&hidden)?
        } else {
            None
        };
        let mut result = Vec::new();
        for (i, row) in hidden.chunks_exact(self.cfg.hidden_size).enumerate() {
            branch.hidden.copy_from_slice(row);
            branch.len = s.len + i + 1;
            let next = if let Some(panel) = processed.as_mut() {
                panel.select(policy, window[i], &self.logits(&branch)?)?
            } else if let Some(keys) = &winners {
                keys.id(i, self.cfg.vocab_size)?
            } else {
                self.select(&branch, policy)?
            };
            result.push(next);
            if stop(next) || window.get(i + 1) != Some(&next) {
                break;
            }
        }
        if result.len() < window.len() {
            if self.specialized.is_some() {
                // A recurrent state cannot be truncated like an attention cache.
                self.push(s, &window[..result.len()], None)?;
                return Ok(result);
            }
            match &mut branch.past {
                History::Host(past) => {
                    for layer in past {
                        layer.keys.truncate(branch.len, self.cfg.kv_width());
                        layer.values.truncate(branch.len, self.cfg.kv_width());
                    }
                }
                History::Cuda(pages) => {
                    for stage in pages {
                        stage.truncate(branch.len);
                    }
                }
            }
        }
        *s = branch;
        Ok(result)
    }

    // A private proposer can borrow a few mapped output rows. Keep the
    // temporary bounded and never pass the reduced index to the target.
    pub(crate) fn draft_select(
        &self,
        s: &State,
        policy: crate::sampling::TopKPolicy,
        ids: &[u32],
    ) -> Result<u32> {
        if s.len == 0 || ids.is_empty() || ids.iter().any(|&id| id as usize >= self.cfg.vocab_size)
        {
            return Err("invalid draft head or empty context".into());
        }
        let mut scores = Vec::with_capacity(ids.len());
        for part in ids.chunks(64) {
            let rows = self.head.embeddings(part)?;
            scores.extend(rows.chunks_exact(self.head.cols).map(|row| {
                row.iter()
                    .zip(&s.hidden)
                    .fold(0f32, |sum, (&w, &x)| w.mul_add(x, sum))
            }));
        }
        self.scale_logits(&mut scores);
        let policy = crate::sampling::TopKPolicy::new(
            policy.k().min(ids.len()),
            policy.temperature(),
            policy.seed(),
        )?;
        Ok(ids[policy.select_logits(&scores, s.len as u64)? as usize])
    }

    fn greedy(&self, hidden: &[f32]) -> Result<Option<crate::device::Winners>> {
        let Some(gpu) = self.head.device else {
            return Ok(None);
        };
        let (kind, stride, scale) = if let Some((Q8, stride, scale)) = self.head.compact {
            (Q8, stride, Some(scale))
        } else if !self.stages.is_empty() {
            let Some(bank) = self.head.gguf_projection() else {
                return Ok(None);
            };
            (bank.kind, bank.stride, None)
        } else {
            return Ok(None);
        };
        Ok(gpu.greedy(kind, self.head.data, self.head.cols, stride, hidden, scale)?)
    }

    pub fn select(&self, s: &State, policy: crate::sampling::TopKPolicy) -> Result<u32> {
        let k = policy.count(self.cfg.vocab_size)?;
        let pos = s.len as u64;
        if k == 1
            && let Some(keys) = self.greedy(&s.hidden)?
        {
            return Ok(keys.id(0, self.cfg.vocab_size)?);
        }
        if let Some((Q8, stride, _)) = self.head.compact {
            if k == self.cfg.vocab_size && policy.temperature() > 0. {
                let draw =
                    crate::greedy::GumbelDraw::new(policy.seed(), pos, policy.temperature())?;
                if let Some(gpu) = self.head.device
                    && let Some(winner) =
                        gpu.progressive_q8(self.head.data, &s.hidden, &self.head_scales, draw)?
                {
                    return Ok(winner.row as u32);
                }
                if self.head.device.is_none()
                    && quant::worth_screening(
                        self.head_scales
                            .get_or_init(|| quant::max_scales(self.head.data, stride)),
                        &s.hidden,
                        policy.temperature(),
                        self.cfg.vocab_size,
                    )
                    && let Some((id, _)) = quant::progressive(self.head.data, &s.hidden, draw)
                {
                    return Ok(id);
                }
                return Ok(draw.from_scores(&self.logits(s)?)?.row as u32);
            }
            if k != 1
                && let Some(gpu) = self.head.device
                && let Some(rows) =
                    gpu.rank(Q8, self.head.data, self.head.cols, stride, &s.hidden, k)?
            {
                return Ok(policy.select_ordered(self.cfg.vocab_size, &rows, pos)?);
            }
        }
        Ok(policy.select_logits(&self.logits(s)?, pos)?)
    }

    fn scale_logits(&self, scores: &mut [f32]) {
        let (scale, cap) = match self.cfg.model_type.as_str() {
            "gemma4" | "inkling2_loop" => (1., 30.),
            "muse-glimmer" => (0.19611613, 20.),
            _ => return,
        };
        for s in scores {
            *s = cap * (*s * scale / cap).tanh();
        }
    }

    pub fn logits(&self, s: &State) -> Result<Vec<f32>> {
        let mut logits = self.head.matvec(&s.hidden)?;
        self.scale_logits(&mut logits);
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::TopKPolicy;

    mod resident;

    #[test]
    fn cloned_and_restored_tails_fit_one_sealed_page() {
        let mut parent = Rows::new(true);
        for _ in 0..15 {
            parent.append(&[1.; 32]);
        }
        let restored = Rows::Packed(vec![Arc::new(vec![Bf16::ONE; 15 * 32])]);
        for mut child in [parent.clone(), restored] {
            child.append(&[2.; 32]);
            let Rows::Packed(pages) = child else {
                unreachable!()
            };
            assert_eq!(pages[0].len(), 16 * 32);
            assert_eq!(pages[0].capacity(), 16 * 32);
        }
        let Rows::Packed(pages) = parent else {
            unreachable!()
        };
        assert_eq!(pages[0].len(), 15 * 32);
    }

    #[test]
    fn compact_embedding_gather_preserves_low_bits_and_duplicate_positions() {
        let mut data = [0u8; 34 * 5];
        for (id, row) in data.chunks_exact_mut(34).enumerate() {
            row[..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
            row[2..].fill((241 + id) as u8);
        }
        let matrix = Matrix {
            prefix: None,
            device: None,
            cols: 32,
            compact: Some((Q8, 34, 1.)),
            data: &data,
        };
        let ids = [4, 2, 0, 2, 3, 4];
        let got = matrix.embeddings(&ids).unwrap();
        for (row, &id) in got.chunks_exact(32).zip(&ids) {
            let mut oracle = [0.; 32];
            let at = id as usize * 34;
            quant::decode(&data[at..at + 34], Q8, 1., &mut oracle);
            assert_eq!(row, oracle);
        }
        assert!(matrix.embeddings(&[0, 5]).is_err());
    }

    // All-zero logits force ID 0, allowing the precise rejection point to
    // be varied independently of the actual window and page boundaries.
    #[test]
    fn verify_accept_reject_and_stop_across_page() {
        let fp4 = vec![0; 32 * 18];
        let q8 = vec![0; 32 * 34];
        let matrix = |head: bool| Matrix {
            prefix: None,
            device: None,
            cols: 32,
            compact: Some(if head { (Q8, 34, 1.) } else { (FP4, 18, 1.) }),
            data: if head { &q8 } else { &fp4 },
        };
        let cfg: Config = serde_json::from_value(serde_json::json!({
            "model_type":"qwen3","hidden_size":32,"intermediate_size":32,"num_attention_heads":1,
            "num_key_value_heads":1,"num_hidden_layers":1,"vocab_size":32,"head_dim":32,
            "rms_norm_eps":1e-6,"rope_theta":10000.,"max_position_embeddings":64,
            "hidden_act":"silu","attention_bias":false,"tie_word_embeddings":true
        }))
        .unwrap();
        let d = Decoder {
            cfg,
            packed: true,
            embedding: matrix(true),
            head: matrix(true),
            norm: vec![1.; 32],
            inv_freq: vec![1.; 16],
            talon: None,
            specialized: None,
            head_scales: Default::default(),
            stages: Vec::new(),
            layers: vec![Layer {
                norm: vec![1.; 32],
                post: vec![1.; 32],
                q: matrix(false),
                k: matrix(false),
                v: matrix(false),
                o: matrix(false),
                q_norm: None,
                k_norm: None,
                gate: matrix(false),
                up: matrix(false),
                down: matrix(false),
                mix: vec![],
            }],
        };
        let mut root = d.empty();
        d.push(&mut root, &[3; 15], None).unwrap();
        let policy = TopKPolicy::new(1, 0., 0).unwrap();
        for (win, stop, count) in [
            ([2, 3, 4, 5], false, 1),
            ([2, 0, 4, 0], false, 2),
            ([2, 0, 0, 0], false, 4),
            ([2, 0, 0, 0], true, 1),
        ] {
            let mut branch = root.clone();
            assert_eq!(
                d.verify(&mut branch, &win, policy, |_| stop).unwrap(),
                vec![0; count]
            );
            let mut control = root.clone();
            for id in &win[..count] {
                d.push(&mut control, &[*id], None).unwrap();
            }
            assert_eq!(branch.len, 15 + count);
            assert_eq!(
                crate::checkpoint::dense_bytes(&branch).unwrap(),
                crate::checkpoint::dense_bytes(&control).unwrap()
            );
            assert_eq!(
                crate::checkpoint::dense_bytes(&root).unwrap().len(),
                32 * 4 + 15 * 32 * 4
            );
            d.push(&mut branch, &[0], None).unwrap();
            let mut wire = crate::checkpoint::dense_bytes(&branch).unwrap();
            let restored = crate::checkpoint::dense_state(&d, branch.len, &wire).unwrap();
            assert_eq!(crate::checkpoint::dense_bytes(&restored).unwrap(), wire);
            wire.pop();
            assert!(crate::checkpoint::dense_state(&d, branch.len, &wire).is_err());
        }
    }
}
