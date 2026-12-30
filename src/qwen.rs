//! Qwen4-35B-A3B text execution from immutable GGUF mappings.
mod moe;
mod mtp;
mod routes;
mod sampled;
mod state;
mod text;
mod tokenizer;

use crate::delta::DeltaLayer;
use crate::device::mixer::Region;
use crate::format::invalid;
use crate::ple::{CHANNELS, HistoryLayout, ModelIdentity, QwenPle, STREAMS, WIDTH};
use crate::weights::{Tensor, Weights};
pub use moe::ExpertOrder;
use moe::Moe;
pub use routes::{RouteStats, VerificationRoutes};
pub use sampled::SampledText;
use sha2::Digest;
pub use state::{Checkpoint, PrefixState};
use std::io::Result;
pub(crate) use text::{CONTEXT, DEPTH, admission};
pub use text::{ProgressiveHeadStats, ScoreRows, TextModel, TextRequest};
pub use tokenizer::TextTokenizer;
pub(crate) use tokenizer::{PATTERN as BPE_PATTERN, dense_chat};

const HIDDEN: usize = WIDTH;
const RANK: usize = 256;
pub(crate) const LAYERS: usize = 2;
// This checkpoint uses groups of 2,048 channels and divides by four streams.
const EPS: f32 = 1e-6;
pub(crate) const PANEL: usize = 16;
/// One preceding residual for the oldest retained predictor input.
pub(crate) const MTP_HISTORY_ROWS: usize = mtp::RECENT + 1;

pub type Trace<'a> = dyn FnMut(usize, &str, &[f32]) + 'a;

fn observe(observer: &mut Option<&mut Trace<'_>>, layer: usize, name: &str, data: &[f32]) {
    if let Some(write) = observer {
        write(layer, name, data);
    }
}

use crate::activation::sigmoid;

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn tensor<'a>(weights: &Weights<'a>, name: &str, shape: &[usize]) -> Result<Tensor<'a>> {
    let t = weights.tensor(name)?;
    if t.dims() != shape {
        return Err(std::io::Error::other(format!(
            "unexpected shape for {name}: {:?}",
            t.dims()
        )));
    }
    Ok(t)
}

struct Mixer<'a> {
    gain: Vec<f32>,
    down_inject: Tensor<'a>,
    up: Tensor<'a>,
}

struct Mix {
    input: Vec<f32>,
    inject: Vec<f32>,
}

impl<'a> Mixer<'a> {
    fn open(weights: &Weights<'a>, layer: usize, stem: &str) -> Result<Self> {
        let get = |suffix: &str, shape: &[usize]| {
            tensor(
                weights,
                &format!("blk.{layer}.hc_{stem}_{suffix}.weight"),
                shape,
            )
        };
        let mut gain = vec![0.0; CHANNELS];
        get("norm", &[CHANNELS])?.row(0, &mut gain)?;
        Ok(Self {
            gain,
            down_inject: get("down_inject", &[CHANNELS, RANK + STREAMS])?,
            up: get("up", &[RANK, CHANNELS])?,
        })
    }

    fn head(weights: &Weights<'a>, stem: &str) -> Result<Self> {
        let get = |suffix: &str, dims: &[usize]| {
            tensor(weights, &format!("{stem}_{suffix}.weight"), dims)
        };
        let mut gain = vec![0.0; CHANNELS];
        get("norm", &[CHANNELS])?.row(0, &mut gain)?;
        Ok(Self {
            gain,
            down_inject: get("down", &[CHANNELS, RANK])?,
            up: get("up", &[RANK, CHANNELS])?,
        })
    }

    fn supports_grid(&self, device: &crate::device::Device) -> bool {
        [&self.down_inject, &self.up]
            .iter()
            .all(|t| t.bank().kind == 8 && t.device().is_some_and(|d| std::ptr::eq(d, device)))
    }

    fn panel_mix(
        &self,
        panel: &[f32],
        region: Option<Region<'_>>,
        trace: &mut Option<&mut Trace<'_>>,
        layer: usize,
        name: &str,
    ) -> Result<Mix> {
        let Some(live) = region else {
            return self.mix(panel, trace, layer, name);
        };
        debug_assert!(trace.is_none());
        let device = self
            .down_inject
            .device()
            .ok_or_else(|| invalid("missing resident mixer"))?;
        let (input, inject) = device
            .mixer_grid(
                panel,
                self.down_inject.bank(),
                self.up.bank(),
                Some((live, &self.gain)),
            )?
            .ok_or_else(|| invalid("resident mixer lost its reservation"))?;
        Ok(Mix { input, inject })
    }

    fn mix(
        &self,
        residual: &[f32],
        observer: &mut Option<&mut Trace<'_>>,
        layer: usize,
        norm_stage: &str,
    ) -> Result<Mix> {
        let n = residual.len() / CHANNELS;
        let mut normed = Vec::with_capacity(residual.len());
        for token in residual.chunks_exact(CHANNELS) {
            for (stream, gain) in token
                .chunks_exact(HIDDEN)
                .zip(self.gain.chunks_exact(HIDDEN))
            {
                let mut sums = [0.0_f32; 8];
                for block in stream.chunks_exact(sums.len()) {
                    for (s, v) in sums.iter_mut().zip(block) {
                        *s += v * v;
                    }
                }
                let inv = 1.0 / (sums.iter().sum::<f32>() / HIDDEN as f32 + EPS).sqrt();
                normed.extend(stream.iter().zip(gain).map(|(h, w)| (h * inv) * w));
            }
        }
        observe(observer, layer, norm_stage, &normed);
        if let Some(gpu) = self.down_inject.device()
            && self
                .up
                .device()
                .is_some_and(|other| std::ptr::eq(gpu, other))
            && let Some((input, inject)) =
                gpu.mixer(&normed, self.down_inject.bank(), self.up.bank())?
        {
            return Ok(Mix { input, inject });
        }
        let down_rows = self.down_inject.dims()[1];
        let mut low = vec![0.0; n * down_rows];
        self.down_inject
            .project_many(&normed, 0, down_rows, &mut low)?;
        let mut activated = Vec::with_capacity(n * RANK);
        let mut inject = Vec::with_capacity(n * STREAMS);
        for row in low.chunks_exact(down_rows) {
            activated.extend(row[..RANK].iter().map(|x| silu(x * 0.25)));
            inject.extend(row[RANK..].iter().map(|x| 2.0 * sigmoid(x * 0.25)));
        }
        let mut gates = vec![0.0; n * CHANNELS];
        self.up.project_many(&activated, 0, CHANNELS, &mut gates)?;
        let mut input = vec![0.0; n * HIDDEN];
        crate::activation_rows(&mut input, HIDDEN, |i, y| {
            let xs = &normed[i * CHANNELS..(i + 1) * CHANNELS];
            let gs = &gates[i * CHANNELS..(i + 1) * CHANNELS];
            for (stream, gate) in xs.chunks_exact(HIDDEN).zip(gs.chunks_exact(HIDDEN)) {
                crate::activation::accumulate(y, stream, gate);
            }
            for v in y {
                *v *= 0.25;
            }
        });
        Ok(Mix { input, inject })
    }
}

fn combine(
    residual: &mut [f32],
    branch: &[f32],
    inject: &[f32],
    live: Option<Region<'_>>,
) -> Result<()> {
    if let Some(region) = live {
        return region.add(branch, inject);
    }

    for ((token, y), gates) in residual
        .chunks_exact_mut(CHANNELS)
        .zip(branch.chunks_exact(HIDDEN))
        .zip(inject.chunks_exact(STREAMS))
    {
        for (stream, gate) in token.chunks_exact_mut(HIDDEN).zip(gates) {
            for (h, v) in stream.iter_mut().zip(y) {
                *h += gate * v;
            }
        }
    }
    Ok(())
}

struct Block<'a, A = DeltaLayer<'a>> {
    attn_mix: Mixer<'a>,
    attention: A,
    ffn_mix: Mixer<'a>,
    moe: Moe<'a>,
}

impl<'a, A> Block<'a, A> {
    fn open(weights: &Weights<'a>, layer: usize, attention: A) -> Result<Self> {
        Ok(Self {
            attn_mix: Mixer::open(weights, layer, "attn")?,
            attention,
            ffn_mix: Mixer::open(weights, layer, "ffn")?,
            moe: Moe::open(weights, layer)?,
        })
    }
    fn prepare(
        &self,
        panel: &mut [f32],
        live: Option<Region<'_>>,
        layer: usize,
        trace: &mut Option<&mut Trace<'_>>,
        start: usize,
        apply_panel: impl FnOnce(&[f32], &mut [f32]) -> Result<()>,
    ) -> Result<Mix> {
        let n = panel.len() / CHANNELS;
        let attn = self
            .attn_mix
            .panel_mix(panel, live, trace, layer, "attn_hc_norm")?;
        observe(trace, layer, "attn_in", &attn.input);
        observe(trace, layer, "attn_inject", &attn.inject);
        let mut branch = vec![0.0; (n - start) * HIDDEN];
        apply_panel(&attn.input, &mut branch)?;
        observe(
            trace,
            layer,
            if layer % 4 == 3 {
                "sparse_attn"
            } else {
                "delta"
            },
            &branch,
        );
        let panel = &mut panel[start * CHANNELS..];
        combine(panel, &branch, &attn.inject[start * STREAMS..], live)?;
        observe(trace, layer, "post_attn", panel);
        let ffn = self
            .ffn_mix
            .panel_mix(panel, live, trace, layer, "ffn_hc_norm")?;
        observe(trace, layer, "ffn_in", &ffn.input);
        observe(trace, layer, "ffn_inject", &ffn.inject);
        Ok(ffn)
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        panel: &mut [f32],
        live: Option<Region<'_>>,
        order: ExpertOrder,
        layer: usize,
        trace: &mut Option<&mut Trace<'_>>,
        masks: &mut [routes::Mask],
        router_only: std::ops::Range<usize>,
        mut apply_panel: impl FnMut(&[f32], &mut [f32]) -> Result<()>,
    ) -> Result<usize> {
        let n = panel.len() / CHANNELS;
        let start = router_only.start;
        let first_output = router_only.len();
        debug_assert!(live.is_none() || (trace.is_none() && router_only == (0..0)));
        debug_assert!(start <= router_only.end && router_only.end <= n);
        // Only a regular native prompt reaches a full grid. The second
        // attention half depends on the first half's history, never its
        // expert output. Prepare it before waiting on the Vulkan fence.
        if (n == crate::delta::native::GRID || n == 2 * crate::delta::native::GRID)
            && self.moe.has_portable()
            && trace.is_none()
            && router_only == (0..0)
        {
            let (left, right) = panel.split_at_mut(n / 2 * CHANNELS);
            let (a, b) = masks.split_at_mut(masks.len().min(n / 2));
            let right_live = live.map(|current| current.advance(n / 2));
            let first = self.prepare(left, live, layer, &mut None, 0, &mut apply_panel)?;
            let mut second = None;
            let (branch, calls) =
                self.moe
                    .run_while(&first.input, order, layer, &mut None, a, 0, || {
                        second = Some(self.prepare(
                            right,
                            right_live,
                            layer,
                            &mut None,
                            0,
                            &mut apply_panel,
                        )?);
                        Ok(())
                    })?;
            combine(left, &branch, &first.inject, live)?;
            let second = second.ok_or_else(|| invalid("missing second attention half"))?;
            let (tail, more) = self.moe.run(&second.input, order, layer, &mut None, b, 0)?;
            combine(right, &tail, &second.inject, right_live)?;
            return Ok(calls + more);
        }
        // A terminal block may only need persistent writes and router
        // observations for some rows. Keep its original panel boundaries.
        let ffn = self.prepare(panel, live, layer, trace, start, apply_panel)?;
        let panel = &mut panel[start * CHANNELS..];
        let start_mask = start.min(masks.len());
        let masks = &mut masks[start_mask..];
        let (branch, calls) = self
            .moe
            .run(&ffn.input, order, layer, trace, masks, first_output)?;
        observe(trace, layer, "moe", &branch);
        combine(
            &mut panel[first_output * CHANNELS..],
            &branch,
            &ffn.inject[first_output * STREAMS..],
            live,
        )?;
        observe(trace, layer, "out", panel);
        Ok(calls)
    }
}
pub struct Prefix<'a> {
    embedding: Tensor<'a>,
    blocks: [Block<'a>; LAYERS],
    ple: QwenPle<'a>,
    identity: ModelIdentity,
    vocab: u32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Execution {
    /// Router selections across all layers, including rows without a live output.
    pub routed_assignments: usize,
    /// Actual expert-group invocations at the dispatcher boundary.
    pub routed_calls: usize,
    pub embedding_reads: crate::Reads,
    pub lexical_reads: crate::Reads,
}

impl<'a> Prefix<'a> {
    /// The model catalogue supplies the SHA-256 identities of its two immutable shards.
    pub fn open(
        body: &'a [u8],
        table: &'a [u8],
        identity: ModelIdentity,
        lexical_slots: usize,
    ) -> Result<Self> {
        let weights = Weights::open(body)?;
        Self::from_weights(body, table, identity, lexical_slots, &weights)
    }

    fn from_weights(
        body: &'a [u8],
        table: &'a [u8],
        identity: ModelIdentity,
        lexical_slots: usize,
        weights: &Weights<'a>,
    ) -> Result<Self> {
        let embedding = weights.tensor("token_embd.weight")?;
        let vocab = crate::format::qwen_hash(body)?.vocabulary();
        if embedding.dims().len() != 2
            || embedding.dims()[0] != HIDDEN
            || embedding.dims()[1] < vocab as usize
        {
            return Err(invalid(
                "model embedding shape is incompatible with its token catalogue",
            ));
        }
        let block = |layer| Block::open(weights, layer, DeltaLayer::open(weights, layer)?);
        Ok(Self {
            embedding,
            blocks: [block(0)?, block(1)?],
            ple: QwenPle::open(body, table, identity, lexical_slots)?,
            identity,
            vocab,
        })
    }

    pub fn request(&self, id: u128, journal: bool) -> PrefixState {
        PrefixState {
            identity: self.identity,
            id,
            position: 0,
            tokens: sha2::Sha256::new(),
            delta: self.blocks.each_ref().map(|block| {
                if journal {
                    block.attention.state_with_journal()
                } else {
                    block.attention.state()
                }
            }),
            ple: self.ple.request(id, HistoryLayout::Factored),
        }
    }

    pub fn step(
        &mut self,
        state: &mut PrefixState,
        token: u32,
        output: &mut [f32; CHANNELS],
    ) -> Result<()> {
        self.run(state, &[token], output, ExpertOrder::Token, None)
            .map(|_| ())
    }

    /// Write every layer-two residual in token order. The scratch panel is bounded
    /// independently of the total sequence length. Observations are panel-major.
    pub fn run(
        &mut self,
        state: &mut PrefixState,
        tokens: &[u32],
        output: &mut [f32],
        order: ExpertOrder,
        trace: Option<&mut Trace<'_>>,
    ) -> Result<Execution> {
        self.run_observed(state, tokens, output, order, trace, &mut [], None)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_observed(
        &mut self,
        state: &mut PrefixState,
        tokens: &[u32],
        output: &mut [f32],
        order: ExpertOrder,
        mut trace: Option<&mut Trace<'_>>,
        mut masks: &mut [routes::Mask],
        mut cuts: Option<&mut [Vec<f32>]>,
    ) -> Result<Execution> {
        debug_assert!(masks.is_empty() || masks.len() == tokens.len());
        if state.identity != self.identity
            || tokens.len().checked_mul(CHANNELS) != Some(output.len())
            || state.position.checked_add(tokens.len() as u64).is_none()
            || tokens.iter().any(|t| *t >= self.vocab)
        {
            return Err(invalid(
                "invalid prefix input, model identity, position or output extent",
            ));
        }
        let mut stats = Execution::default();
        for (ids, panel) in tokens
            .chunks(PANEL)
            .zip(output.chunks_mut(PANEL * CHANNELS))
        {
            let n = ids.len();
            let (panel_masks, rest) = masks.split_at_mut(n.min(masks.len()));
            masks = rest;
            let mut embeddings = vec![0.0; n * HIDDEN];
            stats.embedding_reads += self.embedding.gather(ids, &mut embeddings)?;
            for (x, repeated) in embeddings
                .chunks_exact(HIDDEN)
                .zip(panel.chunks_exact_mut(CHANNELS))
            {
                for stream in repeated.chunks_exact_mut(HIDDEN) {
                    stream.copy_from_slice(x);
                }
            }
            observe(&mut trace, 0, "embedding", &embeddings);
            for (layer, block) in self.blocks.iter().enumerate() {
                observe(&mut trace, layer, "in", panel);
                if layer == 1 {
                    let mut injected = vec![0.0; n * CHANNELS];
                    stats.lexical_reads += self
                        .ple
                        .prefill(
                            &mut state.ple,
                            ids,
                            panel.as_chunks::<CHANNELS>().0,
                            injected.as_chunks_mut::<CHANNELS>().0,
                        )?
                        .reads;
                    panel.copy_from_slice(&injected);
                    observe(&mut trace, layer, "ple_out", panel);
                }
                stats.routed_calls += block.run(
                    panel,
                    None,
                    order,
                    layer,
                    &mut trace,
                    panel_masks,
                    0..0,
                    |x, y| {
                        block.attention.prefill_capturing(
                            &mut state.delta[layer],
                            x,
                            y,
                            cuts.as_deref_mut().map(|c| &mut c[layer]),
                        )
                    },
                )?;
                stats.routed_assignments += n * 8;
            }
            for token in ids {
                state.tokens.update(token.to_le_bytes());
            }
            state.position += n as u64;
        }
        Ok(stats)
    }
}
