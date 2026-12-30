//! Native Qwen4-35B-A3B. Both files remain demand-paged. A CUDA stage
//! borrows idle cache space for growing request state, exactly as at admission.
use super::*;
use crate::{
    catalog,
    delta::DeltaProgram,
    ple::{CHANNELS, ModelIdentity},
    qwen::{CONTEXT, DEPTH, PANEL, TextModel, TextTokenizer, admission},
    weights::Weights,
};

const PROGRAM: DeltaProgram = DeltaProgram::Native11;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct HybridSource {
    pub body_file_bytes: usize,
    pub lexical_file_bytes: usize,
    /// Fixed host allowance for one active panel and the model's controls.
    pub host_working_set_bytes: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct HybridStage {
    pub recurrent_bytes: usize,
    /// Stored sizes, not a prediction of cache contents or hit rate.
    pub projection_source_bytes: usize,
    pub expert_bank_bytes: usize,
    /// Ceiling shared by projections and experts after reserving this request.
    /// None when the requested extent cannot run on this stage.
    pub weight_cache_limit_bytes: Option<usize>,
}

pub(super) struct Hybrid {
    pub(super) vocab: usize,
    pub(super) layers: [admission::WorkingSet; DEPTH],
    pub(super) source: HybridSource,
}

impl Hybrid {
    pub(super) fn read(path: &Path) -> Result<Self> {
        let companion =
            crate::engine::companion(path).ok_or("expected the first Qwen4 GGUF shard")?;
        let (body, body_sha256) = catalog::weights(path)?;
        let (table, table_sha256) = catalog::weights(&companion)?;
        // Validate the actual target shapes, lexical partition extents and
        // embedded vocabulary without evaluating a token or uploading weights.
        let model = TextModel::open_on(
            &body,
            &table,
            ModelIdentity {
                body_sha256,
                table_sha256,
            },
            128,
            None,
            None,
            PROGRAM,
            None,
        )?;
        TextTokenizer::open(&body)?;
        let vocab = model.vocabulary();
        let weights = Weights::open(&body)?;
        let layers =
            std::array::from_fn(|i| admission::working_set(weights.layouts(), &(i..i + 1)));
        let host_working_set_bytes = model.host_working_set;
        Ok(Self {
            vocab,
            layers,
            source: HybridSource {
                body_file_bytes: body.len(),
                lexical_file_bytes: table.len(),
                host_working_set_bytes,
            },
        })
    }

    fn host(&self, positions: usize, cuda: bool) -> usize {
        let n = positions.min(CONTEXT as usize);
        // Host image (including any packed KV mirrors), one private
        // tail and recurrent candidate. Use the same controls as admission.
        self.source.host_working_set_bytes
            + admission::host_budget(PROGRAM, n, cuda)
            + admission::host_budget(PROGRAM, 1, cuda)
            + crate::engine::control_bytes(CHANNELS, n)
    }
}

fn extent(mut fits: impl FnMut(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, CONTEXT as usize);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

impl Geometry for Hybrid {
    fn cuda(&self) -> bool {
        true
    }
    fn depth(&self) -> usize {
        DEPTH
    }
    fn context(&self) -> usize {
        CONTEXT as usize
    }
    fn hybrid(&self) -> Option<HybridSource> {
        Some(self.source)
    }

    fn evaluate(
        &self,
        stages: &[(&Gpu, usize)],
        positions: usize,
        weight_limit: usize,
        host: usize,
    ) -> Candidate {
        // Two host slots for the four-stream FP32 residual panel.
        let bridge_bytes = if stages.len() == 2 {
            2 * PANEL * CHANNELS * 4
        } else {
            0
        };
        let max_positions = extent(|n| self.host(n, !stages.is_empty()) + bridge_bytes <= host);
        let mut choice = Candidate {
            stages: Vec::with_capacity(stages.len()),
            host_bytes: self.host(positions, !stages.is_empty()) + bridge_bytes,
            bridge_bytes,
            max_positions,
            limiting_resource: if max_positions == self.context() {
                "model context"
            } else {
                "host memory"
            }
            .into(),
            estimated_row_us: None,
        };
        let mut first = 0;
        for &(gpu, end) in stages {
            let layers = &self.layers[first..end];
            let peak = layers.iter().map(|l| l.peak).max().unwrap();
            let plan = admission::Plan::new(
                first..end,
                PROGRAM,
                self.vocab,
                gpu.usable_bytes,
                weight_limit,
                peak,
            );
            let fits = extent(|n| plan.budget(n) <= plan.capacity());
            if fits < choice.max_positions {
                choice.max_positions = fits;
                choice.limiting_resource = format!("{} memory", gpu.uuid);
            }
            let kv = plan.indexed_bytes(positions);
            choice.stages.push(StagePlan {
                ordinal: gpu.ordinal,
                uuid: gpu.uuid.clone(),
                first_layer: first,
                layers: end - first,
                weight_bytes: plan.floor,
                workspace_bytes: plan.scratch,
                kv_bytes: kv,
                required_bytes: plan.floor + plan.scratch + plan.recurrent + kv,
                hybrid: Some(HybridStage {
                    recurrent_bytes: plan.recurrent,
                    projection_source_bytes: layers.iter().map(|l| l.shared).sum(),
                    expert_bank_bytes: layers.iter().map(|l| l.experts).sum(),
                    weight_cache_limit_bytes: plan.limit(plan.budget(positions)),
                }),
            });
            first = end;
        }
        choice
    }
}
