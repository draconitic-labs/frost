//! Initial placement for Talon, a compact or GGUF Qwen3 or native hybrid Qwen4 request.
//! The loader and worker recheck the physical heaps after this snapshot.
mod hybrid;
mod inventory;

pub use hybrid::{HybridSource, HybridStage};

use crate::{
    decoder::{Decoder, Source},
    device::dense::{PAGE, PANEL, Stage},
    engine::{Placement, Program, Result},
    pack::Shards,
};
pub use inventory::Gpu;
pub use inventory::host_limit;
pub(crate) use inventory::{display_reserve, free_reserve, name as uuid_name, usable};
use serde::{Deserialize, Serialize};
use std::{cmp::Ordering, collections::BTreeMap, fs, path::Path};

/// User-supplied per-row measurements for this model, cache policy and
/// representative context. Hybrid layer time includes expected expert loads.
/// Each stage uploads and downloads an FP32 hidden row. Head includes its own
/// transfers. A serial request pays both stages and the complete host handoff.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RowCost {
    pub layer_us: f64,
    pub head_us: f64,
    pub upload_us: f64,
    pub download_us: f64,
}
/// Keys are full CUDA UUIDs, independent of CUDA_VISIBLE_DEVICES order.
pub type Costs = BTreeMap<String, RowCost>;

#[derive(Clone, Debug, Serialize)]
pub struct StagePlan {
    pub ordinal: usize,
    pub uuid: String,
    pub first_layer: usize,
    pub layers: usize,
    /// Resident weights for compact stages or the minimum live projection
    /// working set for a hybrid stage with an evictable weight cache.
    pub weight_bytes: usize,
    pub workspace_bytes: usize,
    pub kv_bytes: usize,
    pub required_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<HybridStage>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Candidate {
    /// Empty means the model executes on CPU.
    pub stages: Vec<StagePlan>,
    pub host_bytes: usize,
    pub bridge_bytes: usize,
    pub max_positions: usize,
    pub limiting_resource: String,
    pub estimated_row_us: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Plan {
    pub positions: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<HybridSource>,
    pub model_context: usize,
    pub weight_limit_bytes: usize,
    pub host_limit_bytes: usize,
    pub devices: Vec<Gpu>,
    pub unavailable: Vec<String>,
    pub cuda_candidates: usize,
    pub feasible_cuda_candidates: usize,
    pub selection_policy: &'static str,
    pub selected: Option<Candidate>,
    pub max_positions: usize,
    pub largest_cuda: Option<Candidate>,
    pub cpu: Candidate,
}

/// First device, optional (second ordinal, first layer on that device), and arithmetic.
pub type Execution = (Placement, Option<(usize, usize)>, Program);

impl Plan {
    pub fn execution(&self) -> Result<Execution> {
        let Some(choice) = &self.selected else {
            let constraint = self
                .largest_cuda
                .as_ref()
                .map_or("unavailable", |c| c.limiting_resource.as_str());
            return Err(format!(
                "requested {} positions, at most {} fit (CUDA limited by {constraint}, CPU by {})",
                self.positions, self.max_positions, self.cpu.limiting_resource
            )
            .into());
        };
        let Some(first) = choice.stages.first() else {
            let program = if self.hybrid.is_some() {
                Program::Native
            } else {
                Program::Reference
            };
            return Ok((Placement::Cpu, None, program));
        };
        for stage in &choice.stages {
            inventory::verify(stage.ordinal, &stage.uuid)?;
        }
        Ok((
            Placement::Cuda {
                ordinal: first.ordinal,
                weight_bytes: self.weight_limit_bytes,
            },
            choice.stages.get(1).map(|s| (s.ordinal, s.first_layer)),
            Program::Native,
        ))
    }
}

/// positions includes every requested prompt and output position.
pub fn plan(
    path: &Path,
    positions: usize,
    weight_bytes: usize,
    costs: Option<&Costs>,
) -> Result<Plan> {
    plan_in(path, positions, weight_bytes, costs, &Default::default())
}

/// Respect outstanding host and physical device promises before choosing a cut.
pub fn plan_in(
    path: &Path,
    positions: usize,
    weight_bytes: usize,
    costs: Option<&Costs>,
    pool: &crate::engine::LoadPool<'_>,
) -> Result<Plan> {
    if positions == 0 {
        return Err("expected a nonempty context promise".into());
    }
    let model: Box<dyn Geometry> = match crate::engine::shard(path)? {
        Some(body) if crate::engine::companion(&body).is_some() => {
            Box::new(hybrid::Hybrid::read(&body)?)
        }
        Some(file) => Box::new(Footprint::gguf(&file)?),
        None => Box::new(Footprint::read(path)?),
    };
    let (devices, mut unavailable) = if model.cuda() {
        inventory::probe(pool)
    } else {
        (
            Vec::new(),
            vec!["pack geometry unsupported by resident CUDA".into()],
        )
    };
    // Represent automatic placement by the live largest heap in the
    // printed plan. Each candidate still checks its own card and stage.
    let weight_bytes = if weight_bytes == usize::MAX {
        devices.iter().map(|d| d.usable_bytes).max().unwrap_or(0)
    } else {
        weight_bytes
    };
    let mut report = model.choose_in(
        positions,
        weight_bytes,
        pool.host_budget(inventory::host_limit()?),
        pool.pinned_budget(),
        devices,
        costs,
    )?;
    report.unavailable.append(&mut unavailable);
    Ok(report)
}

// The planner includes a request in its estimate. The live model charges
// those controls separately for each claim, including retained prefixes.
pub(crate) fn dense_working_set(model: &Decoder<'_>, tokenizer: usize, resident: bool) -> usize {
    let footprint = Footprint::dense(model, tokenizer);
    let fixed = if resident {
        footprint.host_cuda
    } else {
        footprint.host_cpu
    };
    fixed - crate::engine::control_bytes(model.cfg.hidden_size, 0)
}

pub(crate) fn page_overhead(layers: usize, stages: usize) -> usize {
    (32 * layers).max(256 * if stages == 0 { layers } else { stages })
}

struct Footprint {
    // Prefix sums make every possible cut constant-time.
    body: Vec<usize>,
    final_weights: usize,
    workspace: [usize; 2],
    kv_page_per_layer: usize,
    cpu_page_per_layer: usize,
    context: usize,
    host_cpu: usize,
    host_cuda: usize,
    bridge: usize,
    cuda: bool,
}

impl Footprint {
    fn read(path: &Path) -> Result<Self> {
        let (shards, _) = Shards::open(path)?;
        let source = if shards.talon() {
            Source::Talon(shards.tensors()?)
        } else if shards.packed() {
            Source::Safe(shards.tensors()?, true, None)
        } else {
            return Err("placement requires a Talon or compact Qwen3 pack".into());
        };
        // Decoder validates names, dimensions and scales once. The large
        // matrices remain borrowed views. No model weights are sent to CUDA.
        let model = Decoder::load(&fs::read(path.join("config.json"))?, source)?;
        Ok(Self::dense(
            &model,
            fs::metadata(path.join("tokenizer.json"))?.len() as usize,
        ))
    }

    fn gguf(path: &Path) -> Result<Self> {
        let file = crate::gguf::open(path)?;
        let model = Decoder::load(
            &file.config,
            Source::Gguf(crate::weights::Weights::open_set(&file.weights)?),
        )?;
        if model.cfg.offload_only() {
            return Err(format!("{} requires explicit CUDA offload", model.cfg.model_type).into());
        }
        Ok(Self::dense(&model, file.tokenizer.len()))
    }

    fn dense(model: &Decoder<'_>, tokenizer: usize) -> Self {
        let c = &model.cfg;
        let cuda = if model.packed {
            Stage::supports(c)
        } else {
            model.supports_resident_gguf()
        };
        let reserve = if model.packed {
            Stage::reserve
        } else {
            Stage::reserve_gguf
        };
        let head = model.head.data.len();
        let final_weights = head + model.norm.len() * 4;
        let mut body = vec![0];
        let mut small = model.norm.len() * 4;
        for layer in &model.layers {
            body.push(body.last().unwrap() + Stage::body_bytes(std::slice::from_ref(layer), None));
            small += 4 * (2 * c.hidden_size + 2 * c.dim() + 4 * layer.mix.len());
        }
        // Budget host controls, tokenizer source, panel scratch, full scores
        // and sampling scratch. CPU keeps the packed working set; a CUDA
        // request only needs embedding gathers and the small controls on host.
        let hidden_panel = PANEL * c.hidden_size * 4;
        let scratch = tokenizer + (16 << 20) + 4 * hidden_panel + (4 * PANEL + 64) * c.vocab_size;
        let scratch = scratch.max((64 << 20) + 64 * c.vocab_size)
            + crate::engine::control_bytes(c.hidden_size, 0);
        let cpu_panel = 4
            * PANEL
            * (2 * c.num_attention_heads * c.dim() + 2 * c.kv_width() + 3 * c.intermediate_size);
        let host_cpu = scratch
            + model.adapter_bytes()
            + cpu_panel
            + body.last().unwrap()
            + final_weights
            + if c.tie_word_embeddings {
                0
            } else {
                model.embedding.data.len()
            };
        let kv_page_per_layer = PAGE * c.kv_width() * 4;
        Self {
            body,
            final_weights,
            workspace: if cuda {
                [reserve(c, 0), reserve(c, head)]
            } else {
                [0, 0]
            },
            kv_page_per_layer,
            // GGUF CPU fallback uses FP32 vectors with geometric growth.
            cpu_page_per_layer: if model.packed {
                kv_page_per_layer
            } else {
                4 * kv_page_per_layer
            },
            context: c.max_position_embeddings,
            host_cpu,
            host_cuda: scratch + small + head,
            bridge: 2 * hidden_panel,
            cuda,
        }
    }
}

trait Geometry {
    fn cuda(&self) -> bool;
    fn depth(&self) -> usize;
    fn context(&self) -> usize;
    fn hybrid(&self) -> Option<HybridSource> {
        None
    }

    fn evaluate(
        &self,
        stages: &[(&Gpu, usize)],
        positions: usize,
        weight_limit: usize,
        host: usize,
    ) -> Candidate;

    #[cfg(test)]
    fn choose(
        &self,
        positions: usize,
        weight_bytes: usize,
        host: usize,
        devices: Vec<Gpu>,
        costs: Option<&Costs>,
    ) -> Result<Plan> {
        self.choose_in(positions, weight_bytes, host, usize::MAX, devices, costs)
    }

    fn choose_in(
        &self,
        positions: usize,
        weight_bytes: usize,
        host: usize,
        pinned: usize,
        devices: Vec<Gpu>,
        costs: Option<&Costs>,
    ) -> Result<Plan> {
        let n = self.depth();
        let hybrid = self.hybrid();
        if let Some(costs) = costs {
            for d in &devices {
                let t = costs
                    .get(&d.uuid)
                    .ok_or_else(|| format!("missing row costs for {}", d.uuid))?;
                if [t.layer_us, t.head_us, t.upload_us, t.download_us]
                    .iter()
                    .any(|v| !v.is_finite() || *v <= 0. || *v > f64::MAX / 4096.)
                {
                    return Err("row costs must be finite positive microseconds".into());
                }
            }
        }
        let mut report = Plan {
            positions,
            model_context: self.context(),
            hybrid,
            weight_limit_bytes: weight_bytes,
            host_limit_bytes: host,
            devices,
            unavailable: Vec::new(),
            cuda_candidates: 0,
            feasible_cuda_candidates: 0,
            selection_policy: if costs.is_some() {
                "least_supplied_row_cost"
            } else {
                "single_gpu_then_largest_head_heap"
            },
            selected: None,
            max_positions: 0,
            largest_cuda: None,
            cpu: self.evaluate(&[], positions, weight_bytes, host),
        };
        let mut consider = |stages: &[(&Gpu, usize)]| {
            let mut candidate = self.evaluate(stages, positions, weight_bytes, host);
            // Dense splits allocate portable pinned slots at open. Hybrid
            // residual handoffs use ordinary host panels.
            if hybrid.is_none() && candidate.bridge_bytes > pinned {
                candidate.max_positions = 0;
                candidate.limiting_resource = "pinned host memory".into();
            }
            if let Some(prices) = costs {
                candidate.estimated_row_us = Some(
                    candidate
                        .stages
                        .iter()
                        .map(|stage| {
                            let t = &prices[&stage.uuid];
                            t.upload_us
                                + t.download_us
                                + t.layer_us * stage.layers as f64
                                + if stage.first_layer + stage.layers == n {
                                    t.head_us
                                } else {
                                    0.
                                }
                        })
                        .sum(),
                );
            }
            report.cuda_candidates += 1;
            if candidate.max_positions >= positions {
                report.feasible_cuda_candidates += 1;
                if report
                    .selected
                    .as_ref()
                    .is_none_or(|old| prefer(&candidate, old, &report.devices))
                {
                    report.selected = Some(candidate.clone());
                }
            }
            if report.largest_cuda.as_ref().is_none_or(|old| {
                candidate.max_positions > old.max_positions
                    || (candidate.max_positions == old.max_positions
                        && prefer(&candidate, old, &report.devices))
            }) {
                report.largest_cuda = Some(candidate);
            }
        };
        let first_cut = if hybrid.is_some() {
            crate::qwen::LAYERS
        } else {
            1
        };
        for a in &report.devices {
            consider(&[(a, n)]);
            for b in &report.devices {
                if a.uuid == b.uuid {
                    continue;
                }
                for cut in first_cut..n {
                    consider(&[(a, cut), (b, n)]);
                }
            }
        }
        report.max_positions = report
            .cpu
            .max_positions
            .max(report.largest_cuda.as_ref().map_or(0, |c| c.max_positions));
        if report.selected.is_none() && positions <= report.cpu.max_positions {
            report.selected = Some(report.cpu.clone());
        }
        Ok(report)
    }
}

impl Geometry for Footprint {
    fn cuda(&self) -> bool {
        self.cuda
    }
    fn depth(&self) -> usize {
        self.body.len() - 1
    }
    fn context(&self) -> usize {
        self.context
    }

    fn evaluate(
        &self,
        stages: &[(&Gpu, usize)],
        positions: usize,
        weight_limit: usize,
        host: usize,
    ) -> Candidate {
        let n = self.body.len() - 1;
        let bridge_bytes = if stages.len() == 2 { self.bridge } else { 0 };
        // One private bundle for a retained partial page or verification.
        let pages = positions.div_ceil(PAGE) + 1;
        let cpu = stages.is_empty();
        let host_fixed = if cpu {
            self.host_cpu
        } else {
            self.host_cuda + bridge_bytes
        };
        // Include admission's per-position controls and page descriptors.
        let per_page = crate::engine::CONTROL_PER_POSITION * PAGE
            + page_overhead(n, stages.len())
            + if cpu { n * self.cpu_page_per_layer } else { 0 };
        let mut choice = Candidate {
            stages: Vec::with_capacity(stages.len()),
            host_bytes: host_fixed.saturating_add(pages.saturating_mul(per_page)),
            bridge_bytes,
            max_positions: self.context,
            limiting_resource: "model context".into(),
            estimated_row_us: None,
        };
        let mut constrain = |bytes: usize, page: usize, resource: String| {
            let allowed = (bytes / page).saturating_sub(1).saturating_mul(PAGE);
            if allowed < choice.max_positions {
                choice.max_positions = allowed;
                choice.limiting_resource = resource;
            }
        };
        constrain(
            host.saturating_sub(host_fixed),
            per_page,
            "host memory".into(),
        );
        let mut first = 0;
        for &(gpu, end) in stages {
            let layers = end - first;
            let last = end == n;
            let weights =
                self.body[end] - self.body[first] + if last { self.final_weights } else { 0 };
            let workspace = self.workspace[usize::from(last)];
            let stride = layers * self.kv_page_per_layer;
            let kv = pages.saturating_mul(stride);
            if weights > weight_limit {
                constrain(0, stride, format!("{} weight limit", gpu.uuid));
            }
            constrain(
                gpu.usable_bytes.saturating_sub(weights + workspace),
                stride,
                format!("{} memory", gpu.uuid),
            );
            choice.stages.push(StagePlan {
                ordinal: gpu.ordinal,
                uuid: gpu.uuid.clone(),
                first_layer: first,
                layers,
                weight_bytes: weights,
                workspace_bytes: workspace,
                kv_bytes: kv,
                required_bytes: (weights + workspace).saturating_add(kv),
                hybrid: None,
            });
            first = end;
        }
        choice
    }
}

// Without supplied timings avoid a bridge, prefer the larger card for the
// head and keep as many layers as possible there. UUID breaks physical ties.
fn prefer(a: &Candidate, b: &Candidate, devices: &[Gpu]) -> bool {
    let order = match (a.estimated_row_us, b.estimated_row_us) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        _ => Ordering::Equal,
    };
    let last = |c: &Candidate| {
        let s = c.stages.last().unwrap();
        let heap = devices.iter().find(|d| d.uuid == s.uuid).unwrap();
        (heap.total_bytes, s.layers, c.max_positions)
    };
    order
        .then(a.stages.len().cmp(&b.stages.len()))
        .then_with(|| last(b).cmp(&last(a)))
        .then_with(|| {
            a.stages
                .iter()
                .map(|s| &s.uuid)
                .cmp(b.stages.iter().map(|s| &s.uuid))
        })
        .is_lt()
}

#[cfg(test)]
mod tests;
