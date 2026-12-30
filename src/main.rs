mod http;
use clap::{Args, Parser, Subcommand, ValueEnum};
use draconitic::{
    conditional::Conditional,
    engine::{Claim, LoadPool, Model, Placement, PoolLimits, Program, Request, Result},
    library::Library,
    sampling::TopKPolicy,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Run a local Draconitic text model")]
struct Cli {
    /// Root for published models. Use @tag in place of a model path.
    #[arg(long, global = true)]
    library: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}
#[derive(Clone, Copy, ValueEnum, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
enum Backend {
    #[default]
    Auto,
    Cpu,
    Cuda,
}
// Absence means no artificial ceiling. Device discovery, load-pool
// commitments and the model's KV and scratch space determine actual use.
fn bytes(mib: Option<usize>) -> Result<usize> {
    mib.map_or(Some(usize::MAX), |n| n.checked_mul(1 << 20))
        .ok_or_else(|| "worker memory budget overflow".into())
}

#[derive(Clone, Args, Deserialize)]
#[serde(default)]
struct Hardware {
    /// Choose a CPU/CUDA plan with room for this many total positions.
    #[arg(long)]
    plan_positions: Option<usize>,
    /// JSON file of measured per-device row costs, keyed by CUDA UUID.
    #[arg(long, requires = "plan_positions")]
    costs: Option<PathBuf>,
    /// Auto chooses a resident compact CUDA program when it fits.
    #[arg(long, value_enum, default_value = "auto")]
    program: Program,
    /// Use a six-bit screen for native Qwen4 full-support draws with a CPU head.
    #[arg(long)]
    progressive_head: bool,
    #[arg(long)]
    separate_experts: bool,
    #[arg(long)]
    tensor_depth: Vec<String>,
    #[arg(long)]
    strata: Option<PathBuf>,
    #[arg(long, default_value_t = 4)]
    depth: usize,
    #[arg(long, value_enum, default_value = "ordered")]
    load_order: draconitic::strata::LoadOrder,
    #[arg(long, value_enum, default_value = "compact")]
    packing: draconitic::strata::Packing,
    #[arg(long, value_enum, default_value = "auto")]
    device: Backend,
    /// CUDA ordinal. Auto selects the largest visible heap. Explicit CUDA defaults to 0.
    #[arg(long)]
    ordinal: Option<usize>,
    /// Run the remaining Qwen3 pack or Qwen4 layers and head on this CUDA ordinal.
    #[arg(long, requires = "split_at")]
    second_ordinal: Option<usize>,
    /// Zero-based first layer on the second CUDA device.
    #[arg(long, requires = "second_ordinal")]
    split_at: Option<usize>,
    /// Prefer the largest available discrete AMD Vulkan heap for Qwen4 expert layers.
    #[arg(long, conflicts_with_all = ["vulkan_ordinal", "vulkan_layers", "vulkan_mib"])]
    amd_experts: bool,
    /// Vulkan loader ordinal for complete routed expert sets on a separate physical device.
    #[arg(long, requires = "vulkan_layers")]
    vulkan_ordinal: Option<usize>,
    /// Half-open Qwen4 layer range, e.g. 8..10.
    #[arg(long, requires = "vulkan_ordinal")]
    vulkan_layers: Option<String>,
    /// Upper bound for Vulkan device and staging allocations, in MiB.
    #[arg(long, default_value_t = 256)]
    vulkan_mib: usize,
    /// Optional ceiling for cached GPU weights in MiB. Defaults to available space.
    #[arg(long)]
    gpu_mib: Option<usize>,
}
impl Default for Hardware {
    fn default() -> Self {
        Self {
            plan_positions: None,
            costs: None,
            program: Program::Auto,
            progressive_head: false,
            tensor_depth: Vec::new(),
            separate_experts: false,
            strata: None,
            depth: 4,
            load_order: draconitic::strata::LoadOrder::Ordered,
            packing: draconitic::strata::Packing::Compact,
            device: Backend::Auto,
            ordinal: None,
            second_ordinal: None,
            split_at: None,
            amd_experts: false,
            vulkan_ordinal: None,
            vulkan_layers: None,
            vulkan_mib: 256,
            gpu_mib: None,
        }
    }
}
fn placement_plan(
    path: &Path,
    positions: usize,
    gpu_mib: Option<usize>,
    costs: Option<&Path>,
    pool: &LoadPool<'_>,
) -> Result<draconitic::placement::Plan> {
    let costs = costs
        .map(fs::read)
        .transpose()?
        .map(|data| serde_json::from_slice(&data))
        .transpose()?;
    draconitic::placement::plan_in(path, positions, bytes(gpu_mib)?, costs.as_ref(), pool)
}
impl Hardware {
    fn open(&self, path: &Path) -> Result<Model> {
        self.open_in(path, &LoadPool::default())
    }
    fn open_in(&self, path: &Path, pool: &LoadPool<'_>) -> Result<Model> {
        if self.strata.is_none() && !self.tensor_depth.is_empty() {
            return Err("tensor depth requires a Strata file".into());
        }
        let rules = self
            .tensor_depth
            .iter()
            .map(|item| -> Result<_> {
                let (group, depth) = item
                    .rsplit_once('=')
                    .ok_or("expected tensor fragment=depth")?;
                Ok((group.to_owned(), depth.parse()?))
            })
            .collect::<Result<Vec<_>>>()?;
        let prefix = self
            .strata
            .as_ref()
            .map(|p| draconitic::strata::PrefixOptions {
                file: p.clone(),
                depth: self.depth,
                order: self.load_order,
                packing: self.packing,
                tensor_depth: rules,
            });
        if self.second_ordinal.is_some() != self.split_at.is_some() {
            return Err("supply both second_ordinal and split_at".into());
        }
        if self.amd_experts && (self.vulkan_ordinal.is_some() || self.vulkan_layers.is_some()) {
            return Err("choose either automatic AMD or explicit Vulkan placement".into());
        }
        let vulkan = match (self.vulkan_ordinal, self.vulkan_layers.as_deref()) {
            (None, None) => None,
            (Some(ordinal), Some(range)) => {
                let (a, b) = range
                    .split_once("..")
                    .ok_or("expected Vulkan layer range START..END")?;
                Some(draconitic::engine::VulkanPlacement {
                    ordinal,
                    layers: a.parse()?..b.parse()?,
                    budget_bytes: self
                        .vulkan_mib
                        .checked_mul(1 << 20)
                        .ok_or("Vulkan budget overflow")?,
                })
            }
            _ => return Err("supply both vulkan_ordinal and vulkan_layers".into()),
        };
        let (placement, split, program) = if let Some(positions) = self.plan_positions {
            if !matches!(self.device, Backend::Auto)
                || self.ordinal.is_some()
                || self.second_ordinal.is_some()
                || self.program != Program::Auto
                || vulkan.is_some()
                || prefix.is_some()
            {
                return Err(
                    "automatic placement conflicts with an explicit executor or program".into(),
                );
            }
            placement_plan(path, positions, self.gpu_mib, self.costs.as_deref(), pool)?
                .execution()?
        } else {
            if self.costs.is_some() {
                return Err("costs require plan_positions".into());
            }
            (
                self.placement(path)?,
                self.second_ordinal.zip(self.split_at),
                if self.progressive_head && self.program == Program::Auto {
                    Program::Native
                } else {
                    self.program
                },
            )
        };
        let mut model = Model::open_configured(
            path,
            placement,
            prefix,
            split,
            program,
            if self.amd_experts {
                draconitic::engine::VulkanRequest::Amd
            } else {
                vulkan.into()
            },
            self.progressive_head
                .then_some(self.plan_positions.unwrap_or(1)),
            pool,
        )?;
        if !self.progressive_head
            && let Some(positions) = self.plan_positions
        {
            model.check_extent(positions)?;
        }
        model.set_expert_batching(!self.separate_experts);
        Ok(model)
    }
    fn placement(&self, path: &Path) -> Result<Placement> {
        Ok(match self.device {
            Backend::Cpu => Placement::Cpu,
            Backend::Auto if draconitic::pack::requires_ordered_cpu(path)? => {
                if self.ordinal.is_some() {
                    return Err("Talon release requires the ordered CPU program".into());
                }
                Placement::Cpu
            }
            Backend::Auto if !draconitic::device::Device::available() => Placement::Cpu,
            Backend::Cuda | Backend::Auto => Placement::Cuda {
                ordinal: match (self.device, self.ordinal) {
                    (_, Some(id)) => id,
                    (Backend::Auto, None) => draconitic::device::Device::preferred_ordinal()?,
                    _ => 0,
                },
                weight_bytes: bytes(self.gpu_mib)?,
            },
        })
    }
}
#[derive(Clone, Args, Deserialize)]
#[serde(default)]
struct Sampling {
    #[arg(long, default_value_t = 1)]
    top_k: usize,
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            top_k: 1,
            temperature: 0.,
            seed: 0,
        }
    }
}
impl Sampling {
    fn policy(&self, vocabulary: usize) -> Result<TopKPolicy> {
        let policy = TopKPolicy::new(self.top_k, self.temperature, self.seed)?;
        policy.count(vocabulary)?;
        Ok(policy)
    }
}
#[derive(Subcommand)]
enum Command {
    /// Atomically name a Talon or compact pack, Qwen3 GGUF or Qwen4 shard pair.
    Publish {
        source: PathBuf,
        tag: String,
        #[arg(long)]
        replace: bool,
    },
    /// List local model tags and object digests.
    Models,
    /// Verify the complete object behind a tag and print its absolute path.
    Resolve { tag: String },
    /// Inspect Talon, compact or GGUF Qwen3 and native Qwen4 placements without uploading weights.
    Plan {
        model: PathBuf,
        #[arg(long)]
        positions: usize,
        #[arg(long)]
        gpu_mib: Option<usize>,
        #[arg(long)]
        costs: Option<PathBuf>,
    },
    /// Convert a Qwen3 BF16 checkpoint into a new immutable compact pack.
    Import {
        source: PathBuf,
        destination: PathBuf,
        /// Produce the uncorrected reference for the same quantization.
        #[arg(long)]
        no_correction: bool,
        /// Fit only independent scalar gains for a matched control pack.
        #[arg(long, conflicts_with = "no_correction")]
        diagonal_only: bool,
        /// JSON per-layer input second moments, diagonal or factored.
        #[arg(long, conflicts_with = "no_correction")]
        second_moments: Option<PathBuf>,
    },
    /// Generate from a literal UTF-8 prompt.
    Generate {
        model: PathBuf,
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 16)]
        tokens: usize,
        #[arg(long)]
        json: bool,
        /// Verify repeated spans with up to three draft tokens per compact panel.
        #[arg(long)]
        lookup: bool,
        /// Charge direct execution and verification depths one to four by observed time.
        #[arg(long)]
        adaptive: bool,
        /// Separate tokenizer-compatible model with a private short context.
        #[arg(long)]
        draft_model: Option<PathBuf>,
        /// CUDA device for the drafter. Otherwise the drafter runs on CPU.
        #[arg(long, requires = "draft_model")]
        draft_ordinal: Option<usize>,
        /// Propose from the trained extra block of a native Qwen4 pack.
        #[arg(long, conflicts_with = "draft_model")]
        mtp: bool,
        /// JSON array of distinct original IDs to score in the private drafter.
        #[arg(long)]
        draft_ids: Option<PathBuf>,
        #[command(flatten)]
        hardware: Hardware,
        #[command(flatten)]
        sampling: Sampling,
    },
    /// Encode a literal prompt using the model's tokenizer.
    Tokenize { model: PathBuf, text: String },
    /// Score the next token at each position of a fixed sequence.
    Score {
        model: PathBuf,
        #[arg(long,conflicts_with_all=["text","token_file"],required_unless_present_any=["text","token_file"])]
        ids: Option<String>,
        #[arg(long, conflicts_with = "token_file")]
        text: Option<String>,
        #[arg(long)]
        token_file: Option<PathBuf>,
        #[arg(long)]
        logits: Option<PathBuf>,
        /// Requested teacher-forced rows per panel, capped at 16.
        #[arg(long, default_value = "16")]
        batch_size: std::num::NonZeroUsize,
        #[command(flatten)]
        hardware: Hardware,
    },
    /// Serve a local model through OpenAI-compatible text and streaming endpoints.
    Http {
        model: PathBuf,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Upper bound for host reservations, including retained delivery logs, in MiB.
        #[arg(long)]
        host_mib: Option<usize>,
        /// Keep up to two budgeted native Qwen4 forks for low-latency local reuse.
        #[arg(long)]
        hot_prefixes: bool,
        /// Accept documents up to 16 MiB and set aside host memory for upload and tokenization.
        #[arg(long)]
        document_input: bool,
        #[arg(long, hide = true)]
        worker: bool,
        #[command(flatten)]
        hardware: Hardware,
    },
    /// Keep multiple named models and live requests in one process. One JSON object per line.
    Serve {
        /// Upper bound per physical device across all loaded handles, in MiB.
        #[arg(long)]
        device_mib: Option<usize>,
        /// Upper bound for worker host reservations, including staging, in MiB.
        #[arg(long)]
        host_mib: Option<usize>,
        /// Upper bound for pinned staging within the host budget, in MiB.
        #[arg(long)]
        pinned_host_mib: Option<usize>,
    },
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn memory() -> Value {
    let mut fields = serde_json::Map::new();
    for path in ["/proc/self/status", "/proc/self/io"] {
        for line in fs::read_to_string(path).unwrap_or_default().lines() {
            if let Some((k, v)) = line.split_once(':')
                && ["VmRSS", "VmHWM", "RssAnon", "RssFile", "read_bytes"].contains(&k)
                && let Some(n) = v
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
            {
                fields.insert(
                    k.into(),
                    json!(if k == "read_bytes" { n } else { n * 1024 }),
                );
            }
        }
    }
    Value::Object(fields)
}
fn writable(path: &Path) -> Result<tempfile::NamedTempFile> {
    Ok(tempfile::NamedTempFile::new_in(
        path.parent()
            .filter(|s| !s.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?)
}
#[allow(clippy::too_many_arguments)]
fn generate(
    mut model: Model,
    prompt: String,
    n: usize,
    report: bool,
    lookup: bool,
    mut controller: Option<Conditional>,
    sampling: Sampling,
    begin: Instant,
    open_ms: f64,
) -> Result<()> {
    let prompt_ids = model.encode(&prompt)?;
    if prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    let policy = sampling.policy(model.vocabulary())?;
    let extent = prompt_ids.len().saturating_add(n);
    if let Some(session) = &controller {
        session.check_extent(&model, extent)?;
    } else {
        model.check_extent(extent)?;
    }
    let mut r = model.request(policy)?;
    let mut ids = Vec::new();
    let mut steps = Vec::new();
    let mut first = None;
    let mut stopped = false;
    let mut emitted = 0;
    let mut rounds = Vec::new();
    while ids.len() < n && !stopped {
        let t = Instant::now();
        let batch = if ids.is_empty() {
            model.push(&mut r, &prompt_ids)?;
            let next = model.decide(&mut r)?;
            first = Some(ms(begin));
            vec![next]
        } else if let Some(c) = &mut controller {
            c.advance(&mut model, &mut r, n - ids.len())?
        } else if lookup {
            model.advance_lookup(&mut r, n - ids.len())?
        } else {
            vec![model.advance(&mut r)?]
        };
        rounds.push(batch.len());
        steps.push(ms(t));
        for next in batch {
            if model.is_stop(next) {
                stopped = true;
                break;
            }
            ids.push(next);
        }
        if !report {
            let text = model.decode(&ids)?;
            // A byte-level token may end inside a UTF-8 codepoint. Emit the completed prefix.
            let complete = text.trim_end_matches('\u{fffd}');
            if complete.len() > emitted {
                io::stdout().write_all(&complete.as_bytes()[emitted..])?;
                io::stdout().flush()?;
                emitted = complete.len()
            }
        }
    }
    let text = model.decode(&ids)?;
    if report {
        println!(
            "{}",
            json!({"text":text,"prompt_ids":prompt_ids,"tokens":ids,"stopped":stopped,"open_ms":open_ms,"first_token_ms":first,"step_ms":steps,"round_choices":rounds,"routes":r.route_stats(),"conditional":controller.as_ref().map(Conditional::stats),"strata":model.storage_stats(),"device":model.device_stats(),"second_device":model.second_stats(),"vulkan":model.vulkan_stats(),"progressive_head":model.progressive_head_stats(),"memory_bytes":memory()})
        )
    } else {
        io::stdout().write_all(&text.as_bytes()[emitted..])?;
        println!()
    }
    Ok(())
}
fn score(
    mut model: Model,
    ids: Vec<u32>,
    path: Option<PathBuf>,
    batch_size: usize,
    begin: Instant,
    open_ms: f64,
) -> Result<()> {
    if ids.len() < 2 || ids.iter().any(|&t| t as usize >= model.vocabulary()) {
        return Err("score needs at least two valid token IDs".into());
    }
    model.check_extent(ids.len())?;
    let mut file = path.as_deref().map(writable).transpose()?;
    let mut r = model.request(TopKPolicy::new(1, 0., 0)?)?;
    let mut rows = Vec::new();
    let mut nll = 0.;
    let positions = ids.len() - usize::from(file.is_none());
    let vocab = model.vocabulary();
    // Bound the host score buffer to one worker panel even if the
    // caller offers a much larger grouping.
    let batch_size = batch_size.min(16);
    let mut panel = Vec::new();
    for (start, chunk) in ids[..positions].chunks(batch_size).enumerate() {
        let size = vocab
            .checked_mul(chunk.len())
            .ok_or("score panel size overflow")?;
        panel.try_reserve_exact(size.saturating_sub(panel.len()))?;
        panel.resize(size, 0.);
        model.push_scored(&mut r, chunk, &mut panel)?;
        for (j, scores) in panel.chunks_exact(vocab).enumerate() {
            let i = start * batch_size + j;
            if scores.iter().any(|s| !s.is_finite()) {
                return Err("nonfinite score".into());
            }
            if let Some(f) = &mut file {
                let bytes: Vec<u8> = scores.iter().flat_map(|x| x.to_le_bytes()).collect();
                f.write_all(&bytes)?;
            }
            if let Some(&target) = ids.get(i + 1) {
                let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let loss = scores
                    .iter()
                    .map(|&x| (f64::from(x) - f64::from(best)).exp())
                    .sum::<f64>()
                    .ln()
                    + f64::from(best)
                    - f64::from(scores[target as usize]);
                let argmax = scores.iter().position(|&v| v == best).unwrap();
                nll += loss;
                rows.push(json!({"position":i,"target":target,"nll":loss,"argmax":argmax}));
            }
        }
    }
    if let (Some(f), Some(p)) = (file, path) {
        f.persist_noclobber(p)?;
    }
    let count = rows.len();
    println!(
        "{}",
        json!({"tokens":ids,"vocabulary":model.vocabulary(),"predictions":count,"nll":nll,"perplexity":(nll/count as f64).exp(),"positions":rows,"open_ms":open_ms,"elapsed_ms":ms(begin),"strata":model.storage_stats(),"device":model.device_stats(),"second_device":model.second_stats(),"vulkan":model.vulkan_stats(),"progressive_head":model.progressive_head_stats(),"memory_bytes":memory()})
    );
    Ok(())
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Op {
    Load {
        model: String,
        path: PathBuf,
        #[serde(flatten)]
        hardware: Hardware,
    },
    Unload {
        model: String,
    },
    Start {
        model: String,
        request: String,
        #[serde(default)]
        reserve_tokens: usize,
        prompt: Option<String>,
        ids: Option<Vec<u32>>,
        #[serde(default)]
        defer: bool,
        #[serde(flatten)]
        sampling: Sampling,
    },
    Fork {
        source: String,
        request: String,
        #[serde(default)]
        reserve_tokens: usize,
        #[serde(flatten)]
        sampling: Sampling,
    },
    Ready {
        request: String,
    },
    Decide {
        request: String,
        #[serde(default)]
        fresh: bool,
    },
    Advance {
        request: String,
    },
    /// Apply this turn's legal set to the next draw. Start with defer=true.
    Sample {
        request: String,
        #[serde(default)]
        processors: draconitic::sampling::Processors,
        grammar: Option<Vec<u32>>,
    },
    Verify {
        request: String,
        proposals: Vec<u32>,
        remaining: usize,
    },
    Scores {
        request: String,
        path: PathBuf,
    },
    Park {
        request: String,
        path: PathBuf,
    },
    Resume {
        model: String,
        request: String,
        #[serde(default)]
        reserve_tokens: usize,
        path: PathBuf,
    },
    Close {
        request: String,
    },
    BatchExperts {
        model: String,
        enabled: bool,
    },
    Stats,
}
#[derive(Default)]
struct Server {
    library: Option<PathBuf>,
    models: HashMap<String, Model>,
    // Absolute position floor reserved at start, fork or resume.
    requests: HashMap<String, (String, Request, usize)>,
    limits: PoolLimits,
}
impl Server {
    fn pool(
        &self,
        new: Option<(&str, Claim<'_>)>,
        growth: Option<(&str, usize)>,
        temporary: usize,
    ) -> Result<LoadPool<'_>> {
        let mut bookings = Vec::with_capacity(self.models.len());
        for (name, model) in &self.models {
            let mut claims = Vec::new();
            for (id, (key, r, promise)) in &self.requests {
                if key != name {
                    continue;
                }
                let extra = growth
                    .filter(|(target, _)| id == target)
                    .map_or(0, |(_, n)| n);
                claims.push(Claim {
                    state: Some(r),
                    extent: (*promise).max(r.tokens().len().saturating_add(extra)),
                    idle: false,
                    host_extra: 0,
                });
            }
            if let Some((target, claim)) = new
                && name == target
            {
                claims.push(claim);
            }
            bookings.push((model, model.allocation(&claims, 0)?));
        }
        LoadPool::with_staging(&bookings, self.limits, temporary)
    }
    fn reserve(
        &self,
        new: Option<(&str, Claim<'_>)>,
        growth: Option<(&str, usize)>,
        temporary: usize,
    ) -> Result<()> {
        self.pool(new, growth, temporary)?.try_commit()
    }
    fn admission(
        &self,
        name: &str,
        parent: Option<&Request>,
        extent: usize,
        temporary: usize,
    ) -> Result<LoadPool<'_>> {
        self.pool(
            Some((
                name,
                Claim {
                    state: parent,
                    extent,
                    idle: false,
                    host_extra: 0,
                },
            )),
            None,
            temporary,
        )
    }

    fn grow(&self, id: &str, inputs: usize) -> Result<()> {
        let (key, state, promised) = self.requests.get(id).ok_or("unknown request")?;
        let model = &self.models[key];
        if state.ready().is_some_and(|t| model.is_stop(t)) {
            return Ok(());
        }
        let extra = inputs.min(model.context_limit().saturating_sub(state.tokens().len()));
        if extra > 0 && state.tokens().len() + extra > *promised {
            self.reserve(None, Some((id, extra)), 0)?;
        }
        Ok(())
    }
    fn run(&mut self, op: Op) -> Result<Value> {
        // Verification can discard most of a reserved window at a rejected cut.
        let release = matches!(
            op,
            Op::Close { .. } | Op::Park { .. } | Op::Unload { .. } | Op::Verify { .. }
        );
        let result = self.execute(op);
        if result.is_err() {
            // One interrupted forward pass must not poison unrelated leases.
            self.requests
                .retain(|_, (_, request, _)| request.is_valid());
        }
        if (release || result.is_err()) && !self.models.is_empty() {
            // No committed operation can be undone by a failed refresh.
            // The old, smaller allowances are safe until the next admission.
            let _ = self.reserve(None, None, 0);
        }
        result
    }
    fn execute(&mut self, op: Op) -> Result<Value> {
        match op {
            Op::Load {
                model,
                path,
                hardware,
            } => {
                if self.models.contains_key(&model) {
                    return Err("model already loaded".into());
                }
                let resolved = resolve(&path, self.library.as_deref())?;
                let pool = self.pool(None, None, 0)?;
                let m = hardware.open_in(&resolved, &pool)?;
                let vocab = m.vocabulary();
                self.models.insert(model.clone(), m);
                let reservation = match hardware.plan_positions {
                    Some(n) => self
                        .admission(&model, None, n, 0)
                        .and_then(|p| p.try_commit()),
                    None => self.reserve(None, None, 0),
                };
                if let Err(e) = reservation {
                    self.models.remove(&model);
                    return Err(e);
                }
                Ok(json!({"vocabulary":vocab, "program_key": self.models[&model].key()}))
            }
            Op::Unload { model } => {
                if self.requests.values().any(|(m, _, _)| m == &model) {
                    return Err("park or close this model's live requests first".into());
                }
                self.models.remove(&model).ok_or("unknown model")?;
                Ok(json!({}))
            }
            Op::Start {
                model,
                request,
                reserve_tokens,
                prompt,
                ids,
                defer,
                sampling,
            } => {
                if self.requests.contains_key(&request) {
                    return Err("request already exists".into());
                }
                let m = self.models.get_mut(&model).ok_or("unknown model")?;
                let ids = match (prompt, ids) {
                    (Some(s), None) => m.encode(&s)?,
                    (None, Some(v)) => v,
                    _ => return Err("supply prompt or ids".into()),
                };
                if ids.is_empty() {
                    return Err("empty prompt".into());
                }
                if ids.iter().any(|&id| id as usize >= m.vocabulary()) {
                    return Err("token or context exceeds model limits".into());
                }
                let policy = sampling.policy(m.vocabulary())?;
                let extent = ids.len().saturating_add(reserve_tokens);
                self.admission(&model, None, extent, 0)?.try_commit()?;
                let m = self.models.get_mut(&model).unwrap();
                let mut r = m.request(policy)?;
                m.push(&mut r, &ids)?;
                let token = if defer { None } else { Some(m.decide(&mut r)?) };
                self.requests.insert(request, (model, r, extent));
                Ok(
                    json!({"prompt_ids":ids,"token":token,"stop":token.is_some_and(|t|m.is_stop(t))}),
                )
            }
            Op::Fork {
                source,
                request,
                reserve_tokens,
                sampling,
            } => {
                if self.requests.contains_key(&request) {
                    return Err("request already exists".into());
                }
                let (key, r, _) = self.requests.get(&source).ok_or("unknown source")?;
                let policy = sampling.policy(self.models[key].vocabulary())?;
                let extent = r.tokens().len().saturating_add(reserve_tokens);
                self.admission(key, Some(r), extent, 0)?.try_commit()?;
                let branch = self.models[key].fork(r, policy)?;
                let len = branch.tokens().len();
                self.requests.insert(request, (key.clone(), branch, extent));
                Ok(json!({"position":len}))
            }
            Op::Ready { ref request }
            | Op::Decide { ref request, .. }
            | Op::Advance { ref request } => {
                if matches!(op, Op::Advance { .. }) {
                    self.grow(request, 1)?;
                }
                let (m, r, _) = self.requests.get_mut(request).ok_or("unknown request")?;
                let m = self.models.get_mut(m).ok_or("unknown model")?;
                let token = match op {
                    Op::Ready { .. } => r.ready(),
                    Op::Decide { fresh, .. } => {
                        Some(if fresh { m.fresh(r)? } else { m.decide(r)? })
                    }
                    _ => Some(m.advance(r)?),
                };
                Ok(
                    json!({"token":token,"position":r.tokens().len(),"stop":token.is_some_and(|t|m.is_stop(t))}),
                )
            }
            Op::Sample {
                request,
                processors,
                grammar,
            } => {
                if let Some((key, r, promised)) = self.requests.get(&request)
                    && r.ready().is_some()
                {
                    if r.tokens().len() >= *promised {
                        processors.forced(self.models[key].vocabulary(), grammar.as_deref())?;
                    }
                    self.grow(&request, 1)?;
                }
                let (key, r, _) = self.requests.get_mut(&request).ok_or("unknown request")?;
                let m = self.models.get_mut(key).ok_or("unknown model")?;
                let result = m.sample_next(r, &processors, grammar.as_deref())?;
                Ok(
                    json!({"token":result.token,"stop":m.is_stop(result.token),"position":r.tokens().len(),
                    "logprob":result.logprob,"top_logprobs":result.top_logprobs}),
                )
            }
            Op::Verify {
                request,
                proposals,
                remaining,
            } => {
                let (key, r, _) = self.requests.get(&request).ok_or("unknown request")?;
                let width = self.models[key].verification_width(
                    r,
                    &proposals,
                    remaining,
                    &Default::default(),
                )?;
                self.grow(&request, width)?;
                let (key, r, _) = self.requests.get_mut(&request).unwrap();
                let m = self.models.get_mut(key).ok_or("unknown model")?;
                let ids = m.advance_proposals(r, &proposals, remaining)?;
                Ok(
                    json!({"tokens":ids,"routes":r.route_stats(),"position":r.tokens().len(),"pending":r.ready(),"stop":r.ready().is_some_and(|id|m.is_stop(id))}),
                )
            }
            Op::Scores { request, path } => {
                use sha2::{Digest, Sha256};
                let (model, r, _) = self.requests.get_mut(&request).ok_or("unknown request")?;
                let scores = self.models[model].scores(r)?;
                let data: Vec<u8> = scores.iter().flat_map(|x| x.to_le_bytes()).collect();
                let mut f = writable(&path)?;
                f.write_all(&data)?;
                f.persist_noclobber(&path)?;
                Ok(json!({"lanes":scores.len(),"sha256":format!("{:x}",Sha256::digest(&data))}))
            }
            Op::Park { request, path } => {
                let (key, r, _) = self.requests.get(&request).ok_or("unknown request")?;
                let model = &self.models[key];
                let staging = model.park_staging(r)?;
                self.reserve(None, None, staging)?;
                let mut f = writable(&path)?;
                model.write_snapshot(r, &mut f)?;
                f.as_file().sync_all()?;
                let size = f.as_file().metadata()?.len();
                f.persist_noclobber(&path)?;
                fs::File::open(
                    path.parent()
                        .filter(|s| !s.as_os_str().is_empty())
                        .unwrap_or(Path::new(".")),
                )?
                .sync_all()?;
                self.requests.remove(&request);
                Ok(json!({"checkpoint_bytes":size,"staging_bytes":staging}))
            }
            Op::Resume {
                model,
                request,
                reserve_tokens,
                path,
            } => {
                if self.requests.contains_key(&request) {
                    return Err("request already exists".into());
                }
                let m = self.models.get(&model).ok_or("unknown model")?;
                let mut file = fs::File::open(path)?;
                let meta = file.metadata()?;
                if !meta.is_file() || meta.len() < 104 {
                    return Err("expected a complete request checkpoint file".into());
                }
                let size = usize::try_from(meta.len())?;
                let mut header = [0; 48];
                file.read_exact(&mut header)?;
                let (n, staging) = m.resume_staging(&header, size)?;
                let extent = n.saturating_add(reserve_tokens);
                let admission = self.admission(&model, None, extent, staging)?;
                let r = m.read_snapshot_in(&header, size, file, &admission)?;
                let token = r.ready();
                self.requests.insert(request, (model, r, extent));
                Ok(
                    json!({"token":token,"stop":token.is_some_and(|t|m.is_stop(t)),"staging_bytes":staging}),
                )
            }
            Op::Close { request } => {
                self.requests.remove(&request).ok_or("unknown request")?;
                Ok(json!({}))
            }
            Op::BatchExperts { model, enabled } => {
                if self.models.get(&model).is_some_and(Model::native_hybrid)
                    && self.requests.values().any(|(key, _, _)| key == &model)
                {
                    return Err(
                        "cannot change the expert program while native requests are live".into(),
                    );
                }
                self.models
                    .get_mut(&model)
                    .ok_or("unknown model")?
                    .set_expert_batching(enabled);
                Ok(json!({}))
            }
            Op::Stats => {
                use std::collections::BTreeMap;
                let devices: BTreeMap<_, _> = self
                    .models
                    .iter()
                    .map(|(name, model)| (name, model.device_stats()))
                    .collect();
                let second_devices: BTreeMap<_, _> = self
                    .models
                    .iter()
                    .filter_map(|(name, model)| model.second_stats().map(|stats| (name, stats)))
                    .collect();
                let progressive: BTreeMap<_, _> = self
                    .models
                    .iter()
                    .filter_map(|(name, model)| model.progressive_head_stats().map(|s| (name, s)))
                    .collect();
                let storage: BTreeMap<_, _> = self
                    .models
                    .iter()
                    .filter_map(|(name, model)| model.storage_stats().map(|stats| (name, stats)))
                    .collect();
                let vulkan: BTreeMap<_, _> = self
                    .models
                    .iter()
                    .filter_map(|(name, model)| model.vulkan_stats().map(|stats| (name, stats)))
                    .collect();
                let requests: BTreeMap<_, _> = self
                    .requests
                    .iter()
                    .map(|(name, (_, request, _))| (name, request.device_bytes()))
                    .collect();
                let reserved: BTreeMap<_, _> = self
                    .requests
                    .iter()
                    .map(|(name, (_, r, n))| (name, (*n).max(r.tokens().len())))
                    .collect();
                let routes: BTreeMap<_, _> = self
                    .requests
                    .iter()
                    .filter_map(|(name, (_, r, _))| r.route_stats().map(|stats| (name, stats)))
                    .collect();
                Ok(json!({
                    "pool": self.pool(None, None, 0)?.stats(), "routes": routes, "vulkan": vulkan,
                    "reserved_positions":reserved,
                    "second_devices":second_devices,
                    "memory_bytes": memory(), "models": devices, "strata": storage, "progressive_head": progressive,
                    "requests": requests.len(), "request_device_bytes": requests
                }))
            }
        }
    }
}
fn serve(library: Option<PathBuf>, limits: PoolLimits) -> Result<()> {
    let mut server = Server {
        limits,
        library,
        ..Server::default()
    };
    for line in io::stdin().lock().lines() {
        let line = line?;
        let t = Instant::now();
        let result = serde_json::from_str(&line)
            .map_err(Into::into)
            .and_then(|op| server.run(op));
        let reply = match result {
            Ok(data) => json!({"ok":true,"result":data,"ms":ms(t)}),
            Err(e) => json!({"ok":false,"error":e.to_string()}),
        };
        writeln!(io::stdout(), "{}", reply)?;
        io::stdout().flush()?;
    }
    Ok(())
}
fn library(root: Option<&Path>) -> Result<Library> {
    Library::open(root.ok_or("specify --library DIR or DRACONITIC_LIBRARY")?)
}

fn resolve(path: &Path, root: Option<&Path>) -> Result<PathBuf> {
    match path.to_str().and_then(|s| s.strip_prefix('@')) {
        Some(tag) => library(root)?.resolve(tag),
        None => Ok(path.to_owned()),
    }
}

fn run() -> Result<()> {
    let begin = Instant::now();
    let cli = Cli::parse();
    let lib = cli
        .library
        .or_else(|| std::env::var_os("DRACONITIC_LIBRARY").map(PathBuf::from));
    let root = lib.as_deref();
    match cli.command {
        Command::Serve {
            device_mib,
            host_mib,
            pinned_host_mib,
        } => {
            let host = bytes(host_mib)?.min(draconitic::placement::host_limit()?);
            serve(
                lib,
                PoolLimits {
                    host,
                    pinned_host: bytes(pinned_host_mib)?.min(host),
                    device: bytes(device_mib)?,
                },
            )
        }
        Command::Publish {
            source,
            tag,
            replace,
        } => {
            let digest = library(root)?.publish(&source, &tag, replace)?;
            println!("{}", json!({"tag":tag,"sha256":digest}));
            Ok(())
        }
        Command::Models => {
            println!("{}", serde_json::to_string_pretty(&library(root)?.list()?)?);
            Ok(())
        }
        Command::Resolve { tag } => {
            println!("{}", library(root)?.resolve(&tag)?.display());
            Ok(())
        }
        Command::Plan {
            model,
            positions,
            gpu_mib,
            costs,
        } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&placement_plan(
                    &resolve(&model, root)?,
                    positions,
                    gpu_mib,
                    costs.as_deref(),
                    &LoadPool::default()
                )?)?
            );
            Ok(())
        }
        Command::Http {
            model,
            port,
            host_mib,
            hot_prefixes,
            document_input,
            worker,
            hardware,
        } => {
            // Only the child resolves a tag. Its immutable object stays fixed
            // across every turn until this worker exits.
            let path = if worker {
                resolve(&model, root)?
            } else {
                model
            };
            http::run(
                &path,
                port,
                worker,
                &hardware,
                bytes(host_mib)?,
                hot_prefixes,
                document_input,
            )
        }
        Command::Import {
            source,
            destination,
            no_correction,
            diagonal_only,
            second_moments,
        } => {
            use draconitic::pack::{Correction, import_with};
            let mode = if no_correction {
                Correction::None
            } else if diagonal_only {
                Correction::Diagonal
            } else {
                Correction::Auto
            };
            import_with(&source, &destination, mode, second_moments.as_deref())
        }
        Command::Tokenize { model, text } => {
            println!(
                "{}",
                serde_json::to_string(
                    &Model::open(resolve(&model, root)?, Placement::Cpu)?.encode(&text)?
                )?
            );
            Ok(())
        }
        Command::Generate {
            model,
            prompt,
            tokens,
            json,
            lookup,
            adaptive,
            draft_model,
            draft_ordinal,
            mtp,
            draft_ids,
            hardware,
            sampling,
        } => {
            if draft_ids.is_some() && !mtp && draft_model.is_none() {
                return Err("draft-ids requires --mtp or --draft-model".into());
            }
            if adaptive && !lookup && draft_model.is_none() && !mtp {
                return Err("adaptive needs lookup or a draft model".into());
            }
            let mut model = hardware.open(&resolve(&model, root)?)?;
            let mut controller = if mtp {
                Some(Conditional::with_mtp(&mut model, lookup)?)
            } else if adaptive || draft_model.is_some() {
                let draft = if let Some(path) = draft_model {
                    let placement = if let Some(ordinal) = draft_ordinal {
                        if model.occupies_cuda(ordinal) {
                            return Err("draft ordinal already owns a target stage".into());
                        }
                        Placement::Cuda {
                            ordinal,
                            weight_bytes: bytes(hardware.gpu_mib)?,
                        }
                    } else {
                        Placement::Cpu
                    };
                    Some(Model::open(resolve(&path, root)?, placement)?)
                } else {
                    None
                };
                Some(Conditional::new(&model, lookup, draft)?)
            } else {
                None
            };
            if let (Some(c), Some(file)) = (&mut controller, draft_ids) {
                c.reduce_head(&model, serde_json::from_slice(&fs::read(file)?)?)?;
            }
            generate(
                model,
                prompt,
                tokens,
                json,
                lookup,
                controller,
                sampling,
                begin,
                ms(begin),
            )
        }
        Command::Score {
            model,
            ids,
            text,
            token_file,
            logits,
            batch_size,
            hardware,
        } => {
            let model = hardware.open(&resolve(&model, root)?)?;
            let open = ms(begin);
            let ids = if let Some(s) = text {
                model.encode(&s)?
            } else if let Some(p) = token_file {
                let b = fs::read(p)?;
                if b.len() % 4 != 0 {
                    return Err("expected little-endian u32 token file".into());
                }
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| u32::from_le_bytes(*p))
                    .collect()
            } else {
                ids.unwrap()
                    .split(',')
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>()?
            };
            score(model, ids, logits, batch_size.get(), begin, open)
        }
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("draconitic: {e}");
        std::process::exit(1)
    }
}

#[test]
fn a_weight_ceiling_is_an_explicit_operator_choice() -> Result<()> {
    let default: Hardware = serde_json::from_str("{}")?;
    assert!(default.gpu_mib.is_none());
    assert_eq!(bytes(default.gpu_mib)?, usize::MAX);
    let limited: Hardware = serde_json::from_str(r#"{"gpu_mib":3210}"#)?;
    assert_eq!(bytes(limited.gpu_mib)?, 3210 << 20);
    assert_eq!(bytes(Some(0))?, 0);
    assert!(bytes(Some(usize::MAX)).is_err());
    Ok(())
}
