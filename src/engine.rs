//! The public model and request interface. A model owns its weights and prepared device cache.
mod admission;
mod stream;
use crate::{
    catalog,
    decoder::{Decoder, State},
    device::{Device, DeviceStats},
    ple::ModelIdentity,
    qwen::{Checkpoint, ExpertOrder, ScoreRows, TextModel, TextRequest, TextTokenizer},
    sampling::{Processors, Sample, TopKPolicy},
};
pub use admission::{Allocation, Capacity, Claim, LoadPool, PoolLimits, reserve_pool};
pub(crate) use admission::{CONTROL_PER_POSITION, control_bytes};
use memmap2::Mmap;
use self_cell::self_cell;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokenizers::Tokenizer;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
#[derive(Clone, Copy, Debug)]
pub enum Placement {
    Cpu,
    Cuda { ordinal: usize, weight_bytes: usize },
}
#[derive(Clone, Copy, Debug, Default, clap::ValueEnum, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Program {
    #[default]
    Auto,
    Reference,
    /// Keep whole dense projections on CUDA up to the live limit, with host KV and overflow.
    Offload,
    Native,
    /// Native hybrid with the regular four-input commit policy.
    Stride4,
}
enum Files {
    Qwen4 {
        body: Arc<Mmap>,
        table: Arc<Mmap>,
        identity: ModelIdentity,
    },
    Dense {
        weights: DenseFile,
        config: Vec<u8>,
        tokenizer: Vec<u8>,
        stops: Vec<u32>,
    },
}
enum DenseFile {
    Gguf(Vec<Mmap>, Option<String>),
    Safe(crate::pack::Shards),
    Strata(Box<crate::strata::Store>),
}
pub struct VulkanPlacement {
    pub ordinal: usize,
    pub budget_bytes: usize,
    pub layers: std::ops::Range<usize>,
}
/// Keep the explicit placement API and resolve automatic requests only
/// after the model directory is validated and its actual bank sizes are known.
pub enum VulkanRequest {
    Manual(Option<VulkanPlacement>),
    Amd,
}

impl From<Option<VulkanPlacement>> for VulkanRequest {
    fn from(placement: Option<VulkanPlacement>) -> Self {
        Self::Manual(placement)
    }
}

struct Resources {
    portable: Option<(crate::vulkan::Experts, std::ops::Range<usize>)>,
    files: Files,
    device: Option<Device>,
    second: Option<(usize, Device)>,
}
enum Prepared<'a> {
    Qwen4 {
        model: Box<TextModel<'a>>,
        tokenizer: TextTokenizer<'a>,
    },
    Dense {
        model: Box<Decoder<'a>>,
        tokenizer: LocalTokenizer<'a>,
    },
}
struct LocalTokenizer<'a> {
    source: &'a [u8],
    prepared: std::cell::OnceCell<Tokenizer>,
}
impl LocalTokenizer<'_> {
    fn get(&self) -> Result<&Tokenizer> {
        if let Some(t) = self.prepared.get() {
            return Ok(t);
        }
        let t = Tokenizer::from_bytes(self.source)?;
        Ok(self.prepared.get_or_init(|| t))
    }
}
self_cell! {struct Admitted {owner: Resources, #[covariant] dependent: Prepared,}}
pub struct Model {
    inner: Admitted,
    host_working_set: usize,
    key: [u8; 32],
    expert_order: ExpertOrder,
}
pub(crate) enum Numerical {
    // Dense requests and cached page handles never carry a hybrid journal.
    Qwen4(Box<TextRequest>),
    Dense(State),
}
pub struct Request {
    pub(crate) key: [u8; 32],
    pub(crate) tokens: Vec<u32>,
    pub(crate) policy: TopKPolicy,
    pub(crate) pending: Option<u32>,
    pub(crate) state: Numerical,
    // A failed device operation can leave a partial numerical step. No partial state is reusable.
    valid: bool,
}
impl Request {
    /// Limit a verification window, including its pending anchor, to the
    /// inputs that serial decoding would process before the next journal fold.
    pub fn verification_inputs(&self, requested: usize) -> usize {
        match &self.state {
            Numerical::Qwen4(state) => state.automatic_inputs(requested),
            Numerical::Dense(_) => requested,
        }
    }

    pub(crate) fn automatic_proposals(&self, requested: usize) -> usize {
        self.verification_inputs(requested + 1).saturating_sub(1)
    }

    /// A failed numerical update must be retired before the next admission.
    /// Input validation failures leave the original state usable.
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    fn forget_choice(&mut self) {
        self.pending = None;
        if let Numerical::Qwen4(s) = &mut self.state {
            s.forget_choice();
        }
    }

    /// Mark the prompt boundary before consuming a previously published ID.
    /// Idempotent when a restored hybrid already recorded this transition.
    pub fn begin_generation(&mut self) {
        if let Numerical::Qwen4(s) = &mut self.state {
            s.begin_decode();
        }
    }
    /// Override MTP residual capture for this request. Disabling also releases
    /// any inherited private proposer history; enabling waits for a real advance.
    /// Other requests and the model's loaded proposer are unaffected.
    pub fn set_mtp_capture(&mut self, enabled: bool) {
        if let Numerical::Qwen4(s) = &mut self.state {
            s.set_mtp_capture(enabled);
        }
    }
    pub fn route_stats(&self) -> Option<crate::qwen::RouteStats> {
        match &self.state {
            Numerical::Qwen4(s) => s.route_stats(),
            Numerical::Dense(_) => None,
        }
    }
    pub fn ready(&self) -> Option<u32> {
        self.pending
    }
    pub fn device_bytes(&self) -> usize {
        match &self.state {
            Numerical::Qwen4(s) => s.device_bytes(),
            Numerical::Dense(s) => match &s.past {
                crate::decoder::History::Cuda(parts) => parts.iter().map(|p| p.allocated()).sum(),
                crate::decoder::History::Host(_) => 0,
            },
        }
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn policy(&self) -> TopKPolicy {
        self.policy
    }
}

pub(crate) fn shard(path: &Path) -> Result<Option<PathBuf>> {
    if path.is_file() {
        return Ok(Some(path.to_owned()));
    }
    let mut candidates = Vec::new();
    for f in fs::read_dir(path)? {
        let f = f?;
        if f.file_name()
            .to_string_lossy()
            .ends_with("-00001-of-00002.gguf")
        {
            candidates.push(f.path())
        }
    }
    if candidates.len() > 1 {
        return Err("multiple GGUF sets in directory, supply the first shard".into());
    }
    Ok(candidates.pop())
}
pub(crate) fn companion(body: &Path) -> Option<PathBuf> {
    let name = body
        .file_name()?
        .to_str()?
        .strip_suffix("-00001-of-00002.gguf")?;
    if crate::gguf::architecture(body).is_some_and(|arch| !arch.starts_with("qwen4")) {
        return None;
    }
    let numbered = body.with_file_name(format!("{name}-00002-of-00002.gguf"));
    if numbered.symlink_metadata().is_ok() {
        return Some(numbered);
    }
    // Some publishers distribute the lexical table separately. Never
    // guess between tables or borrow a file from another release folder.
    let mut table = None;
    for entry in fs::read_dir(body.parent()?).ok()? {
        let entry = entry.ok()?;
        let file = entry.file_name();
        let Some(stem) = file
            .to_str()
            .and_then(|s| s.strip_suffix("-engram-BF16.gguf_file"))
        else {
            continue;
        };
        if name
            .strip_prefix(stem)
            .is_some_and(|s| s.is_empty() || s.starts_with('-'))
            && entry.file_type().ok()?.is_file()
        {
            if table.is_some() {
                return Some(numbered);
            }
            table = Some(entry.path());
        }
    }
    Some(table.unwrap_or(numbered))
}
pub(crate) fn stops(config: &[u8], dir: &Path) -> Result<Vec<u32>> {
    let mut json: serde_json::Value = serde_json::from_slice(config)?;
    match fs::read(dir.join("generation_config.json")) {
        Ok(bytes) => {
            let g: serde_json::Value = serde_json::from_slice(&bytes)?;
            if g.get("eos_token_id").is_some() {
                json = g
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    let eos = &json["eos_token_id"];
    let values = eos
        .as_array()
        .map_or_else(|| vec![eos], |a| a.iter().collect());
    values
        .into_iter()
        .map(|v| Ok(u32::try_from(v.as_u64().ok_or("invalid stop id")?)?))
        .collect()
}
impl Model {
    pub fn open(path: impl AsRef<Path>, placement: Placement) -> Result<Self> {
        Self::open_prefix(path, placement, None)
    }
    pub fn open_prefix(
        path: impl AsRef<Path>,
        placement: Placement,
        prefix: Option<crate::strata::PrefixOptions>,
    ) -> Result<Self> {
        Self::open_plan(path.as_ref(), placement, prefix, None)
    }
    /// Secondary CUDA ordinal and first layer in its stage (zero based).
    pub fn open_plan(
        path: &Path,
        placement: Placement,
        prefix: Option<crate::strata::PrefixOptions>,
        split: Option<(usize, usize)>,
    ) -> Result<Self> {
        Self::open_program(path, placement, prefix, split, Program::Auto)
    }
    pub fn open_program(
        path: &Path,
        placement: Placement,
        prefix: Option<crate::strata::PrefixOptions>,
        split: Option<(usize, usize)>,
        program: Program,
    ) -> Result<Self> {
        Self::open_placed(path, placement, prefix, split, program, None)
    }
    pub fn open_placed(
        path: &Path,
        placement: Placement,
        prefix: Option<crate::strata::PrefixOptions>,
        split: Option<(usize, usize)>,
        program: Program,
        vulkan: Option<VulkanPlacement>,
    ) -> Result<Self> {
        Self::open_in(
            path,
            placement,
            prefix,
            split,
            program,
            vulkan,
            &LoadPool::default(),
        )
    }
    pub fn open_in(
        path: &Path,
        placement: Placement,
        prefix: Option<crate::strata::PrefixOptions>,
        split: Option<(usize, usize)>,
        program: Program,
        vulkan: Option<VulkanPlacement>,
        pool: &LoadPool<'_>,
    ) -> Result<Self> {
        Self::open_configured(path, placement, prefix, split, program, vulkan, None, pool)
    }
    /// Admit optional projections and Vulkan buffers as part of the same load.
    #[allow(clippy::too_many_arguments)]
    pub fn open_configured(
        path: &Path,
        placement: Placement,
        prefix: Option<crate::strata::PrefixOptions>,
        split: Option<(usize, usize)>,
        program: Program,
        vulkan: impl Into<VulkanRequest>,
        progressive_positions: Option<usize>,
        pool: &LoadPool<'_>,
    ) -> Result<Self> {
        let mut hash = Sha256::new();
        hash.update(b"draconitic/text-state/v1");
        let files = if let Some(body) = shard(path)? {
            if prefix.is_some() {
                return Err("Strata requires a dense architecture configuration directory".into());
            }
            if let Some(table) = companion(&body) {
                let (body, b) = pool.hybrid_weights(&body)?;
                let (table, t) = pool.hybrid_weights(&table)?;
                hash.update(b);
                hash.update(t);
                Files::Qwen4 {
                    body,
                    table,
                    identity: ModelIdentity {
                        body_sha256: b,
                        table_sha256: t,
                    },
                }
            } else {
                // Content-addressed stores need not preserve a filename extension.
                let gguf = crate::gguf::open(&body)?;
                hash.update(gguf.digest);
                Files::Dense {
                    weights: DenseFile::Gguf(gguf.weights, gguf.template),
                    config: gguf.config,
                    tokenizer: gguf.tokenizer,
                    stops: gguf.stops,
                }
            }
        } else {
            let (weights, w) = if let Some(opts) = prefix {
                if crate::pack::requires_ordered_cpu(path)? {
                    return Err("a Strata prefix cannot replace the Talon program".into());
                }
                let Placement::Cuda { ordinal, .. } = placement else {
                    return Err("Strata execution requires CUDA placement".into());
                };
                let p = opts.file.clone();
                let (file, w) = catalog::identified_file(&p)?;
                hash.update(b"strata-v3");
                hash.update((opts.depth as u64).to_le_bytes());
                for (name, depth) in &opts.tensor_depth {
                    hash.update((name.len() as u64).to_le_bytes());
                    hash.update(name.as_bytes());
                    hash.update((*depth as u64).to_le_bytes());
                }
                (
                    DenseFile::Strata(Box::new(crate::strata::Store::open(file, opts, ordinal)?)),
                    w,
                )
            } else {
                let (m, w) = crate::pack::Shards::open(path)?;
                if m.talon() {
                    if !matches!(placement, Placement::Cpu)
                        || !matches!(program, Program::Auto | Program::Reference)
                    {
                        return Err("Talon release requires the ordered CPU program".into());
                    }
                    hash.update(b"/talon-smollm2-ordered-cpu-v1/");
                }
                (DenseFile::Safe(m), w)
            };
            let config = fs::read(path.join("config.json"))?;
            let tokenizer = fs::read(path.join("tokenizer.json"))?;
            let stops = stops(&config, path)?;
            hash.update(w);
            hash.update(Sha256::digest(&config));
            hash.update(Sha256::digest(&tokenizer));
            for &id in &stops {
                hash.update(id.to_le_bytes())
            }
            Files::Dense {
                weights,
                config,
                tokenizer,
                stops,
            }
        };
        let hybrid = matches!(&files, Files::Qwen4 { .. });
        let gguf = matches!(
            &files,
            Files::Dense {
                weights: DenseFile::Gguf(..),
                ..
            }
        );
        let vulkan = vulkan.into();
        let has_vulkan = !matches!(vulkan, VulkanRequest::Manual(None));
        let delta = match (hybrid, program) {
            (true, Program::Auto) if has_vulkan => crate::delta::DeltaProgram::Native11,
            (true, Program::Native) => crate::delta::DeltaProgram::Native11,
            (true, Program::Stride4) => crate::delta::DeltaProgram::Native24,
            (false, Program::Stride4) => return Err("stride4 requires the hybrid model".into()),
            _ => crate::delta::DeltaProgram::Legacy,
        };
        let native_hybrid = delta != crate::delta::DeltaProgram::Legacy;
        let single_stream = native_hybrid
            && std::env::var_os("DRACONITIC_SINGLE_STREAM").as_deref()
                == Some(std::ffi::OsStr::new("1"));
        if progressive_positions.is_some() && !hybrid {
            return Err("progressive_head requires a native Qwen4 CPU output matrix".into());
        }
        let packed = matches!(&files,Files::Dense{weights:DenseFile::Safe(w),..} if w.packed());
        let mut offload_host = None;
        if program == Program::Offload
            && (packed
                || hybrid
                || split.is_some()
                || matches!(
                    &files,
                    Files::Dense {
                        weights: DenseFile::Strata(_),
                        ..
                    }
                )
                || !matches!(placement, Placement::Cuda { .. }))
        {
            return Err("offload requires a dense BF16 or GGUF model on one CUDA device".into());
        }
        let mut second = if let Some((peer, at)) = split {
            let Placement::Cuda {
                ordinal,
                weight_bytes,
            } = placement
            else {
                return Err("two CUDA devices required".into());
            };
            if !(packed || gguf || hybrid) || ordinal == peer {
                return Err(
                    "split requires a GGUF model or compact pack and distinct CUDA devices".into(),
                );
            }
            Some((at, Device::create(peer, weight_bytes, single_stream)?))
        } else {
            None
        };
        let mut device = match placement {
            Placement::Cpu => None,
            Placement::Cuda {
                ordinal,
                weight_bytes,
            } => Some(Device::create(ordinal, weight_bytes, single_stream)?),
        };
        if let (Some(primary), Some((_, peer))) = (&device, &second)
            && primary.uuid()? == peer.uuid()?
        {
            return Err("split stages alias the same physical CUDA heap".into());
        }
        let pool_index = native_hybrid && device.is_some() && crate::device::pool::enabled();
        let delta_tiles = native_hybrid
            && device.is_some()
            && std::env::var_os("DRACONITIC_DELTA_TILES").as_deref()
                == Some(std::ffi::OsStr::new("1"));
        let device_mixer = native_hybrid
            && device.is_some()
            && std::env::var_os("DRACONITIC_DEVICE_MIX").as_deref()
                == Some(std::ffi::OsStr::new("1"));
        let q8_tiles = native_hybrid
            && device.is_some()
            && std::env::var_os("DRACONITIC_Q8_TILES").as_deref()
                == Some(std::ffi::OsStr::new("1"));
        if let Placement::Cuda { weight_bytes, .. } = placement {
            for gpu in device.iter_mut().chain(second.iter_mut().map(|(_, d)| d)) {
                pool.configure(gpu, weight_bytes)?;
                if native_hybrid {
                    // The executor pins a logical eligibility bound. Resolve
                    // automatic placement against the observed device.
                    gpu.pin_native_experts(if weight_bytes == usize::MAX {
                        gpu.hybrid_limits().1
                    } else {
                        weight_bytes
                    });
                    if delta_tiles {
                        gpu.enable_delta_tiles()?;
                    }
                    if pool_index {
                        gpu.enable_pool_index()?;
                    }
                    if device_mixer {
                        gpu.enable_mixer()?;
                    }
                    if q8_tiles {
                        gpu.enable_q8_tiles()?;
                    }
                }
            }
        }
        if native_hybrid || packed || gguf || second.is_some() {
            // Keep legacy exact profiles compatible. Native plans additionally
            // bind the numerical implementation and physical stage boundary.
            if native_hybrid {
                hash.update(
                    b"/qwen4-native-v2/triangular64/qsa-i8-f16-per64/online64/full-philox/",
                );
                hash.update([if program == Program::Stride4 { 24 } else { 11 }]);
                hash.update(Sha256::digest(include_bytes!(
                    "../kernels/delta_native.ptx"
                )));
                hash.update(Sha256::digest(include_bytes!("../kernels/indexed.ptx")));
                hash.update(Sha256::digest(include_bytes!("../kernels/projection.ptx")));
                if delta_tiles {
                    hash.update(b"/ordered-delta-tiles-v1/");
                    hash.update(Sha256::digest(crate::device::delta::PANEL_IMAGE.as_bytes()));
                }
                if pool_index {
                    hash.update(b"/qsa-sealed-index-v1/");
                    hash.update(Sha256::digest(crate::device::pool::IMAGE.as_bytes()));
                }
                if device_mixer {
                    hash.update(b"/q8-mixer-f32-v1/");
                    hash.update(Sha256::digest(crate::device::mixer::IMAGE.as_bytes()));
                }
                if q8_tiles {
                    hash.update(b"/q8-ordered-tiles-v1/");
                    hash.update(Sha256::digest(crate::device::Q8_IMAGE.as_bytes()));
                }
            } else if gguf && program == Program::Native {
                hash.update(b"/qwen3-gguf-resident-v1/bf16-kv/bf16-edges/fp32-residual/gguf-head/");
                hash.update(Sha256::digest(include_bytes!("../kernels/projection.ptx")));
                hash.update(Sha256::digest(include_bytes!("../kernels/gguf_gate.ptx")));
            } else if packed {
                hash.update(b"/native-row-v1/bf16-kv/fp32-residual/packed-head/");
            } else {
                hash.update(b"/qwen4-split-v1/");
            }
            if let Placement::Cuda { weight_bytes, .. } = placement {
                if native_hybrid {
                    hash.update(b"/pinned-experts-v1/");
                }
                hash.update(weight_bytes.to_le_bytes());
                hash.update(device.as_ref().unwrap().uuid()?);
                if let Some((at, d)) = &second {
                    hash.update(at.to_le_bytes());
                    hash.update(d.uuid()?);
                }
            } else {
                hash.update(b"rust-cpu");
            }
        }
        let portable = if has_vulkan {
            let Files::Qwen4 { body, .. } = &files else {
                return Err("Vulkan routed experts require Qwen4".into());
            };
            let sizes = crate::vulkan::layer_sizes(body)?;
            let planned = match vulkan {
                // A machine may have no AMD board, or a busy board may lack
                // a full layer's headroom. Decide before binding any kernels.
                VulkanRequest::Amd => match crate::vulkan::amd_placement(&sizes) {
                    Ok((placement, uuid)) => Some((placement, Some(uuid))),
                    Err(reason) => {
                        eprintln!("Draconitic AMD experts unavailable: {reason}");
                        None
                    }
                },
                VulkanRequest::Manual(config) => config.map(|p| (p, None)),
            };
            if let Some((config, expected)) = planned {
                if !native_hybrid || config.layers.is_empty() || config.layers.end > 40 {
                    return Err("Vulkan experts require a native Qwen4 plan and a nonempty layer range within 0..40".into());
                }
                let occupied = device
                    .iter()
                    .chain(second.iter().map(|(_, d)| d))
                    .map(Device::uuid)
                    .collect::<std::io::Result<Vec<_>>>()?;
                let gpu = crate::vulkan::Experts::plan_distinct(
                    config.ordinal,
                    config.budget_bytes,
                    &occupied,
                    &sizes[config.layers.clone()],
                    expected,
                )?;
                hash.update(b"/vulkan-experts/");
                hash.update(gpu.identity());
                hash.update(config.layers.start.to_le_bytes());
                hash.update(config.layers.end.to_le_bytes());
                Some((gpu, config.layers))
            } else {
                None
            }
        } else {
            None
        };
        let inner = Admitted::try_new(
            Resources {
                portable,
                files,
                device,
                second,
            },
            |r| -> Result<Prepared<'_>> {
                Ok(match &r.files {
                    Files::Qwen4 {
                        body,
                        table,
                        identity,
                    } => Prepared::Qwen4 {
                        model: Box::new(TextModel::open_on(
                            body,
                            table,
                            *identity,
                            128,
                            r.device.as_ref(),
                            r.second.as_ref().map(|(at, d)| (*at, d)),
                            delta,
                            r.portable.as_ref().map(|(d, l)| (d, l.clone())),
                        )?),
                        tokenizer: TextTokenizer::open(body)?,
                    },
                    Files::Dense {
                        weights,
                        config,
                        tokenizer,
                        ..
                    } => Prepared::Dense {
                        model: {
                            let mut decoder = Decoder::load(
                                config,
                                match weights {
                                    DenseFile::Safe(w) if w.talon() => {
                                        crate::decoder::Source::Talon(w.tensors()?)
                                    }
                                    DenseFile::Safe(w) => crate::decoder::Source::Safe(
                                        w.tensors()?,
                                        w.packed(),
                                        r.device.as_ref(),
                                    ),
                                    DenseFile::Gguf(bytes, _) => crate::decoder::Source::Gguf(
                                        crate::weights::Weights::open_set(bytes)?
                                            .on_device(r.device.as_ref()),
                                    ),
                                    DenseFile::Strata(s) => {
                                        let d = r.device.as_ref().ok_or("missing device")?;
                                        crate::decoder::Source::Strata(s, d)
                                    }
                                },
                            )?;
                            if decoder.cfg.offload_only() && program != Program::Offload {
                                return Err(format!(
                                    "{} requires --program offload on CUDA",
                                    decoder.cfg.model_type
                                )
                                .into());
                            }
                            if let Some((at, peer)) = &r.second {
                                decoder.split(*at, peer)?;
                            }
                            if program == Program::Offload {
                                let (budget, host) = decoder.offload(
                                    r.device.as_ref().ok_or("offload needs CUDA")?,
                                    pool,
                                )?;
                                offload_host = Some(host);
                                hash.update(b"/reference-offload-v1/");
                                hash.update(budget.to_le_bytes());
                                hash.update(Sha256::digest(include_bytes!(
                                    "../kernels/projection.ptx"
                                )));
                            } else if program != Program::Reference {
                                decoder.prepare_cuda(
                                    program == Program::Native,
                                    pool,
                                    tokenizer.len(),
                                )?;
                            }
                            if matches!(weights, DenseFile::Strata(_)) {
                                decoder.start_strata(pool)?;
                            }
                            if !decoder.stages.is_empty() {
                                hash.update(b"/resident-cuda-v1/rms128/online64/");
                                hash.update(Sha256::digest(include_bytes!("../kernels/dense.ptx")));
                                if packed {
                                    hash.update(Sha256::digest(include_bytes!(
                                        "../kernels/packed.ptx"
                                    )));
                                }
                            }
                            Box::new(decoder)
                        },
                        tokenizer: LocalTokenizer {
                            source: tokenizer,
                            prepared: std::cell::OnceCell::new(),
                        },
                    },
                })
            },
        )?;
        let host_working_set = match inner.borrow_dependent() {
            Prepared::Qwen4 { model, .. } => model.host_working_set + model.state_budget(1),
            Prepared::Dense { model, tokenizer } if model.adapter_bytes() > 0 => {
                let t = tokenizer.get()?;
                if t.get_vocab_size(true) != model.cfg.vocab_size
                    || t.get_vocab(true)
                        .values()
                        .any(|&id| id as usize >= model.cfg.vocab_size)
                    || !matches!(&inner.borrow_owner().files, Files::Dense {stops, ..} if stops == &[0])
                {
                    return Err("invalid Talon tokenizer or stop IDs".into());
                }
                // Count the tied table once and both FP32 factors.
                crate::placement::dense_working_set(model, tokenizer.source.len(), false)
            }
            Prepared::Dense { model, tokenizer }
                if (packed || gguf)
                    && (inner.borrow_owner().device.is_none() || !model.stages.is_empty()) =>
            {
                crate::placement::dense_working_set(
                    model,
                    tokenizer.source.len(),
                    !model.stages.is_empty(),
                )
            }
            Prepared::Dense { model, tokenizer } if offload_host.is_some() => {
                model.reference_workspace().0
                    + tokenizer.source.len()
                    + offload_host.unwrap()
                    + (128 << 20)
            }
            // Unplanned reference executors stream projections from the map.
            Prepared::Dense { model, .. } => model.reference_workspace().0,
        };
        let mut candidate = Self {
            inner,
            host_working_set,
            key: hash.finalize().into(),
            expert_order: ExpertOrder::Batched,
        };
        if let Some(positions) = progressive_positions {
            candidate.enable_progressive_head_in(positions, pool)?;
        } else if candidate.inner.borrow_owner().portable.is_some() {
            pool.check_candidate(&candidate, candidate.allocation(&[], 0)?)?;
        }
        if let Some((gpu, _)) = &candidate.inner.borrow_owner().portable {
            gpu.prepare(pool)?;
        }
        Ok(candidate)
    }
    pub fn set_expert_batching(&mut self, enabled: bool) {
        self.expert_order = if enabled {
            ExpertOrder::Batched
        } else {
            ExpertOrder::Grouped
        };
    }
    pub fn key(&self) -> [u8; 32] {
        if self.native_hybrid() && self.expert_order == ExpertOrder::Grouped {
            Sha256::new()
                .chain_update(self.key)
                .chain_update(b"/grouped-experts/")
                .finalize()
                .into()
        } else {
            self.key
        }
    }
    pub fn native_hybrid(&self) -> bool {
        matches!(self.inner.borrow_dependent(),Prepared::Qwen4{model,..} if model.native())
    }
    /// Reserve the screen alongside one complete request before touching
    /// the mapped head. Subsequent admissions see the reduced host heap.
    pub fn enable_progressive_head(&mut self, positions: usize) -> Result<()> {
        self.enable_progressive_head_in(positions, &LoadPool::default())
    }

    pub fn enable_progressive_head_in(
        &mut self,
        positions: usize,
        pool: &LoadPool<'_>,
    ) -> Result<()> {
        if self.progressive_head_stats().is_some() {
            return self.check_extent(positions);
        }
        let bytes = match self.inner.borrow_dependent() {
            Prepared::Qwen4 { model, .. } => model.progressive_head_bytes()?,
            _ => return Err("progressive_head requires a native Qwen4 CPU output matrix".into()),
        };
        let usage = self.allocation(
            &[Claim {
                state: None,
                extent: positions,
                idle: false,
                host_extra: bytes,
            }],
            0,
        )?;
        pool.check_candidate(self, usage)?;
        self.check_extent_with_host(positions, bytes)?;
        self.inner.with_dependent_mut(|_, prepared| -> Result<()> {
            let Prepared::Qwen4 { model, .. } = prepared else {
                unreachable!()
            };
            model.enable_progressive_head()?;
            Ok(())
        })
    }
    pub fn progressive_head_stats(&self) -> Option<crate::qwen::ProgressiveHeadStats> {
        match self.inner.borrow_dependent() {
            Prepared::Qwen4 { model, .. } => model.progressive_head_stats(),
            _ => None,
        }
    }
    pub(crate) fn enable_mtp(&mut self) -> Result<()> {
        self.inner
            .with_dependent_mut(|owner, prepared| match (&owner.files, prepared) {
                (Files::Qwen4 { body, .. }, Prepared::Qwen4 { model, .. }) if model.native() => {
                    Ok(model.enable_mtp(body)?)
                }
                _ => Err("MTP needs a native Qwen4 target and block 40 weights".into()),
            })
    }

    pub(crate) fn mtp(
        &self,
        r: &mut Request,
        anchor: u32,
        depth: usize,
        ids: Option<&[u32]>,
        sampling: Option<crate::sampling::processed::DraftSampling<'_>>,
    ) -> Result<Vec<u32>> {
        self.check(r)?;
        match (self.inner.borrow_dependent(), &mut r.state) {
            (Prepared::Qwen4 { model, tokenizer }, Numerical::Qwen4(state))
                if r.pending == Some(anchor) =>
            {
                Ok(model.propose_mtp(
                    state,
                    anchor,
                    depth,
                    r.policy,
                    self.expert_order,
                    ids,
                    sampling,
                    |id| tokenizer.is_stop(id),
                )?)
            }
            _ => Err("MTP needs a pending hybrid input".into()),
        }
    }

    pub(crate) fn draft_select(&self, r: &Request, ids: &[u32]) -> Result<u32> {
        self.check(r)?;
        match (self.inner.borrow_dependent(), &r.state) {
            (Prepared::Dense { model, .. }, Numerical::Dense(state)) => {
                model.draft_select(state, r.policy, ids)
            }
            _ => Err("expected a dense independent draft".into()),
        }
    }

    pub fn occupies_cuda(&self, ordinal: usize) -> bool {
        let owner = self.inner.borrow_owner();
        owner
            .device
            .iter()
            .chain(owner.second.iter().map(|(_, d)| d))
            .any(|d| d.context().ordinal() == ordinal)
    }
    pub fn chat_family(&self) -> &str {
        match self.inner.borrow_dependent() {
            Prepared::Qwen4 { .. } => "qwen4",
            // The 27B checkpoint shares qwen35 tensors, but its template
            // validates a different set of reasoning effort strings.
            Prepared::Dense { model, .. }
                if model.cfg.model_type == "qwen35" && model.cfg.hidden_size == 5120 =>
            {
                "qwen38"
            }
            Prepared::Dense { model, .. } if model.cfg.offload_only() => &model.cfg.model_type,
            Prepared::Dense { .. } => "qwen3",
        }
    }
    pub fn reasoning_levels(&self) -> &'static [&'static str] {
        match self.chat_family() {
            "qwen38" => &["off", "low", "medium", "xhigh"],
            "nemochonk" => &["low", "high", "max"],
            "muse-glimmer" => &["low", "medium", "high", "xhigh"],
            "inkling2_loop" => &["off", "minimal", "low", "medium", "high", "xhigh"],
            "qwen4" => &["off", "low", "high", "xhigh"],
            _ => &["off", "high"],
        }
    }

    pub fn is_hybrid(&self) -> bool {
        matches!(self.inner.borrow_dependent(), Prepared::Qwen4 { .. })
    }
    pub fn marker_id(&self, marker: &str) -> Result<Option<u32>> {
        Ok(match self.inner.borrow_dependent() {
            Prepared::Qwen4 { tokenizer, .. } => tokenizer.special_id(marker),
            Prepared::Dense { tokenizer, .. } => tokenizer.get()?.token_to_id(marker),
        })
    }
    /// Keep Qwen3 message text separate from template-authored control IDs.
    pub fn encode_dense_chat(
        &self,
        template: &str,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        enabled: bool,
    ) -> Result<Vec<u32>> {
        self.encode_text_chat(
            template,
            messages,
            tools,
            if !enabled {
                "off"
            } else if self.chat_family() == "qwen38" {
                "medium"
            } else {
                "high"
            },
        )
    }
    pub fn encode_text_chat(
        &self,
        template: &str,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        effort: &str,
    ) -> Result<Vec<u32>> {
        let Prepared::Dense { tokenizer, .. } = self.inner.borrow_dependent() else {
            return Err("expected a dense chat model".into());
        };
        Ok(crate::qwen::dense_chat(
            tokenizer.get()?,
            template,
            messages,
            tools,
            effort != "off",
            self.chat_family(),
            effort,
        )?)
    }
    pub fn encode_hybrid_chat(
        &self,
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        effort: &str,
    ) -> Result<Vec<u32>> {
        let Prepared::Qwen4 { tokenizer, .. } = self.inner.borrow_dependent() else {
            return Err("expected a hybrid chat model".into());
        };
        Ok(tokenizer.encode_chat(messages, tools, effort)?)
    }
    pub fn embedded_template(&self) -> Option<&str> {
        if let Prepared::Qwen4 { tokenizer, .. } = self.inner.borrow_dependent() {
            return tokenizer.template();
        }
        match &self.inner.borrow_owner().files {
            Files::Dense {
                weights: DenseFile::Gguf(_, t),
                ..
            } => t.as_deref(),
            _ => None,
        }
    }
    pub fn tokenizer_digest(&self) -> Option<[u8; 32]> {
        match &self.inner.borrow_owner().files {
            Files::Dense { tokenizer, .. } => Some(Sha256::digest(tokenizer).into()),
            Files::Qwen4 { .. } => None,
        }
    }
    pub fn vulkan_stats(&self) -> Option<crate::vulkan::VulkanStats> {
        self.inner
            .borrow_owner()
            .portable
            .as_ref()
            .map(|(v, _)| v.stats())
    }
    pub fn device_stats(&self) -> Option<DeviceStats> {
        self.inner.borrow_owner().device.as_ref().map(Device::stats)
    }
    pub fn second_stats(&self) -> Option<DeviceStats> {
        self.inner
            .borrow_owner()
            .second
            .as_ref()
            .map(|(_, d)| d.stats())
    }
    pub fn storage_stats(&self) -> Option<crate::strata::StorageStats> {
        if let Files::Dense {
            weights: DenseFile::Strata(s),
            ..
        } = &self.inner.borrow_owner().files
        {
            Some(s.stats())
        } else {
            None
        }
    }
    /// Upper estimate for the persistent sequence buffers used by the HTTP
    /// worker. The device weight caches and transient projection work are separate.
    pub fn state_budget(&self, positions: usize) -> usize {
        match self.inner.borrow_dependent() {
            Prepared::Dense { model, .. } => {
                if model.cfg.offload_only() {
                    let rows = positions.saturating_add(8);
                    return (0..model.cfg.num_hidden_layers).fold(0usize, |total, i| {
                        let (k, v) = model.cfg.state_widths(i, rows);
                        total.saturating_add(k.saturating_add(v).saturating_mul(8))
                    });
                }
                let per_row = model.cfg.num_hidden_layers * model.cfg.kv_width() * 4;
                let rows = if model.uses_bf16_kv() {
                    positions.saturating_add(15) / 16 * 16
                } else {
                    positions.saturating_mul(4)
                };
                // The extra page covers a copied private tail.
                rows.saturating_add(16).saturating_mul(per_row)
            }
            Prepared::Qwen4 { model, .. } => model.state_budget(positions),
        }
    }
    pub fn context_limit(&self) -> usize {
        match self.inner.borrow_dependent() {
            Prepared::Qwen4 { .. } => 1_048_576,
            Prepared::Dense { model, .. } => model.cfg.max_position_embeddings,
        }
    }
    pub fn uses_bf16_kv(&self) -> bool {
        matches!(self.inner.borrow_dependent(),Prepared::Dense{model,..} if model.uses_bf16_kv())
    }
    pub(crate) fn is_talon(&self) -> bool {
        matches!(&self.inner.borrow_owner().files,Files::Dense{weights: DenseFile::Safe(w), ..} if w.talon())
    }
    pub fn is_compact(&self) -> bool {
        matches!(self.inner.borrow_dependent(),Prepared::Dense{model,..} if model.packed)
    }
    pub fn vocabulary(&self) -> usize {
        match self.inner.borrow_dependent() {
            Prepared::Qwen4 { model, .. } => model.vocabulary(),
            Prepared::Dense { model, .. } => model.cfg.vocab_size,
        }
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(match self.inner.borrow_dependent() {
            Prepared::Qwen4 { tokenizer, .. } => tokenizer.encode_literal(text)?,
            Prepared::Dense { tokenizer, .. } => {
                tokenizer.get()?.encode(text, false)?.get_ids().to_vec()
            }
        })
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(match self.inner.borrow_dependent() {
            Prepared::Qwen4 { tokenizer, .. } => {
                String::from_utf8_lossy(&tokenizer.decode(ids)?).into_owned()
            }
            Prepared::Dense { tokenizer, .. } => tokenizer.get()?.decode(ids, false)?,
        })
    }
    /// Preserve a UTF-8 sequence split across multiple byte-level tokens.
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        match self.inner.borrow_dependent() {
            Prepared::Qwen4 { tokenizer, .. } => Ok(tokenizer.decode(&[id])?),
            Prepared::Dense { tokenizer, .. } => {
                let t = tokenizer.get()?;
                let piece = t.id_to_token(id).ok_or("ID has no tokenizer entry")?;
                if self.chat_family() == "gemma4"
                    && let Some(hex) = piece.strip_prefix("<0x").and_then(|v| v.strip_suffix('>'))
                    && hex.len() == 2
                    && let Ok(b) = u8::from_str_radix(hex, 16)
                {
                    return Ok(vec![b]);
                }
                if matches!(
                    t.get_decoder(),
                    Some(tokenizers::decoders::DecoderWrapper::ByteLevel(_))
                ) && !t.get_added_vocabulary().is_special_token(&piece)
                {
                    Ok(TextTokenizer::byte_piece(&piece))
                } else {
                    Ok(t.decode(&[id], false)?.into_bytes())
                }
            }
        }
    }
    pub fn is_stop(&self, id: u32) -> bool {
        match self.inner.borrow_dependent() {
            Prepared::Qwen4 { tokenizer, .. } => tokenizer.is_stop(id),
            Prepared::Dense { .. } => {
                matches!(&self.inner.borrow_owner().files,Files::Dense{stops,..} if stops.contains(&id))
            }
        }
    }
    pub(crate) fn check(&self, r: &Request) -> Result<()> {
        if !r.valid || r.key != self.key() {
            return Err("invalid request or different model identity".into());
        }
        Ok(())
    }
    /// Fork the consumed prefix, dropping the old draw. Sealed KV pages remain shared.
    pub fn fork(&self, r: &Request, policy: TopKPolicy) -> Result<Request> {
        self.check(r)?;
        policy.count(self.vocabulary())?;
        let state = match &r.state {
            Numerical::Dense(s) => Numerical::Dense(s.clone()),
            Numerical::Qwen4(s) if self.native_hybrid() => Numerical::Qwen4(Box::new(s.fork()?)),
            _ => return Err("hybrid forks require a native program".into()),
        };
        Ok(Request {
            key: self.key(),
            tokens: r.tokens.clone(),
            policy,
            pending: None,
            state,
            valid: true,
        })
    }
    pub fn request(&self, policy: TopKPolicy) -> Result<Request> {
        policy.count(self.vocabulary())?;
        let state = match self.inner.borrow_dependent() {
            Prepared::Qwen4 { model, .. } => Numerical::Qwen4(Box::new(model.request(0, true))),
            Prepared::Dense { model, .. } => Numerical::Dense(model.empty()),
        };
        Ok(Request {
            key: self.key(),
            tokens: Vec::new(),
            policy,
            pending: None,
            state,
            valid: true,
        })
    }
    /// Teacher-force input. The final hidden state can supply a decision or the complete distribution.
    pub fn push(&mut self, r: &mut Request, ids: &[u32]) -> Result<()> {
        self.execute(r, ids, None)
    }

    /// Teacher-force a panel and write a full vocabulary row after every input token.
    pub fn push_scored(&mut self, r: &mut Request, ids: &[u32], rows: &mut [f32]) -> Result<()> {
        self.execute(r, ids, Some(rows))
    }

    fn execute(&mut self, r: &mut Request, ids: &[u32], rows: Option<&mut [f32]>) -> Result<()> {
        self.check(r)?;
        let vocabulary = self.vocabulary();
        if rows
            .as_ref()
            .is_some_and(|out| ids.len().checked_mul(vocabulary) != Some(out.len()))
        {
            return Err("score panel extent differs from token count and vocabulary".into());
        }
        if ids.is_empty() {
            return Ok(());
        }
        let limit = self.context_limit();
        if r.tokens
            .len()
            .checked_add(ids.len())
            .is_none_or(|p| p > limit)
            || ids.iter().any(|&t| t as usize >= self.vocabulary())
        {
            return Err("token or context exceeds model limits".into());
        }
        r.tokens.try_reserve(ids.len())?;
        r.valid = false;
        r.pending = None;
        self.inner.with_dependent_mut(|_, model| -> Result<()> {
            match (model, &mut r.state) {
                (Prepared::Qwen4 { model, .. }, Numerical::Qwen4(s)) => {
                    let (mode, output) = match rows {
                        Some(output) => (ScoreRows::All, output),
                        None => (ScoreRows::Deferred, &mut [][..]),
                    };
                    model.run(s, ids, mode, output, self.expert_order, None)?;
                }
                (Prepared::Dense { model, .. }, Numerical::Dense(s)) => {
                    model.push(s, ids, rows)?;
                }
                _ => return Err("incompatible request state".into()),
            }
            Ok(())
        })?;
        r.tokens.extend_from_slice(ids);
        r.valid = true;
        Ok(())
    }
    pub fn scores(&self, r: &mut Request) -> Result<Vec<f32>> {
        self.check(r)?;
        if r.tokens.is_empty() {
            return Err("a prompt must contain at least one token".into());
        }
        match (self.inner.borrow_dependent(), &mut r.state) {
            (Prepared::Qwen4 { model, .. }, Numerical::Qwen4(s)) => {
                let mut out = vec![0.; model.vocabulary()];
                model.scores(s, &mut out)?;
                Ok(out)
            }
            (Prepared::Dense { model, .. }, Numerical::Dense(s)) => model.logits(s),
            _ => Err("incompatible request state".into()),
        }
    }
    pub fn decide(&self, r: &mut Request) -> Result<u32> {
        self.check(r)?;
        if let Some(id) = r.pending {
            return Ok(id);
        }
        let id = match (self.inner.borrow_dependent(), &mut r.state) {
            (Prepared::Qwen4 { model, .. }, Numerical::Qwen4(s)) => {
                model.sample_token(s, r.policy)?
            }
            (Prepared::Dense { model, .. }, Numerical::Dense(s)) if s.len > 0 => {
                model.select(s, r.policy)?
            }
            _ => return Err("incompatible or empty request".into()),
        };
        r.pending = Some(id);
        Ok(id)
    }
    /// Select at the next boundary, consuming an existing pending input
    /// exactly once. A grammar mask applies to this draw, never to past IDs.
    pub fn sample_next(
        &mut self,
        r: &mut Request,
        ops: &Processors,
        grammar: Option<&[u32]>,
    ) -> Result<Sample> {
        self.check(r)?;
        if r.tokens.is_empty() {
            return Err("cannot sample an empty prompt".into());
        }
        let forced = ops.forced(self.vocabulary(), grammar)?;
        if let Some(id) = r.pending {
            if self.is_stop(id) {
                return Err("request has reached a stop token".into());
            }
            r.begin_generation();
            self.push(r, &[id])?;
        }
        let result = if let Some(token) = forced {
            Sample::id(token)
        } else if grammar.is_none()
            && (*ops == Processors::default()
                || (r.policy.count(self.vocabulary())? == 1 && ops.cutoffs_only()))
        {
            Sample::id(self.decide(r)?)
        } else if grammar.is_none()
            && ops.cutoffs_only()
            && r.policy.k() < self.vocabulary()
            && let (Prepared::Qwen4 { model, .. }, Numerical::Qwen4(state)) =
                (self.inner.borrow_dependent(), &r.state)
            && let Some(rows) = model.device_rank(model.last_hidden(state)?, r.policy.k())?
        {
            ops.select_prefix(r.policy, self.vocabulary(), r.tokens.len() as u64, &rows)?
        } else {
            let scores = self.scores(r)?;
            ops.select_with(
                r.policy,
                &scores,
                &r.tokens,
                r.tokens.len() as u64,
                grammar,
                self.is_compact() || self.native_hybrid(),
            )?
        };
        r.pending = Some(result.token);
        Ok(result)
    }
    pub fn fresh(&self, r: &mut Request) -> Result<u32> {
        self.check(r)?;
        r.forget_choice();
        self.decide(r)
    }
    pub fn advance(&mut self, r: &mut Request) -> Result<u32> {
        let id = self.decide(r)?;
        if self.is_stop(id) {
            return Ok(id);
        }
        r.begin_generation();
        self.push(r, &[id])?;
        self.decide(r)
    }
    /// Proposals follow the pending anchor. Only actual target choices reach
    /// the caller. The final choice stays pending until the next consume.
    pub fn advance_proposals(
        &mut self,
        r: &mut Request,
        proposals: &[u32],
        remaining: usize,
    ) -> Result<Vec<u32>> {
        Ok(self
            .verify_samples(r, proposals, remaining, &Processors::default())?
            .into_iter()
            .map(|s| s.token)
            .collect())
    }

    /// Number of inputs that verification can dispatch, including the pending
    /// anchor. Admission and execution must agree before reclaiming any cache.
    pub fn verification_width(
        &self,
        r: &Request,
        proposals: &[u32],
        remaining: usize,
        ops: &Processors,
    ) -> Result<usize> {
        self.check(r)?;
        if remaining == 0 {
            return Ok(0);
        }
        let anchor = r.pending.ok_or("verification requires a pending token")?;
        if self.is_stop(anchor) {
            return Ok(0);
        }
        if proposals.len() > 4 || proposals.iter().any(|&t| t as usize >= self.vocabulary()) {
            return Err("expected at most four valid draft IDs".into());
        }
        // Explicit proposals must respect the same rounded program as the
        // automatic drafter. A later panel can continue at the fold.
        let width = r.verification_inputs(
            remaining.min(self.context_limit().saturating_sub(r.tokens.len())),
        );
        if width == 0 {
            return Err("no context left for pending token".into());
        }
        if ops.forced(self.vocabulary(), None)?.is_some()
            || !(self.uses_bf16_kv() || self.native_hybrid())
        {
            return Ok(1);
        }
        Ok(1 + proposals
            .iter()
            .take(width - 1)
            .take_while(|&&id| !self.is_stop(id))
            .count())
    }

    pub fn verify_samples(
        &mut self,
        r: &mut Request,
        proposals: &[u32],
        remaining: usize,
        ops: &Processors,
    ) -> Result<Vec<Sample>> {
        self.verify_draft(r, proposals, remaining, ops, &[])
    }

    pub(crate) fn verify_draft(
        &mut self,
        r: &mut Request,
        proposals: &[u32],
        remaining: usize,
        ops: &Processors,
        laws: &[crate::sampling::processed::Proposal],
    ) -> Result<Vec<Sample>> {
        let width = self.verification_width(r, proposals, remaining, ops)?;
        let ranked = self.native_hybrid()
            && ops.cutoffs_only()
            && r.policy.k() <= 50
            && r.policy.k() < self.vocabulary()
            && r.policy.temperature() > 0.;
        if !laws.is_empty() && !ranked {
            return Err("invalid sampled draft policy".into());
        }
        match width {
            0 => return Ok(Vec::new()),
            1 if laws.is_empty() => return Ok(vec![self.sample_next(r, ops, None)?]),
            _ => {}
        }
        let mut window = Vec::with_capacity(width);
        window.push(r.pending.expect("validated verification anchor"));
        window.extend_from_slice(&proposals[..width - 1]);
        r.tokens.try_reserve(window.len())?;
        let mut processed = crate::sampling::processed::Panel::new(
            ops,
            &r.tokens,
            self.is_compact() || self.native_hybrid(),
            ranked,
            laws,
        );
        let choices = self
            .inner
            .with_dependent_mut(|owner, prepared| -> Result<Vec<u32>> {
                match (prepared, &mut r.state) {
                    (Prepared::Dense { model, .. }, Numerical::Dense(state)) => {
                        let Files::Dense { stops, .. } = &owner.files else {
                            unreachable!()
                        };
                        model.verify_panel(state, &window, r.policy, processed.as_mut(), |id| {
                            stops.contains(&id)
                        })
                    }
                    (Prepared::Qwen4 { model, tokenizer }, Numerical::Qwen4(state)) => Ok(model
                        .verify(
                            state,
                            &window,
                            r.policy,
                            self.expert_order,
                            processed.as_mut(),
                            |id| tokenizer.is_stop(id),
                        )?),
                    _ => Err("incompatible verification state".into()),
                }
            })?;
        r.tokens.extend_from_slice(&window[..choices.len()]);
        r.pending = choices.last().copied();
        Ok(match processed {
            Some(panel) => panel.draws,
            None => choices.into_iter().map(Sample::id).collect(),
        })
    }

    /// Use fixed-depth lookup within the next serial journal fold.
    pub fn advance_lookup(&mut self, r: &mut Request, remaining: usize) -> Result<Vec<u32>> {
        self.check(r)?;
        if remaining == 0 {
            return Ok(vec![]);
        }
        let anchor = r.pending.ok_or("lookup requires a pending token")?;
        let proposals =
            crate::conditional::repeated(&r.tokens, anchor, r.automatic_proposals(3)).to_vec();
        self.advance_proposals(r, &proposals, remaining)
    }

    pub fn snapshot(&self, r: &Request) -> Result<Vec<u8>> {
        self.check(r)?;
        if r.tokens.is_empty() {
            return Err("cannot park an empty request".into());
        }
        if self.native_hybrid() {
            let (bytes, _) = self.native_image_cost(r)?;
            let mut data = Vec::with_capacity(bytes);
            self.write_snapshot(r, &mut data)?;
            return Ok(data);
        }
        let payload = match (self.inner.borrow_dependent(), &r.state) {
            (Prepared::Qwen4 { model, .. }, Numerical::Qwen4(s)) => {
                model.snapshot(s, Checkpoint::SelfContained)?
            }
            (Prepared::Dense { .. }, Numerical::Dense(s)) => crate::checkpoint::dense_bytes(s)?,
            _ => return Err("incompatible request state".into()),
        };
        Ok(crate::checkpoint::encode(r, &payload))
    }
    pub fn checkpoint_extent(&self, header: &[u8]) -> Result<usize> {
        crate::checkpoint::extent(header, self.key(), self.context_limit())
    }
    /// A prefix image restores into private state. Reuse it directly with
    /// the caller's policy, discarding the previous request's choice.
    pub fn restore_prefix(&self, bytes: &[u8], policy: TopKPolicy) -> Result<Request> {
        policy.count(self.vocabulary())?;
        let mut r = self.restore(bytes)?;
        r.forget_choice();
        r.policy = policy;
        Ok(r)
    }
    pub fn restore(&self, bytes: &[u8]) -> Result<Request> {
        if bytes.starts_with(crate::checkpoint::PAGED) {
            let (header, rest) = bytes
                .split_first_chunk::<48>()
                .ok_or("truncated page checkpoint")?;
            return self.read_snapshot(header, bytes.len(), rest);
        }
        let (tokens, policy, pending, body) =
            crate::checkpoint::decode(bytes, self.key(), self.vocabulary(), self.context_limit())?;
        let state = match self.inner.borrow_dependent() {
            Prepared::Qwen4 { model, .. } => {
                Numerical::Qwen4(Box::new(model.restore(0, &tokens, body)?))
            }
            Prepared::Dense { model, .. } => {
                Numerical::Dense(crate::checkpoint::dense_state(model, tokens.len(), body)?)
            }
        };
        Ok(Request {
            key: self.key(),
            tokens,
            policy,
            pending,
            state,
            valid: true,
        })
    }
}
