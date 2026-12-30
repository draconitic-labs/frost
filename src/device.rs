//! Bounded, model-owned device residency. A routed expert slab is admitted only when selected.
mod cache;
pub(crate) mod delta;
pub(crate) mod dense;
mod head;
pub(crate) mod indexed;
pub(crate) mod mixer;
pub(crate) mod pool;
mod rank;
mod routed;
use cudarc::{
    driver::{
        CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
        PushKernelArg,
    },
    nvrtc::Ptx,
};
pub(crate) use delta::Accumulator;
pub(crate) use routed::ExpertBank;
use serde::Serialize;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    io,
    sync::Arc,
};
type Key = (usize, usize);
fn error(e: impl std::fmt::Display) -> io::Error {
    io::Error::other(e.to_string())
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct DeviceStats {
    pub ordinal: usize,
    /// Private native stream with stream-ordered lifetimes and no per-slice events.
    pub single_stream: bool,
    pub weight_bytes: usize,
    pub peak_weight_bytes: usize,
    pub expert_weight_bytes: usize,
    pub workspace_bytes: usize,
    pub weight_upload_bytes: u64,
    /// Cumulative routed slab transfers, included in weight_upload_bytes.
    pub expert_upload_bytes: u64,
    pub expert_uploads: u64,
    pub expert_read_ahead_bytes: u64,
    pub activation_upload_bytes: u64,
    /// Duplicate activation copies omitted by resident attention projections.
    pub attention_input_saved_bytes: u64,
    pub result_download_bytes: u64,
    pub launches: u64,
    /// Subset of launches using the alternate native GGUF Q8_0 module.
    pub q8_tiled_launches: u64,
    /// Native hyper-connection rows completed on one CUDA stream.
    pub device_mixer_rows: u64,
    /// DeltaNet prompt rows kept on one stream across both projections.
    pub device_delta_rows: u64,
    /// Mixer rows normalized from a device-resident prompt grid.
    pub device_residual_rows: u64,
    /// Gate values retained on CUDA through the routed SiLU product.
    pub device_expert_gates: u64,
    pub ranking_launches: u64,
    pub embedding_launches: u64,
    pub recurrent_launches: u64,
    /// Rows using the shared key products and tiled causal substitution.
    pub native_panel_rows: u64,
    /// Standalone closes of the journal, including the first decode fold.
    pub native_parallel_folds: u64,
    /// Logical FP32 matrix loads by native DeltaNet, excluding implicit zeros.
    /// These are algorithmic bytes, independent of cache hits and DRAM traffic.
    pub native_base_read_bytes: u64,
    /// Matrix loads avoided relative to reading once per row, with the same folds.
    pub native_base_saved_bytes: u64,
    pub attention_launches: u64,
    /// All CUDA kernel nodes in resident dense stages, including graph replays.
    pub dense_body_launches: u64,
    pub dense_stage_panels: u64,
    pub dense_graph_captures: u64,
    pub dense_graph_replays: u64,
    pub dense_graph_fallbacks: u64,
    pub dense_graph_reserve_bytes: usize,
    /// Host staging capacity and completed pinned handoffs on the sending stage.
    pub dense_relay_pinned_bytes: usize,
    pub dense_relay_panels: u64,
    /// FP32 payload counted once. Transfer totals still include both directions.
    pub dense_relay_bytes: u64,
    /// Completed pageable handoffs when portable pinning was unavailable.
    pub dense_relay_fallbacks: u64,
    pub dense_workspace_bytes: usize,
    pub resident_body_bytes: usize,
    pub kv_bytes: usize,
    pub kv_peak_bytes: usize,
    pub kv_copy_bytes: u64,
    pub indexed_launches: u64,
    /// Logical packed KV bytes loaded into indexed CUDA tiles. The savings
    /// compare against loading a separate tile for every causal sibling.
    pub indexed_kv_read_bytes: u64,
    pub indexed_kv_saved_bytes: u64,
    /// Packed rows gathered from canonical host history, included in activation uploads.
    pub indexed_staged_bytes: u64,
    /// The optional sealed QSA selector. Uploads include only pooled keys.
    pub pool_upload_bytes: u64,
    pub pool_queries: u64,
    pub pool_groups: u64,
    pub pool_retries: u64,
    pub evictions: u64,
    pub projected_weight_bytes: u64,
    /// Routed jobs and actual groups of at most five jobs per slab traversal.
    pub routed_assignments: u64,
    pub routed_groups: u64,
    pub resident_route_panels: u64,
    pub matrix_kernel_ms: Option<f64>,
    pub head_skips: u64,
    pub head_screens: u64,
    pub head_rescans: u64,
    pub head_refined_rows: u64,
}

struct Memory {
    cache: cache::Cache<CudaSlice<u8>>,
    ranker: rank::Ranker,
    indexed_stage: indexed::Staging,
    pointers: CudaSlice<u64>,
    route_words: Vec<u64>,
    gate_scratch: Vec<f32>,
    input: CudaSlice<f32>,
    output: CudaSlice<f32>,
    stats: DeviceStats,
}
pub struct Device {
    stream: Arc<CudaStream>,
    functions: HashMap<u32, CudaFunction>,
    limit: usize,
    heap_limit: usize,
    pool_capacity: usize,
    reserve: usize,
    pages: Arc<dense::Usage>,
    expert_read_ahead: bool,
    timer: Option<(CudaEvent, CudaEvent)>,
    memory: RefCell<Memory>,
}
impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("weight_budget", &self.limit)
            .finish()
    }
}
pub const DENSE_BF16: u32 = 31;
// Width of panel<K> in kernels/projection.cu. Packed formats use their
// own kernels and traversal widths.
const GGUF_PANEL: usize = 8;
const Q8_UNROLLED: u32 = 451;
const Q8_PAIR: u32 = 452;
const GGUF_PAIR: u32 = 500;
pub(crate) const Q8_IMAGE: &str = include_str!("../kernels/q8_tile.ptx");

impl Device {
    pub fn new(ordinal: usize, max_weight_bytes: usize) -> io::Result<Self> {
        Self::create(ordinal, max_weight_bytes, false)
    }

    /// Only native Qwen4 stages can own a private single stream. In particular
    /// Strata creates an additional stream and must use the ordinary constructor.
    pub(crate) fn create(
        ordinal: usize,
        max_weight_bytes: usize,
        single_stream: bool,
    ) -> io::Result<Self> {
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(error("CUDA driver is unavailable"));
        }
        let ctx = CudaContext::new(ordinal).map_err(error)?;
        let (free, _) = ctx.mem_get_info().map_err(error)?;
        let stream = ctx.new_stream().map_err(error)?;
        if single_stream {
            // SAFETY: this fresh cudarc wrapper has one nonblocking stream,
            // created before any allocation. All native scratch, weights,
            // launches, copies and releases use it. QSA rejects foreign
            // owners. Native Delta moves foreign histories via host images.
            // Host fences, profiling events and peer stages stay independent.
            unsafe { ctx.disable_event_tracking() };
        }
        let module = ctx
            .load_module(Ptx::from_src(include_str!("../kernels/projection.ptx")))
            .map_err(error)?;
        let mut functions = HashMap::new();
        indexed::register(&ctx, &mut functions)?;
        functions.insert(250, module.load_function("compact_row").map_err(error)?);
        functions.insert(300, module.load_function("delta_step").map_err(error)?);
        functions.insert(301, module.load_function("delta_replay").map_err(error)?);
        delta::register(&ctx, &mut functions)?;
        for kind in [0, 1, 2, 6, 8, 12, 13, 14, 21, 23, 30, DENSE_BF16] {
            let name = if kind == DENSE_BF16 {
                "dense_bf16".to_owned()
            } else {
                format!("gguf{kind}")
            };
            functions.insert(kind, module.load_function(&name).map_err(error)?);
        }
        for kind in [0, 1, 2, 6, 8, 12, 13, 14, 21, 23, 30] {
            functions.insert(
                400 + kind,
                module
                    .load_function(&format!("panel{kind}"))
                    .map_err(error)?,
            );
        }
        for bits in 4..=9 {
            functions.insert(
                200 + bits,
                module
                    .load_function(&format!("compact{bits}"))
                    .map_err(error)?,
            );
        }
        for kind in [12, 14, 21, 23] {
            functions.insert(
                GGUF_PAIR + kind,
                module
                    .load_function(&format!("pair{kind}"))
                    .map_err(error)?,
            );
        }
        for kind in [2, 6, 8, 12, 13, 14, 23, 30] {
            functions.insert(
                100 + kind,
                module
                    .load_function(&format!("routed{kind}"))
                    .map_err(error)?,
            );
        }
        functions.insert(140, module.load_function("routed_product").map_err(error)?);
        functions.insert(141, module.load_function("routed_mix").map_err(error)?);
        functions.insert(142, module.load_function("routed_situ").map_err(error)?);
        let packed = ctx
            .load_module(Ptx::from_src(include_str!("../kernels/packed.ptx")))
            .map_err(error)?;
        functions.insert(
            crate::pack::quant::FP4,
            packed.load_function("fp4").map_err(error)?,
        );
        functions.insert(
            crate::pack::quant::Q8,
            packed.load_function("q8").map_err(error)?,
        );
        functions.insert(
            400 + crate::pack::quant::FP4,
            packed.load_function("fp4_panel").map_err(error)?,
        );
        functions.insert(
            400 + crate::pack::quant::Q8,
            packed.load_function("q8_panel").map_err(error)?,
        );
        functions.insert(353, packed.load_function("q8_panel8").map_err(error)?);
        functions.insert(354, packed.load_function("q8_panel16").map_err(error)?);
        functions.insert(355, packed.load_function("q8_greedy").map_err(error)?);
        head::register(&ctx, &mut functions)?;
        let event = || {
            ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(error)
        };
        let timer = if std::env::var_os("DRACONITIC_PROFILE").as_deref()
            == Some(std::ffi::OsStr::new("1"))
        {
            Some((event()?, event()?))
        } else {
            None
        };
        let memory = Memory {
            ranker: rank::Ranker::new(&ctx, &stream)?,
            indexed_stage: indexed::Staging::default(),
            cache: cache::Cache::new(),
            pointers: stream.alloc_zeros(1).map_err(error)?,
            route_words: Vec::new(),
            gate_scratch: Vec::new(),
            input: stream.alloc_zeros(1).map_err(error)?,
            output: stream.alloc_zeros(1).map_err(error)?,
            stats: DeviceStats::default(),
        };
        Ok(Self {
            stream,
            functions,
            timer,
            limit: max_weight_bytes.min(free.saturating_sub(256 << 20)),
            heap_limit: free.saturating_sub(256 << 20),
            pool_capacity: free.saturating_sub(256 << 20),
            reserve: crate::placement::free_reserve(Some(false)),
            pages: Arc::default(),
            expert_read_ahead: crate::catalog::expert_read_ahead(),
            memory: RefCell::new(memory),
        })
    }
    pub(crate) fn pool_capacity(&self) -> usize {
        self.pool_capacity
    }
    pub(crate) fn configure_heap(
        &mut self,
        heap: usize,
        configured: usize,
        baseline: usize,
        reserve: usize,
    ) {
        self.reserve = reserve;
        self.pool_capacity = baseline;
        self.heap_limit = heap;
        self.limit = configured.min(heap);
    }

    /// Bind the numerical plan to the requested cap. Physical residency can
    /// shrink with heap headroom, but cannot change a projection's executor.
    pub(crate) fn pin_native_experts(&mut self, configured: usize) {
        self.limit = configured;
        self.memory.get_mut().cache.pinned_experts = true;
        self.resize_weight_cache(configured);
    }

    pub(crate) fn enable_q8_tiles(&mut self) -> io::Result<()> {
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(Q8_IMAGE))
            .map_err(error)?;
        let row = module.load_function("q8_unrolled").map_err(error)?;
        let pair = module.load_function("q8_pair").map_err(error)?;
        self.functions.insert(Q8_UNROLLED, row);
        self.functions.insert(Q8_PAIR, pair);
        Ok(())
    }

    pub(crate) fn native_weight_limit(&self) -> Option<usize> {
        self.memory
            .borrow()
            .cache
            .pinned_experts
            .then_some(self.limit)
    }

    pub(crate) fn supports_routed(&self, kind: u32) -> bool {
        self.functions.contains_key(&(100 + kind))
    }

    pub(crate) fn hybrid_limits(&self) -> (usize, usize) {
        (self.heap_limit, self.limit)
    }

    pub(crate) fn release_weight_copies(&self) {
        self.trim_copies(0);
    }

    /// Immutable matrix copies exclude resident bodies and request pages.
    pub(crate) fn cached_bytes(&self) -> usize {
        self.memory.borrow().stats.weight_bytes
    }

    pub(crate) fn cache_limit(&self) -> usize {
        self.memory
            .borrow()
            .cache
            .limit()
            .min(self.limit)
            .min(self.heap_limit)
    }

    pub(crate) fn complete_copies(&self) -> io::Result<()> {
        self.stream.synchronize().map_err(error)
    }

    pub(crate) fn trim_copies(&self, keep: usize) {
        let mut memory = self.memory.borrow_mut();
        let m = &mut *memory;
        // Preserve the cap and the logical executor decisions if loading a
        // new handle fails. Only evict the physical, reloadable copies.
        m.cache.trim(keep, &HashSet::new(), &mut m.stats);
    }

    pub(crate) fn resize_weight_cache(&self, bytes: usize) {
        let mut memory = self.memory.borrow_mut();
        let m = &mut *memory;
        m.cache
            .resize(bytes.min(self.limit).min(self.heap_limit), &mut m.stats);
    }

    pub(crate) fn uuid(&self) -> io::Result<[u8; 16]> {
        Ok(self
            .stream
            .context()
            .uuid()
            .map_err(error)?
            .bytes
            .map(|v| v as u8))
    }
    /// Auto placement is independent of driver enumeration order.
    pub fn preferred_ordinal() -> io::Result<usize> {
        use cudarc::driver::result::device;
        if !Self::available() {
            return Err(error("CUDA is unavailable"));
        }
        let mut best = (0, 0);
        for ordinal in 0..device::get_count().map_err(error)? {
            let dev = device::get(ordinal).map_err(error)?;
            // SAFETY: dev was obtained from this driver's device enumeration.
            let capacity = unsafe { device::total_mem(dev) }.map_err(error)?;
            if capacity > best.0 {
                best = (capacity, ordinal as usize);
            }
        }
        Ok(best.1)
    }
    pub fn available() -> bool {
        (unsafe { cudarc::driver::sys::is_culib_present() })
            && CudaContext::device_count().is_ok_and(|n| n > 0)
    }
    pub fn stats(&self) -> DeviceStats {
        let m = self.memory.borrow();
        let mut stats = m.stats;
        stats.ordinal = self.context().ordinal();
        stats.single_stream = !self.context().is_event_tracking();
        stats.ranking_launches = m.ranker.launches;
        stats.weight_bytes += stats.resident_body_bytes;
        stats.peak_weight_bytes += stats.resident_body_bytes;
        stats.kv_bytes = self.pages.current();
        stats.kv_peak_bytes = self.pages.peak();
        stats.workspace_bytes = stats.dense_workspace_bytes
            + (m.input.len() + m.output.len()) * 4
            + m.pointers.len() * 8
            + m.ranker.bytes();
        stats
    }
    fn time_start(&self) -> io::Result<()> {
        if let Some((begin, _)) = &self.timer {
            begin.record(&self.stream).map_err(error)?
        }
        Ok(())
    }
    fn time_end(&self) -> io::Result<()> {
        if let Some((_, end)) = &self.timer {
            end.record(&self.stream).map_err(error)?
        }
        Ok(())
    }
    fn accumulate_time(&self, stats: &mut DeviceStats) -> io::Result<()> {
        if let Some((begin, end)) = &self.timer {
            *stats.matrix_kernel_ms.get_or_insert(0.) +=
                f64::from(begin.elapsed_ms(end).map_err(error)?);
        }
        Ok(())
    }

    // The launch plan counts tensor bytes. The driver also pays for
    // allocation granularity and other programs can acquire VRAM later.
    // Recheck only on misses. A hit never waits on the memory allocator.
    fn make_upload_room(
        &self,
        m: &mut Memory,
        upload: usize,
        protected: &HashSet<Key>,
    ) -> io::Result<()> {
        if upload == 0 {
            return Ok(());
        }
        let needed = upload
            .checked_add(self.reserve)
            .ok_or_else(|| error("CUDA upload size overflow"))?;
        let available = || {
            self.context()
                .mem_get_info()
                .map(|(free, _)| free)
                .map_err(error)
        };
        if available()? < needed {
            // Complete any releases already enqueued by the logical LRU.
            self.stream.synchronize().map_err(error)?;
            while let Some(missing) = needed.checked_sub(available()?).filter(|&n| n > 0) {
                m.cache.reclaim(missing, protected, &mut m.stats)?;
                self.stream.synchronize().map_err(error)?;
            }
        }
        Ok(())
    }

    // Launch only. The caller admits and pins the immutable weight, sizes
    // both arenas and synchronizes the stream before consuming the result.
    fn launch_projection(
        &self,
        m: &mut Memory,
        matrix: &ExpertBank<'_>,
        batch: usize,
        input_at: usize,
        output_at: usize,
        scale: Option<f32>,
    ) -> io::Result<()> {
        let ExpertBank {
            data: bytes,
            kind,
            width,
            stride,
            rows,
        } = *matrix;
        let key = (bytes.as_ptr() as usize, bytes.len());
        let resident = m.cache.get(key).unwrap();
        let lanes = if kind == DENSE_BF16 { 8 } else { 32 };
        let panel = batch > 1;
        let tiled = kind == 8
            && self.functions.contains_key(&Q8_PAIR)
            && scale.is_none()
            && stride == width / 32 * 34;
        // A full eight-token matrix reuses each activation for two packed
        // rows. Tails and narrow verification rows use the regular kernels.
        let paired = matches!(kind, 12 | 14 | 21 | 23)
            && rows.is_multiple_of(2)
            && batch.is_multiple_of(GGUF_PANEL)
            && width.is_multiple_of(256)
            && scale.is_none();
        let (function, token_groups) = match (kind, batch) {
            _ if paired => (GGUF_PAIR + kind, batch / GGUF_PANEL),
            // Only unroll full groups and leave the bandwidth-bound vocabulary
            // head alone. The paired kernel needs both full rows and all inputs.
            (_, 1) if tiled && width.is_multiple_of(256) && rows <= 12288 => (Q8_UNROLLED, 1),
            (_, _)
                if tiled
                    && rows >= 1024
                    && rows.is_multiple_of(2)
                    && batch.is_multiple_of(GGUF_PANEL) =>
            {
                (Q8_PAIR, batch / GGUF_PANEL)
            }
            (_, 1) => (kind, 1),
            (crate::pack::quant::Q8, 5..=8) => (353, 1),
            (crate::pack::quant::Q8, 9..) => (354, batch.div_ceil(16)),
            (crate::pack::quant::FP4 | crate::pack::quant::Q8, _) => {
                (400 + kind, batch.div_ceil(4))
            }
            _ => (400 + kind, batch.div_ceil(GGUF_PANEL)),
        };
        let warps = if paired || function == Q8_PAIR {
            rows / 2
        } else {
            rows
        };
        let cfg = LaunchConfig {
            grid_dim: ((warps * lanes).div_ceil(128) as u32, token_groups as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (width, stride, rows) = (
            i32::try_from(width).map_err(error)?,
            i32::try_from(stride).map_err(error)?,
            i32::try_from(rows).map_err(error)?,
        );
        // Each checked row or pair maps to one warp (eight lanes for dense BF16).
        let batch = i32::try_from(batch).map_err(error)?;
        let input = m
            .input
            .slice(input_at..input_at + width as usize * batch as usize);
        let mut output = m
            .output
            .slice_mut(output_at..output_at + rows as usize * batch as usize);
        let mut command = self.stream.launch_builder(&self.functions[&function]);
        command
            .arg(resident)
            .arg(&input)
            .arg(&mut output)
            .arg(&width)
            .arg(&stride)
            .arg(&rows);
        if let Some(s) = &scale {
            command.arg(s);
        }
        if panel {
            command.arg(&batch);
        }
        unsafe { command.launch(cfg) }.map_err(error)?;
        m.stats.launches += 1;
        m.stats.q8_tiled_launches += u64::from(matches!(function, Q8_UNROLLED | Q8_PAIR));
        m.stats.projected_weight_bytes += (bytes.len() * token_groups) as u64;
        Ok(())
    }
    /// Only already-resident, whole attention matrices. Never evict a
    /// weight to make a batch, or change a CPU/CUDA executor decision.
    pub(crate) fn cached_attention(
        &self,
        input: &[f32],
        maps: &[(ExpertBank<'_>, usize, usize)],
        output: &mut [f32],
    ) -> io::Result<bool> {
        let mut mem = self.memory.borrow_mut();
        let m = &mut *mem;
        if !m.cache.pinned_experts {
            return Ok(false);
        }
        let active = maps.iter().filter(|(_, _, batch)| *batch > 0);
        let mut uploaded = 0;
        let mut produced = 0;
        for (b, rows, batch) in active.clone() {
            if b.width != 2048
                || *rows != b.rows
                || b.rows * b.stride != b.data.len()
                || b.width * batch > input.len()
                || b.rows * b.width < 32768
                || !self.functions.contains_key(&b.kind)
                || m.cache
                    .get((b.data.as_ptr() as usize, b.data.len()))
                    .is_none()
            {
                return Ok(false);
            }
            uploaded += b.width * batch;
            produced += rows * batch;
        }
        if uploaded <= input.len() || produced != output.len() {
            return Ok(false);
        }
        if m.input.len() < input.len() {
            m.input = self.stream.alloc_zeros(input.len()).map_err(error)?;
        }
        if m.output.len() < output.len() {
            m.output = self.stream.alloc_zeros(output.len()).map_err(error)?;
        }
        self.stream
            .memcpy_htod(input, &mut m.input)
            .map_err(error)?;
        self.time_start()?;
        let mut at = 0;
        for (b, rows, batch) in active {
            m.cache
                .touch((b.data.as_ptr() as usize, b.data.len()), m.stats.launches);
            self.launch_projection(m, b, *batch, input.len() - b.width * batch, at, None)?;
            at += rows * batch;
        }
        self.time_end()?;
        self.stream
            .memcpy_dtoh(&m.output.slice(..at), output)
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        m.stats.activation_upload_bytes += input.len() as u64 * 4;
        m.stats.result_download_bytes += at as u64 * 4;
        m.stats.attention_input_saved_bytes += (uploaded - input.len()) as u64 * 4;
        Ok(true)
    }

    /// The immutable source belongs to the enclosing model for this cache's lifetime.
    /// Returns false when this projection belongs on the host.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &self,
        kind: u32,
        bytes: &[u8],
        width: usize,
        stride: usize,
        expert: bool,
        x: &[f32],
        out: &mut [f32],
    ) -> io::Result<bool> {
        let projected = self.project_to(
            kind,
            bytes,
            width,
            stride,
            expert,
            x,
            Output::Scores(out),
            None,
        )?;
        if !projected && expert && self.native_weight_limit().is_some() {
            return Err(error("pinned CUDA expert projection unavailable"));
        }
        Ok(projected)
    }
    pub(crate) fn rank(
        &self,
        kind: u32,
        bytes: &[u8],
        width: usize,
        stride: usize,
        x: &[f32],
        k: usize,
    ) -> io::Result<Option<Vec<(usize, f32)>>> {
        if k > 50 {
            return Ok(None);
        }
        let mut ranked = Vec::new();
        Ok(self
            .project_to(
                kind,
                bytes,
                width,
                stride,
                false,
                x,
                Output::Ranked(k, &mut ranked),
                (kind == crate::pack::quant::Q8).then_some(1.),
            )?
            .then_some(ranked))
    }
    pub(crate) fn greedy(
        &self,
        kind: u32,
        bytes: &[u8],
        width: usize,
        stride: usize,
        x: &[f32],
        scale: Option<f32>,
    ) -> io::Result<Option<Winners>> {
        let mut keys = Vec::new();
        Ok(self
            .project_to(
                kind,
                bytes,
                width,
                stride,
                false,
                x,
                Output::Greedy(&mut keys),
                scale,
            )?
            .then_some(Winners(keys)))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_compact(
        &self,
        kind: u32,
        bytes: &[u8],
        width: usize,
        stride: usize,
        scale: f32,
        x: &[f32],
        out: &mut [f32],
    ) -> io::Result<bool> {
        self.project_to(
            kind,
            bytes,
            width,
            stride,
            false,
            x,
            Output::Scores(out),
            Some(scale),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn project_to(
        &self,
        kind: u32,
        bytes: &[u8],
        width: usize,
        stride: usize,
        expert: bool,
        x: &[f32],
        out: Output<'_>,
        scale: Option<f32>,
    ) -> io::Result<bool> {
        if stride == 0 || width == 0 {
            return Err(error("empty device projection geometry"));
        }
        let rows = bytes.len() / stride;
        let batch = x.len() / width;
        if !self.functions.contains_key(&kind)
            || bytes.len() > self.limit
            || rows * width < 32 * 1024
            || !width.is_multiple_of(32)
            || rows == 0
            || batch == 0
        {
            return Ok(false);
        }
        if !bytes.len().is_multiple_of(stride)
            || !x.len().is_multiple_of(width)
            || matches!(&out,Output::Scores(v) if v.len()!=rows*batch)
            || (kind == DENSE_BF16 && batch != 1)
        {
            return Err(error("device projection extent mismatch"));
        }
        let key = (bytes.as_ptr() as usize, bytes.len());
        let mut mem = self.memory.borrow_mut();
        let m = &mut *mem;
        if !m.cache.prepare(
            std::iter::once(key),
            expert,
            &HashSet::new(),
            self.limit,
            &mut m.stats,
        )? {
            return Ok(false);
        }
        if m.cache.get(key).is_none() {
            self.make_upload_room(m, bytes.len(), &HashSet::new())?;
            let data = self.stream.clone_htod(bytes).map_err(error)?;
            m.cache.admit(key, data, expert, &mut m.stats);
        }
        m.cache.touch(key, m.stats.launches);
        if m.input.len() < x.len() {
            m.input = self.stream.alloc_zeros(x.len()).map_err(error)?
        }
        if m.output.len() < rows * batch {
            m.output = self.stream.alloc_zeros(rows * batch).map_err(error)?
        }
        m.stats.workspace_bytes = (m.input.len() + m.output.len()) * 4 + 8 * m.pointers.len();
        self.stream.memcpy_htod(x, &mut m.input).map_err(error)?;
        self.time_start()?;
        self.launch_projection(
            m,
            &ExpertBank {
                data: bytes,
                kind,
                width,
                stride,
                rows,
            },
            batch,
            0,
            0,
            scale,
        )?;
        self.time_end()?;
        let downloaded = match out {
            Output::Scores(v) => {
                self.stream
                    .memcpy_dtoh(&m.output.slice(..v.len()), v)
                    .map_err(error)?;
                v.len() * 4
            }
            Output::Greedy(keys) => {
                *keys = m.ranker.greedy(
                    &self.stream,
                    &self.functions[&355],
                    &m.output,
                    rows as u32,
                    batch as u32,
                )?;
                keys.len() * 8
            }
            Output::Ranked(k, v) => {
                *v = m.ranker.select(&self.stream, &m.output, rows, k, batch)?;
                k * batch * 8
            }
        };
        self.stream.synchronize().map_err(error)?;
        m.stats.activation_upload_bytes += x.len() as u64 * 4;
        m.stats.result_download_bytes += downloaded as u64;
        self.accumulate_time(&mut m.stats)?;
        Ok(true)
    }
}

// Keep errors local to the position checked by the verifier. Unreachable
// speculative suffixes may have nonfinite scores and must be ignored.
pub(crate) struct Winners(Vec<u64>);
impl Winners {
    pub(crate) fn id(&self, position: usize, vocabulary: usize) -> io::Result<u32> {
        let id = !(self.0[position] as u32);
        if id as usize >= vocabulary {
            return Err(error("nonfinite vocabulary score"));
        }
        Ok(id)
    }
}

enum Output<'a> {
    Greedy(&'a mut Vec<u64>),
    Scores(&'a mut [f32]),
    Ranked(usize, &'a mut Vec<(usize, f32)>),
}
pub(crate) enum PreparedMatrix {
    Dense {
        bytes: Arc<CudaSlice<u8>>,
        offset: usize,
        len: usize,
    },
    Compact {
        codes: CudaSlice<u32>,
        headers: CudaSlice<u32>,
        raw: CudaSlice<u16>,
        bits: i32,
    },
}
impl Device {
    pub(crate) fn context(&self) -> &Arc<CudaContext> {
        self.stream.context()
    }
    pub(crate) fn embedding_row(
        &self,
        matrix: &PreparedMatrix,
        row: usize,
        width: usize,
    ) -> io::Result<Vec<f32>> {
        let mut mem = self.memory.borrow_mut();
        match matrix {
            PreparedMatrix::Dense { bytes, offset, .. } => {
                let start = offset + row * width * 2;
                let data = self
                    .stream
                    .clone_dtoh(&bytes.slice(start..start + width * 2))
                    .map_err(error)?;
                mem.stats.result_download_bytes += (width * 2) as u64;
                Ok(data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                    .collect())
            }
            PreparedMatrix::Compact {
                codes,
                headers,
                raw,
                bits,
            } => {
                if mem.output.len() < width {
                    mem.output = self.stream.alloc_zeros(width).map_err(error)?;
                }
                let cfg = LaunchConfig {
                    grid_dim: (width.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                // The store checked this row against the admitted matrix shape.
                unsafe {
                    self.stream
                        .launch_builder(&self.functions[&250])
                        .arg(codes)
                        .arg(headers)
                        .arg(raw)
                        .arg(&mut mem.output)
                        .arg(&(row as i32))
                        .arg(&(width as i32))
                        .arg(bits)
                        .launch(cfg)
                }
                .map_err(error)?;
                let out = self
                    .stream
                    .clone_dtoh(&mem.output.slice(..width))
                    .map_err(error)?;
                mem.stats.result_download_bytes += (width * 4) as u64;
                mem.stats.embedding_launches += 1;
                Ok(out)
            }
        }
    }
    pub(crate) fn project_prepared(
        &self,
        matrix: &PreparedMatrix,
        x: &[f32],
        out: &mut [f32],
    ) -> io::Result<()> {
        let mut mem = self.memory.borrow_mut();
        let m = &mut *mem;
        if m.input.len() < x.len() {
            m.input = self.stream.alloc_zeros(x.len()).map_err(error)?
        }
        if m.output.len() < out.len() {
            m.output = self.stream.alloc_zeros(out.len()).map_err(error)?
        }
        self.stream.memcpy_htod(x, &mut m.input).map_err(error)?;
        let (width, rows) = (x.len() as i32, out.len() as i32);
        let cfg = LaunchConfig {
            grid_dim: ((out.len() * 8).div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        self.time_start()?;
        unsafe {
            match matrix {
                PreparedMatrix::Dense { bytes, offset, len } => {
                    let view = bytes.slice(*offset..*offset + *len);
                    self.stream
                        .launch_builder(&self.functions[&DENSE_BF16])
                        .arg(&view)
                        .arg(&m.input)
                        .arg(&mut m.output)
                        .arg(&width)
                        .arg(&(2 * width))
                        .arg(&rows)
                        .launch(cfg)
                }
                PreparedMatrix::Compact {
                    codes,
                    headers,
                    raw,
                    bits,
                } => self
                    .stream
                    .launch_builder(&self.functions[&(200 + *bits as u32)])
                    .arg(codes)
                    .arg(headers)
                    .arg(raw)
                    .arg(&m.input)
                    .arg(&mut m.output)
                    .arg(&width)
                    .arg(&rows)
                    .launch(cfg),
            }
        }
        .map_err(error)?;
        self.time_end()?;
        self.stream
            .memcpy_dtoh(&m.output.slice(..out.len()), out)
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        m.stats.projected_weight_bytes += match matrix {
            PreparedMatrix::Dense { len, .. } => *len,
            PreparedMatrix::Compact {
                codes,
                headers,
                raw,
                ..
            } => {
                4 * (codes.len() - 1 + headers.len())
                    + if raw.len() > 1 { raw.len() * 2 } else { 0 }
            }
        } as u64;
        m.stats.launches += 1;
        m.stats.activation_upload_bytes += 4 * x.len() as u64;
        m.stats.result_download_bytes += 4 * out.len() as u64;
        m.stats.workspace_bytes = 4 * (m.input.len() + m.output.len());
        Ok(())
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn cached_attention_preserves_zero_and_partial_suffixes() -> io::Result<()> {
    let mut gpu = Device::new(0, 8 << 20)?;
    gpu.pin_native_experts(8 << 20);
    gpu.enable_q8_tiles()?;
    let mut weights = vec![0u8; 1216 * 64 * 34];
    for (i, block) in weights.chunks_exact_mut(34).enumerate() {
        block[1] = 0x2c;
        for (j, v) in block[2..].iter_mut().enumerate() {
            *v = (i * 13 + j) as u8;
        }
    }
    let x: Vec<f32> = (0..2048 * 64)
        .map(|i| (i % 173) as f32 / 31. - 3.)
        .collect();
    for (n, read, suffix) in [(16, 16, 5), (16, 0, 0), (1, 1, 1), (64, 64, 0)] {
        let input = &x[..2048 * n];
        let maps = [
            (0, 1024, read),
            (1024, 64, n),
            (1088, 64, n),
            (1152, 64, suffix),
        ]
        .map(|(at, rows, batch)| {
            let stride = 64 * 34;
            (
                ExpertBank {
                    data: &weights[at * stride..(at + rows) * stride],
                    kind: 8,
                    stride,
                    width: 2048,
                    rows,
                },
                rows,
                batch,
            )
        });
        let mut out = vec![0.; 1024 * read + 128 * n + 64 * suffix];
        gpu.release_weight_copies();
        assert!(!gpu.cached_attention(input, &maps, &mut out)?);
        let mut reference = Vec::new();
        for (b, rows, batch) in &maps {
            if *batch == 0 {
                continue;
            }
            let at = reference.len();
            reference.resize(at + rows * batch, 0.);
            assert!(gpu.project(
                8,
                b.data,
                2048,
                b.stride,
                false,
                &input[(n - batch) * 2048..],
                &mut reference[at..]
            )?);
        }
        let before = gpu.stats();
        assert!(gpu.cached_attention(input, &maps, &mut out)?);
        let after = gpu.stats();
        assert!(
            out.iter()
                .zip(reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(after.weight_upload_bytes, before.weight_upload_bytes);
        assert_eq!(
            after.activation_upload_bytes - before.activation_upload_bytes,
            (n * 2048 * 4) as u64
        );
        assert_eq!(
            after.result_download_bytes - before.result_download_bytes,
            (out.len() * 4) as u64
        );
        assert_eq!(
            after.attention_input_saved_bytes - before.attention_input_saved_bytes,
            ((read + n + suffix) * 2048 * 4) as u64
        );
    }
    Ok(())
}

#[test]
fn q8_tiles_preserve_rounding_and_guard_both_tails() -> io::Result<()> {
    if !Device::available() {
        return Ok(());
    }
    let mut gpu = Device::new(0, 16 << 20)?;
    // Keep every backing mapping alive across launches. Cache keys use immutable addresses.
    let mut seed = 1234u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut weights = vec![0u8; 1026 * 256 * 34];
    for chunk in weights.chunks_exact_mut(34) {
        let d = 0x1800 | (next() as u16 & 0x83ff);
        chunk[..2].copy_from_slice(&d.to_le_bytes());
        for v in &mut chunk[2..] {
            *v = next() as u8;
        }
    }
    let inputs: Vec<f32> = (0..16 * 8192)
        .map(|_| next() as i32 as f32 * 1e-9)
        .collect();
    let shape = [
        (8192, 260, 1, true),
        (256, 1026, 8, true),
        (2048, 1024, 16, true),
        (256, 1025, 8, false),
        (256, 1024, 9, false),
        (288, 1024, 1, false),
        (256, 1024, 5, false),
    ];
    let run = |gpu: &Device, w: usize, r: usize, n: usize| -> io::Result<Vec<f32>> {
        let stride = w / 32 * 34;
        let mut out = vec![f32::NAN; n * r];
        assert!(gpu.project(
            8,
            &weights[..r * stride],
            w,
            stride,
            false,
            &inputs[..w * n],
            &mut out
        )?);
        assert!(out.iter().all(|x| x.is_finite()));
        Ok(out)
    };
    let mut refs = Vec::new();
    for (w, r, n, _) in shape {
        refs.push(run(&gpu, w, r, n)?);
    }
    gpu.enable_q8_tiles()?;
    for ((w, r, n, tile), other) in shape.into_iter().zip(refs) {
        let before = gpu.stats().q8_tiled_launches;
        let candidate = run(&gpu, w, r, n)?;
        assert_eq!(gpu.stats().q8_tiled_launches - before, u64::from(tile));
        assert!(
            candidate
                .iter()
                .zip(other)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    Ok(())
}
