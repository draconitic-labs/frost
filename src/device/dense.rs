//! Resident Qwen3 stages. Raw page pointers are local to one ordered CUDA
//! stream. Host visibility occurs only at a stage edge or a checkpoint.
mod graph;
use super::{Device, DeviceStats, error};
use crate::decoder::{Config, Layer, Matrix};
use crate::pack::quant::FP4;
use cudarc::{
    driver::{
        CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, DevicePtr, DriverError,
        LaunchConfig, PinnedHostSlice, PushKernelArg, sys,
    },
    nvrtc::Ptx,
};
use graph::Shape;
use std::{
    cell::RefCell,
    io,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

pub(crate) const PANEL: usize = 16;
pub(crate) const PAGE: usize = 16;
const IMAGE: &str = include_str!("../../kernels/dense.ptx");

#[derive(Default)]
pub(super) struct Usage {
    current: AtomicUsize,
    peak: AtomicUsize,
}
impl Usage {
    pub(super) fn current(&self) -> usize {
        self.current.load(Relaxed)
    }
    pub(super) fn peak(&self) -> usize {
        self.peak.load(Relaxed)
    }
}

struct Bundle {
    // The stage table carries raw CUDA addresses. The GPU's little-endian
    // BF16 bytes also have the exact checkpoint representation.
    data: CudaSlice<u8>,
    owner: Arc<Usage>,
}
impl Drop for Bundle {
    fn drop(&mut self) {
        self.owner.current.fetch_sub(self.data.len(), Relaxed);
    }
}

#[derive(Clone)]
pub(crate) struct Pages {
    bundles: Vec<Arc<Bundle>>,
    width: usize,
    layers: usize,
}
impl Pages {
    pub(crate) fn page_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.bundles.iter().map(|page| Arc::as_ptr(page) as usize)
    }

    pub(crate) fn allocated(&self) -> usize {
        self.bundles.len() * self.width * self.layers * PAGE * 4
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        // A rejected suffix is outside the logical extent. Every later append
        // overwrites it before attention, and snapshots omit it entirely.
        self.bundles.truncate(len.div_ceil(PAGE));
    }
    /// Visit one bundle at a time. Padded/rejected rows never reach a sink.
    fn visit(
        &self,
        len: usize,
        mut sink: impl FnMut(usize, usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.bundles.len() != len.div_ceil(PAGE) {
            return Err(error("inconsistent dense KV page count"));
        }
        let stride = PAGE * self.width * 2;
        let mut host = vec![0u8; self.layers * 2 * stride];
        for (i, page) in self.bundles.iter().enumerate() {
            let stream = page.data.stream();
            stream.memcpy_dtoh(&page.data, &mut host).map_err(error)?;
            stream.synchronize().map_err(error)?;
            let valid = (len - i * PAGE).min(PAGE) * self.width * 2;
            if valid < stride {
                // Compact only the final partial bundle. Earlier destinations
                // finish before the next source begins.
                for j in 1..2 * self.layers {
                    host.copy_within(j * stride..j * stride + valid, j * valid);
                }
            }
            sink(i * PAGE, valid, &host[..self.layers * 2 * valid])?;
        }
        Ok(())
    }
    pub(crate) fn write(&self, len: usize, out: &mut Vec<u8>) -> io::Result<()> {
        let base = out.len();
        let row = self.width * 2;
        out.resize(base + 2 * self.layers * len * row, 0);
        self.visit(len, |pos, valid, bytes| {
            for (j, block) in bytes.chunks_exact(valid).enumerate() {
                let begin = base + (j * len + pos) * row;
                out[begin..begin + valid].copy_from_slice(block);
            }
            Ok(())
        })
    }

    pub(crate) fn stream(
        &self,
        len: usize,
        mut write: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        self.visit(len, |_, _, bytes| write(bytes))
    }
}

struct Projection {
    weights: CudaSlice<u8>,
    width: i32,
    stride: i32,
    rows: i32,
    scale: f32,
    gguf: Option<[CudaFunction; 2]>,
}
impl Projection {
    fn load(d: &Device, m: &Matrix<'_>) -> io::Result<Self> {
        let (stride, scale, gguf) = if let Some(b) = m.gguf_projection() {
            // Keep the original GGUF block layout and both direct entry points.
            let kernels = [
                d.functions[&b.kind].clone(),
                d.functions[&(400 + b.kind)].clone(),
            ];
            (b.stride, 1., Some(kernels))
        } else if let Some((FP4, stride, scale)) = m.compact {
            (stride, scale, None)
        } else {
            return Err(error("unsupported resident projection"));
        };
        Ok(Self {
            weights: d.stream.clone_htod(m.data).map_err(error)?,
            width: i32::try_from(m.cols).map_err(error)?,
            stride: i32::try_from(stride).map_err(error)?,
            rows: i32::try_from(m.data.len() / stride).map_err(error)?,
            scale,
            gguf,
        })
    }

    fn run(
        &self,
        kernels: &PanelKernels,
        st: &CudaStream,
        x: CudaView<'_, f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        stats: &mut DeviceStats,
    ) -> io::Result<()> {
        debug_assert!(x.len() >= n * self.width as usize && out.len() >= n * self.rows as usize);
        let batch = n as i32;
        let (kernel, groups) = match &self.gguf {
            Some(pair) => (&pair[usize::from(n > 1)], n.div_ceil(super::GGUF_PANEL)),
            None => (kernels.select(n), 1),
        };
        let mut call = st.launch_builder(kernel);
        call.arg(&self.weights)
            .arg(&x)
            .arg(out)
            .arg(&self.width)
            .arg(&self.stride)
            .arg(&self.rows);
        if self.gguf.is_none() {
            call.arg(&self.scale).arg(&batch);
        } else if n > 1 {
            call.arg(&batch);
        }
        // One warp per checked output row. GGUF panels retain their
        // eight-input traversal and the compact kernels use the full panel.
        unsafe { call.launch(grid((self.rows as usize).div_ceil(4), groups, 128)) }
            .map_err(error)?;
        stats.launches += 1;
        stats.projected_weight_bytes += (self.weights.len() * groups) as u64;
        Ok(())
    }
}

struct PanelKernels([CudaFunction; 4]);
impl PanelKernels {
    fn load(module: &Arc<CudaModule>, name: &str) -> io::Result<Self> {
        let load = |width| {
            module
                .load_function(&format!("{name}_{width}"))
                .map_err(error)
        };
        Ok(Self([load(1)?, load(4)?, load(8)?, load(16)?]))
    }

    fn select(&self, rows: usize) -> &CudaFunction {
        &self.0[match rows {
            1 => 0,
            2..=4 => 1,
            5..=8 => 2,
            9..=16 => 3,
            _ => unreachable!("checked panel width"),
        }]
    }
}

struct Block {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
    norm: CudaSlice<f32>,
    post: CudaSlice<f32>,
    qn: CudaSlice<f32>,
    kn: CudaSlice<f32>,
    mix: CudaSlice<f32>,
    has_mix: i32,
}
struct Kernels {
    normalize: CudaFunction,
    rotary: CudaFunction,
    attend: CudaFunction,
    residual: CudaFunction,
    residual_normalize: CudaFunction,
    project: PanelKernels,
    qkv: PanelKernels,
    gated: PanelKernels,
    gguf_gate: Option<CudaFunction>,
}
struct Buffers {
    x: CudaSlice<f32>,
    y: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    phases: CudaSlice<f32>,
    table: CudaSlice<u64>,
}

// Two full FP32 panels. PORTABLE makes the allocation pinned to both
// contexts. Its cudarc event belongs to the sender, so pass only bounded
// subslices to memcpy and use each stage's own explicit stream fence.
struct Relay {
    memory: PinnedHostSlice<f32>,
    next: usize,
}

impl Relay {
    fn new(d: &Device, width: usize) -> io::Result<Option<Self>> {
        let len = width
            .checked_mul(2 * PANEL)
            .filter(|&n| n > 0 && n <= isize::MAX as usize / 4)
            .ok_or_else(|| error("invalid relay extent"))?;
        // SAFETY: initialize every element before forming any typed slice.
        let allocated = unsafe {
            d.context()
                .alloc_pinned_with_flags::<f32>(len, sys::CU_MEMHOSTALLOC_PORTABLE)
        };
        let mut memory = match allocated {
            Ok(memory) => memory,
            Err(DriverError(
                sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
                | sys::CUresult::CUDA_ERROR_NOT_SUPPORTED
                | sys::CUresult::CUDA_ERROR_OPERATING_SYSTEM,
            )) => return Ok(None),
            Err(e) => return Err(error(e)),
        };
        // SAFETY: the fresh allocation is exclusive, covers len f32 values,
        // and all-zero bytes are valid f32. No copy has been submitted.
        unsafe {
            memory.as_mut_ptr().map_err(error)?.write_bytes(0, len);
        }
        Ok(Some(Self { memory, next: 0 }))
    }

    fn lease(&mut self, values: usize) -> io::Result<&mut [f32]> {
        let stride = self.memory.len() / 2;
        if values == 0 || values > stride {
            return Err(error("invalid relay panel"));
        }
        let start = self.next;
        self.next = stride - start;
        Ok(&mut self.memory.as_mut_slice().map_err(error)?[start..start + values])
    }
}

pub(crate) struct Stage<'a> {
    // Drop graph executables before releasing any referenced kernel or buffer.
    graphs: RefCell<Option<graph::Cache>>,
    relay: Option<RefCell<Relay>>,
    device: &'a Device,
    blocks: Vec<Block>,
    final_norm: Option<CudaSlice<f32>>,
    functions: Kernels,
    buffers: RefCell<Buffers>,
    kv_limit: usize,
    width: usize,
}

fn grid(x: usize, y: usize, threads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x as u32, y as u32, 1),
        block_dim: (threads as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl<'a> Stage<'a> {
    pub(crate) fn body_bytes(layers: &[Layer<'_>], final_norm: Option<&[f32]>) -> usize {
        layers
            .iter()
            .map(|l| {
                [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]
                    .iter()
                    .map(|m| m.data.len())
                    .sum::<usize>()
                    + 4 * (l.norm.len() + l.post.len() + 256 + (l.mix.len() * 4).max(1))
            })
            .sum::<usize>()
            + final_norm.map_or(0, |v| 4 * v.len())
    }
    fn query_buffer(c: &Config, gguf: bool) -> usize {
        let query = c.num_attention_heads * 128;
        if gguf {
            query.max(c.intermediate_size)
        } else {
            query
        }
    }
    pub(crate) fn workspace(c: &Config, gguf: bool) -> usize {
        4 * PANEL
            * (2 * c.hidden_size
                + c.num_attention_heads * 128
                + Self::query_buffer(c, gguf)
                + 2 * c.kv_width()
                + c.intermediate_size
                + 128)
            + 8 * (1 + c.max_position_embeddings.div_ceil(PAGE))
    }
    pub(crate) fn supports(c: &Config) -> bool {
        c.dim() == 128
            && c.num_attention_heads <= 128
            && c.num_attention_heads / c.num_key_value_heads <= 4
            && c.max_position_embeddings <= 1 << 20
    }
    pub(crate) fn fits(
        d: &Device,
        c: &Config,
        layers: &[Layer<'_>],
        final_norm: Option<&[f32]>,
        head: usize,
    ) -> bool {
        if !Self::supports(c) || layers.is_empty() {
            return false;
        }
        let weights = Self::body_bytes(layers, final_norm) + head;
        weights <= d.limit
            && weights
                + Self::base_reserve(c, head, layers[0].q.compact.is_none())
                + layers.len() * 4 * PAGE * c.kv_width()
                <= d.heap_limit
    }
    pub(crate) fn reserve(c: &Config, head: usize) -> usize {
        Self::base_reserve(c, head, false) + Self::graph_reserve()
    }
    pub(crate) fn reserve_gguf(c: &Config, head: usize) -> usize {
        Self::base_reserve(c, head, true) + Self::graph_reserve()
    }
    fn graph_reserve() -> usize {
        if graph::requested() {
            graph::RESERVE
        } else {
            0
        }
    }
    fn base_reserve(c: &Config, head: usize, gguf: bool) -> usize {
        // Includes the largest all-scores panel and ranking workspace.
        Self::workspace(c, gguf)
            + (16 << 20)
            + if head > 0 {
                4 * PANEL * (c.vocab_size + c.hidden_size)
            } else {
                0
            }
    }
    pub(crate) fn new(
        d: &'a Device,
        c: &Config,
        layers: &[Layer<'_>],
        final_norm: Option<&[f32]>,
        head: usize,
    ) -> io::Result<Self> {
        if !Self::fits(d, c, layers, final_norm, head) {
            return Err(error(
                "resident CUDA stage does not fit this geometry or device budget",
            ));
        }
        let gguf = layers[0].q.compact.is_none();
        let stream = &d.stream;
        let module = d
            .context()
            .load_module(Ptx::from_src(IMAGE))
            .map_err(error)?;
        let load = |s: &str| module.load_function(s).map_err(error);
        let functions = Kernels {
            normalize: load("normalize")?,
            rotary: load("rotary")?,
            attend: load("attend")?,
            residual: load("add_residual")?,
            residual_normalize: load("residual_normalize")?,
            project: PanelKernels::load(&module, "project")?,
            qkv: PanelKernels::load(&module, "qkv")?,
            gated: PanelKernels::load(&module, "gated")?,
            gguf_gate: if gguf {
                Some(
                    d.context()
                        .load_module(Ptx::from_src(include_str!("../../kernels/gguf_gate.ptx")))
                        .and_then(|m| m.load_function("gguf_gate"))
                        .map_err(error)?,
                )
            } else {
                None
            },
        };
        let copy = |v: &[f32]| stream.clone_htod(v).map_err(error);
        let mut blocks = Vec::with_capacity(layers.len());
        for l in layers {
            blocks.push(Block {
                q: Projection::load(d, &l.q)?,
                k: Projection::load(d, &l.k)?,
                v: Projection::load(d, &l.v)?,
                o: Projection::load(d, &l.o)?,
                gate: Projection::load(d, &l.gate)?,
                up: Projection::load(d, &l.up)?,
                down: Projection::load(d, &l.down)?,
                norm: copy(&l.norm)?,
                post: copy(&l.post)?,
                qn: copy(l.q_norm.as_deref().ok_or_else(|| error("missing Q norm"))?)?,
                kn: copy(l.k_norm.as_deref().ok_or_else(|| error("missing K norm"))?)?,
                mix: copy(if l.mix.is_empty() {
                    &[0.]
                } else {
                    l.mix.as_flattened()
                })?,
                has_mix: i32::from(!l.mix.is_empty()),
            });
        }
        let f = |width: usize| stream.alloc_zeros::<f32>(PANEL * width).map_err(error);
        let buffers = RefCell::new(Buffers {
            x: f(c.hidden_size)?,
            y: f(c.hidden_size)?,
            q: f(Self::query_buffer(c, gguf))?,
            attended: f(c.num_attention_heads * 128)?,
            k: f(c.kv_width())?,
            v: f(c.kv_width())?,
            gate: f(c.intermediate_size)?,
            phases: f(128)?,
            table: stream
                .alloc_zeros(1 + c.max_position_embeddings.div_ceil(PAGE))
                .map_err(error)?,
        });
        let body = Self::body_bytes(layers, final_norm);
        let final_norm = final_norm.map(copy).transpose()?;
        stream.synchronize().map_err(error)?;
        let relay = if final_norm.is_none() {
            Relay::new(d, c.hidden_size)?
        } else {
            None
        };
        let mut mem = d.memory.borrow_mut();
        mem.stats.dense_relay_pinned_bytes = relay.as_ref().map_or(0, |s| s.memory.num_bytes());
        mem.stats.weight_upload_bytes += body as u64;
        mem.stats.resident_body_bytes = body;
        mem.stats.dense_workspace_bytes = Self::workspace(c, gguf);
        let mut kv_limit = d.heap_limit - body - head - Self::base_reserve(c, head, gguf);
        let mut graphs = None;
        if graph::requested() {
            let reserve = if gguf {
                Self::reserve_gguf(c, head)
            } else {
                Self::reserve(c, head)
            };
            if d.heap_limit - body - head >= reserve + layers.len() * 4 * PAGE * c.kv_width() {
                graphs = graph::Cache::new(d, layers.len());
            }
            if graphs.is_some() {
                kv_limit -= graph::RESERVE;
                mem.stats.dense_graph_reserve_bytes = graph::RESERVE;
            } else {
                mem.stats.dense_graph_fallbacks += 1;
            }
        }
        Ok(Self {
            graphs: RefCell::new(graphs),
            relay: relay.map(RefCell::new),
            device: d,
            blocks,
            final_norm,
            functions,
            buffers,
            kv_limit,
            width: c.kv_width(),
        })
    }
    #[cfg(test)]
    pub(crate) fn reject_capture_for_test(&mut self) {
        self.graphs.get_mut().as_mut().unwrap().reject_capture = true;
    }

    #[cfg(test)]
    pub(crate) fn pageable_relay_for_test(&mut self) {
        self.relay = None;
        self.device
            .memory
            .borrow_mut()
            .stats
            .dense_relay_pinned_bytes = 0;
    }

    pub(crate) fn capacity(&self) -> (usize, usize) {
        (self.kv_limit, self.blocks.len() * PAGE * self.width * 4)
    }
    pub(crate) fn empty(&self) -> Pages {
        Pages {
            bundles: vec![],
            width: self.width,
            layers: self.blocks.len(),
        }
    }
    fn allocate(
        &self,
        init: impl FnOnce(usize) -> io::Result<CudaSlice<u8>>,
    ) -> io::Result<Bundle> {
        let (limit, bytes) = self.capacity();
        let owner = self.device.pages.clone();
        if owner.current() + bytes > limit {
            return Err(error(format!(
                "resident KV needs another {bytes} bytes, {} bytes free",
                limit.saturating_sub(owner.current())
            )));
        }
        let data = init(bytes)?;
        debug_assert_eq!(data.len(), bytes);
        let current = owner.current.fetch_add(bytes, Relaxed) + bytes;
        owner.peak.fetch_max(current, Relaxed);
        Ok(Bundle { data, owner })
    }
    pub(crate) fn restore(&self, len: usize, tail: &mut &[u8]) -> io::Result<Pages> {
        let stride = self.width * 2;
        let (source, rest) = tail
            .split_at_checked(len * stride * 2 * self.blocks.len())
            .ok_or_else(|| error("truncated CUDA checkpoint"))?;
        let pages = self.read_bundles(len, |pos, valid, bytes| {
            for (j, block) in bytes.chunks_exact_mut(valid).enumerate() {
                let begin = (j * len + pos) * stride;
                block.copy_from_slice(&source[begin..begin + valid]);
            }
            Ok(())
        })?;
        *tail = rest;
        Ok(pages)
    }

    pub(crate) fn read_bundles(
        &self,
        len: usize,
        mut read: impl FnMut(usize, usize, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<Pages> {
        let mut pages = self.empty();
        let mut host = vec![0u8; self.capacity().1];
        let stride = PAGE * self.width * 2;
        for pos in (0..len).step_by(PAGE) {
            let valid = (len - pos).min(PAGE) * self.width * 2;
            let blocks = 2 * self.blocks.len();
            read(pos, valid, &mut host[..blocks * valid])?;
            if valid < stride {
                // Inverse of visit. Expand from the end so no incoming
                // bytes are overwritten. Never carry stale page slack.
                for j in (0..blocks).rev() {
                    host.copy_within(j * valid..(j + 1) * valid, j * stride);
                    host[j * stride + valid..(j + 1) * stride].fill(0);
                }
            }
            let page = self.allocate(|_| self.device.stream.clone_htod(&host).map_err(error))?;
            pages.bundles.push(Arc::new(page));
        }
        self.device.stream.synchronize().map_err(error)?;
        Ok(pages)
    }
    fn append(&self, pages: &mut Pages, pos: usize, n: usize) -> io::Result<Vec<u64>> {
        let d = self.device;
        if pages.width != self.width
            || pages.layers != self.blocks.len()
            || pages.bundles.len() != pos.div_ceil(PAGE)
            || pages
                .bundles
                .first()
                .is_some_and(|p| !Arc::ptr_eq(&p.owner, &d.pages))
        {
            return Err(error(
                "stale CUDA page owner or extent, restore from a checkpoint",
            ));
        }
        if !pos.is_multiple_of(PAGE) {
            let tail = pages.bundles.last_mut().unwrap();
            if Arc::strong_count(tail) > 1 {
                let private = self.allocate(|_| tail.data.try_clone().map_err(error))?;
                d.memory.borrow_mut().stats.kv_copy_bytes += tail.data.len() as u64;
                *tail = Arc::new(private);
            }
        }
        while pages.bundles.len() < (pos + n).div_ceil(PAGE) {
            let page = self.allocate(|bytes| d.stream.alloc_zeros(bytes).map_err(error))?;
            pages.bundles.push(Arc::new(page));
        }
        // A private tail is the only previously allocated bundle that kernels
        // can write. All bundles remain leased until the stage fence.
        let mut descriptor = Vec::with_capacity(1 + pages.bundles.len());
        descriptor.push(pos as u64 | (((pos + n) as u64) << 32));
        descriptor.extend(pages.bundles.iter().map(|p| p.data.device_ptr(&d.stream).0));
        Ok(descriptor)
    }
}

impl Stage<'_> {
    /// Both copies and the consuming stage finish before the slot is
    /// released. A submission error propagates without repeating KV writes.
    pub(crate) fn handoff(
        &self,
        c: &Config,
        pages: &mut Pages,
        pos: usize,
        x: &[f32],
        phases: &[f32],
        receive: impl FnOnce(&[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<Vec<f32>> {
        let Some(relay) = &self.relay else {
            let intermediate = self.run(c, pages, pos, x, phases, true)?;
            let output = receive(&intermediate)?;
            self.device.memory.borrow_mut().stats.dense_relay_fallbacks += 1;
            return Ok(output);
        };
        let mut relay = relay.try_borrow_mut().map_err(error)?;
        let slot = relay.lease(x.len())?;
        self.run_to(c, pages, pos, x, phases, true, |st, out| {
            st.memcpy_dtoh(&out, slot)
        })?;
        let output = receive(slot)?;
        let stats = &mut self.device.memory.borrow_mut().stats;
        stats.dense_relay_panels += 1;
        stats.dense_relay_bytes += std::mem::size_of_val(slot) as u64;
        Ok(output)
    }

    pub(crate) fn run(
        &self,
        c: &Config,
        pages: &mut Pages,
        pos: usize,
        x: &[f32],
        phases: &[f32],
        all: bool,
    ) -> io::Result<Vec<f32>> {
        self.run_to(c, pages, pos, x, phases, all, |st, out| st.clone_dtoh(&out))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_to<T>(
        &self,
        c: &Config,
        pages: &mut Pages,
        pos: usize,
        x: &[f32],
        phases: &[f32],
        all: bool,
        download: impl FnOnce(&Arc<CudaStream>, CudaView<'_, f32>) -> Result<T, DriverError>,
    ) -> io::Result<T> {
        let width = c.hidden_size;
        let n = x.len() / width;
        if n == 0
            || n > PANEL
            || x.len() != n * width
            || phases.len() != n * 128
            || pos
                .checked_add(n)
                .is_none_or(|end| end > c.max_position_embeddings)
        {
            return Err(error("invalid resident panel"));
        }
        let d = self.device;
        let st = &d.stream;
        let mut buffers = self.buffers.borrow_mut();
        let b = &mut *buffers;
        let descriptor = self.append(pages, pos, n)?;
        let live = if !all && self.final_norm.is_some() {
            1
        } else {
            n
        };
        let shape = Shape { rows: n, live };
        let mut mem = d.memory.borrow_mut();
        let stats = &mut mem.stats;
        // The synchronous stage boundary also fences failed submissions.
        // The descriptor and all its page leases stay alive through the fence.
        let result = (|| -> io::Result<T> {
            st.memcpy_htod(&descriptor, &mut b.table).map_err(error)?;
            st.memcpy_htod(x, &mut b.x).map_err(error)?;
            st.memcpy_htod(phases, &mut b.phases).map_err(error)?;
            stats.activation_upload_bytes +=
                (4 * (x.len() + phases.len()) + 8 * descriptor.len()) as u64;
            let mut graphs = self.graphs.borrow_mut();
            let launched = if let Some(cache) = graphs.as_mut() {
                cache.launch(shape, stats, |stream, work| {
                    self.body(c, b, shape, stream, work)
                })?
            } else {
                false
            };
            if !launched {
                if graphs.take().is_some() {
                    stats.dense_graph_fallbacks += 1;
                }
                self.body(c, b, shape, st, stats)?;
            }
            let out = if self.final_norm.is_some() {
                &b.y
            } else {
                &b.x
            };
            download(st, out.slice(..live * width)).map_err(error)
        })();
        st.synchronize().map_err(error)?;
        let host = result?;
        stats.result_download_bytes += (live * width * 4) as u64;
        stats.dense_stage_panels += 1;
        Ok(host)
    }

    // Only fixed stage addresses, immutable geometry and exact row liveness
    // are captured. Position, valid extent and KV addresses come from b.table.
    fn body(
        &self,
        c: &Config,
        b: &mut Buffers,
        shape: Shape,
        st: &CudaStream,
        stats: &mut DeviceStats,
    ) -> io::Result<()> {
        let width = c.hidden_size;
        let n = shape.rows;
        let qh = c.num_attention_heads;
        let kh = c.num_key_value_heads;
        let group = qh / kh;
        let eps = c.rms_norm_eps;
        let f = &self.functions;
        let projections = stats.launches;
        // Only the first normalization has no preceding local residual.
        // SAFETY: nonempty stage, n full rows, one 128-thread CTA per row.
        unsafe {
            st.launch_builder(&f.normalize)
                .arg(&b.x)
                .arg(&self.blocks[0].norm)
                .arg(&mut b.y)
                .arg(&(width as i32))
                .arg(&eps)
                .launch(grid(n, 1, 128))
        }
        .map_err(error)?;
        stats.dense_body_launches += 1;
        let mut live = n;
        let mut offset = 0;
        for (i, l) in self.blocks.iter().enumerate() {
            if shape.live != n && i + 1 == self.blocks.len() {
                live = 1;
                offset = (n - 1) * width;
            }
            let skip = n - live;
            if f.gguf_gate.is_some() {
                l.q.run(&f.project, st, b.y.slice(offset..), &mut b.q, live, stats)?;
                l.k.run(&f.project, st, b.y.slice(..), &mut b.k, n, stats)?;
                l.v.run(&f.project, st, b.y.slice(..), &mut b.v, n, stats)?;
            } else {
                // SAFETY: Q/K/V have a common checked FP4 input width and stride.
                // Only Q skips rows. K and V must append the whole causal window.
                let rows = (l.q.rows + l.k.rows + l.v.rows) as usize;
                unsafe {
                    st.launch_builder(f.qkv.select(n))
                        .arg(&l.q.weights)
                        .arg(&l.k.weights)
                        .arg(&l.v.weights)
                        .arg(&b.y)
                        .arg(&mut b.q)
                        .arg(&mut b.k)
                        .arg(&mut b.v)
                        .arg(&l.q.width)
                        .arg(&l.q.stride)
                        .arg(&l.q.rows)
                        .arg(&l.k.rows)
                        .arg(&l.q.scale)
                        .arg(&l.k.scale)
                        .arg(&l.v.scale)
                        .arg(&(n as i32))
                        .arg(&(skip as i32))
                        .launch(grid(rows.div_ceil(4), 1, 128))
                }
                .map_err(error)?;
                stats.launches += 1;
                stats.projected_weight_bytes +=
                    (l.q.weights.len() + l.k.weights.len() + l.v.weights.len()) as u64;
            }
            // SAFETY: append installed the checked stage table before these
            // launches. Absolute positions are bounded by the context limit.
            // Q writes are disjoint from K,V. The causal limit for row r is
            // pos + skip + r inclusive, independent of all later panel rows.
            unsafe {
                st.launch_builder(&f.rotary)
                    .arg(&mut b.q)
                    .arg(&b.k)
                    .arg(&b.v)
                    .arg(&l.qn)
                    .arg(&l.kn)
                    .arg(&b.phases)
                    .arg(&b.table)
                    .arg(&(i as i32))
                    .arg(&(qh as i32))
                    .arg(&(kh as i32))
                    .arg(&(skip as i32))
                    .arg(&eps)
                    .launch(grid(qh + kh, n, 128))
                    .map_err(error)?;
                st.launch_builder(&f.attend)
                    .arg(&b.q)
                    .arg(&b.table)
                    .arg(&mut b.attended)
                    .arg(&(i as i32))
                    .arg(&(skip as i32))
                    .arg(&(kh as i32))
                    .arg(&(group as i32))
                    .launch(grid(kh, live.div_ceil(5), group * 32 * live.min(5)))
                    .map_err(error)?;
            }
            stats.attention_launches += 1;
            stats.dense_body_launches += 2; // rotary and attention
            // Q/K/V have consumed the normalized input. O and down can both
            // write their deltas to y before normalization replaces them.
            l.o.run(&f.project, st, b.attended.slice(..), &mut b.y, live, stats)?;
            let residual = |x: &mut CudaSlice<f32>,
                            y: &mut CudaSlice<f32>,
                            norm: Option<&CudaSlice<f32>>|
             -> io::Result<()> {
                // SAFETY: x holds the entire panel. Projection output in y is
                // compact even when only the last row survives the final block.
                unsafe {
                    if let Some(norm) = norm {
                        st.launch_builder(&f.residual_normalize)
                            .arg(&mut x.slice_mut(offset..))
                            .arg(y)
                            .arg(norm)
                            .arg(&(width as i32))
                            .arg(&eps)
                            .launch(grid(live, 1, 128))
                    } else {
                        // Relay the raw residual at a device boundary.
                        let count = live * width;
                        st.launch_builder(&f.residual)
                            .arg(&mut x.slice_mut(offset..))
                            .arg(&*y)
                            .arg(&(count as i32))
                            .launch(grid(count.div_ceil(128), 1, 128))
                    }
                }
                .map_err(error)?;
                Ok(())
            };
            residual(&mut b.x, &mut b.y, Some(&l.post))?;
            stats.dense_body_launches += 1;
            if let Some(gate) = &f.gguf_gate {
                // Attention was the last reader of Q. Reuse the enlarged
                // query buffer for up on this ordered stage stream.
                l.gate
                    .run(&f.project, st, b.y.slice(..), &mut b.gate, live, stats)?;
                l.up.run(&f.project, st, b.y.slice(..), &mut b.q, live, stats)?;
                let count = live * c.intermediate_size;
                // SAFETY: both projected rows have the same checked extent.
                unsafe {
                    st.launch_builder(gate)
                        .arg(&mut b.gate)
                        .arg(&b.q)
                        .arg(&(count as i32))
                        .launch(grid(count.div_ceil(128), 1, 128))
                }
                .map_err(error)?;
                stats.dense_body_launches += 1;
            } else {
                // SAFETY: gate/up share checked geometry. Each warp consumes one
                // coefficient tuple, writing only the resulting BF16-rounded row.
                unsafe {
                    st.launch_builder(f.gated.select(live))
                        .arg(&l.gate.weights)
                        .arg(&l.up.weights)
                        .arg(&b.y)
                        .arg(&mut b.gate)
                        .arg(&l.gate.width)
                        .arg(&l.gate.stride)
                        .arg(&l.gate.rows)
                        .arg(&l.gate.scale)
                        .arg(&l.up.scale)
                        .arg(&(live as i32))
                        .arg(&l.mix)
                        .arg(&l.has_mix)
                        .launch(grid(c.intermediate_size.div_ceil(4), 1, 128))
                }
                .map_err(error)?;
                stats.launches += 1;
                stats.projected_weight_bytes += (l.gate.weights.len() + l.up.weights.len()) as u64;
            }
            l.down
                .run(&f.project, st, b.gate.slice(..), &mut b.y, live, stats)?;
            let next = self
                .blocks
                .get(i + 1)
                .map(|next| &next.norm)
                .or(self.final_norm.as_ref());
            residual(&mut b.x, &mut b.y, next)?;
            stats.dense_body_launches += 1;
        }
        stats.dense_body_launches += stats.launches - projections;
        Ok(())
    }
}

#[test]
#[ignore = "requires CUDA"]
fn resident_fp4_matches_rust_dot_bits() {
    // A 54-byte stride, partial last block of warps, all signed digits
    // and every valid E4M3 scale including zero and subnormals.
    let (width, rows, stride) = (96, 23, 54);
    let mut bytes = vec![0u8; rows * stride];
    for (i, block) in bytes.chunks_exact_mut(9).enumerate() {
        block[0] = (i % 127) as u8;
        for j in 0..8 {
            block[j + 1] = (i + j) as u8 ^ (j as u8 * 17);
        }
    }
    let scale = 0.0151;
    let x = (0..width * PANEL)
        .map(|i| ((i * 37 % 151) as f32 - 75.) / 67.)
        .collect::<Vec<_>>();
    let expected = x
        .chunks_exact(width)
        .flat_map(|row| crate::pack::quant::project(&bytes, FP4, scale, stride, row))
        .map(f32::to_bits)
        .collect::<Vec<_>>();
    let d = Device::new(0, 64 << 20).unwrap();
    let module = d.context().load_module(Ptx::from_src(IMAGE)).unwrap();
    let kernel = PanelKernels::load(&module, "project").unwrap();
    let st = &d.stream;
    let projection = Projection {
        weights: st.clone_htod(&bytes).unwrap(),
        rows: rows as i32,
        width: width as i32,
        stride: stride as i32,
        scale,
        gguf: None,
    };
    let x = st.clone_htod(&x).unwrap();
    for n in [1, 3, 5, 16] {
        let mut out = st.alloc_zeros(rows * n).unwrap();
        projection
            .run(
                &kernel,
                st,
                x.slice(..width * n),
                &mut out,
                n,
                &mut DeviceStats::default(),
            )
            .unwrap();
        let values = st.clone_dtoh(&out).unwrap();
        st.synchronize().unwrap();
        let bits = values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits, expected[..rows * n]);
    }
}
