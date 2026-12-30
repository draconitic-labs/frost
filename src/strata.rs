//! Strata v3 admission and execution. The immutable file is shared with one read-ahead worker.
mod load;
use crate::{
    device::{Device, PreparedMatrix},
    engine::Result,
};
use ::strata::{
    ebp::{FloatFmt, decode_chunk_bytes},
    format::{Codec, Entry, Strata},
    num::DType,
};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum LoadOrder {
    Pipeline,
    Ordered,
    Barrier,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Packing {
    Dense,
    Compact,
}
#[derive(Clone, Debug)]
pub struct PrefixOptions {
    pub file: PathBuf,
    pub depth: usize,
    pub order: LoadOrder,
    pub packing: Packing,
    pub tensor_depth: Vec<(String, usize)>,
}
impl PrefixOptions {
    fn depth_for(&self, e: &Entry) -> usize {
        self.tensor_depth
            .iter()
            .find(|(s, _)| e.name.contains(s))
            .map_or(self.depth, |(_, d)| *d)
    }
}
#[derive(Clone, Default, Serialize)]
pub struct StorageStats {
    pub read_payload_bytes: u64,
    pub resident_weight_bytes: usize,
    pub peak_preparation_device_bytes: usize,
    pub preparation_host_budget_bytes: usize,
    pub preparation_pinned_host_bytes: usize,
    pub raw_exception_blocks: usize,
    pub dense_matrices: usize,
    pub compact_matrices: usize,
    pub worker_ms: f64,
    pub wait_ms: f64,
    pub first_projection_start_ms: Option<f64>,
    pub first_projection_end_ms: Option<f64>,
    pub last_matrix_ready_ms: f64,
    pub embedding_chunk_bytes: u64,
    pub resident_embedding_rows: u64,
}
struct Runtime {
    start: Option<Instant>,
    worker: Option<JoinHandle<()>>,
    staging: load::Staging,
    rx: Option<mpsc::Receiver<Message>>,
    matrices: HashMap<usize, PreparedMatrix>,
    stats: StorageStats,
    expected: usize,
    failed: Option<String>,
}
impl Runtime {
    fn receive(&mut self) -> Result<()> {
        match self.rx.as_ref().unwrap().recv() {
            Ok(Ok((i, m, mut stats))) => {
                stats.wait_ms = self.stats.wait_ms;
                stats.first_projection_start_ms = self.stats.first_projection_start_ms;
                stats.first_projection_end_ms = self.stats.first_projection_end_ms;
                stats.embedding_chunk_bytes = self.stats.embedding_chunk_bytes;
                stats.resident_embedding_rows = self.stats.resident_embedding_rows;
                self.stats = stats;
                self.matrices.insert(i, m);
            }
            other => {
                let msg = match other {
                    Ok(Err(e)) => e,
                    _ => "Strata worker stopped before admission completed".to_owned(),
                };
                self.failed = Some(msg.clone());
                return Err(msg.into());
            }
        }
        Ok(())
    }
}
type Message = std::result::Result<(usize, PreparedMatrix, StorageStats), String>;
pub(crate) struct Store {
    pub file: Arc<Strata>,
    _handle: std::fs::File,
    path: PathBuf,
    options: PrefixOptions,
    ordinal: usize,
    runtime: RefCell<Runtime>,
}
impl Store {
    pub fn open(handle: std::fs::File, options: PrefixOptions, ordinal: usize) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let path = PathBuf::from(format!("/proc/self/fd/{}", handle.as_raw_fd()));
        let mapped = ::strata::sys::Mmap::map_file(&handle, false)?;
        let file = Arc::new(Strata::from_backing(::strata::format::Backing::Map(
            mapped,
        ))?);
        if options.depth == 0 || options.depth > file.available_layers() {
            return Err("invalid Strata prefix depth".into());
        }
        for (fragment, depth) in &options.tensor_depth {
            if fragment.is_empty()
                || *depth == 0
                || *depth > file.available_layers()
                || !file.entries.iter().any(|e| e.name.contains(fragment))
            {
                return Err("tensor depth rule has an unknown group or invalid depth".into());
            }
        }
        if options.order == LoadOrder::Pipeline
            && (!options.tensor_depth.is_empty() || options.packing != Packing::Dense)
        {
            return Err("the storage library pipeline produces dense BF16".into());
        }
        // Validate the tensor directory and every chunk extent before handing the image to a kernel.
        let mut names = std::collections::HashSet::new();
        for e in &file.entries {
            if !names.insert(&e.name)
                || e.dtype != DType::BF16
                || e.shape.is_empty()
                || e.shape.contains(&0)
            {
                return Err("expected distinct nonempty BF16 tensors".into());
            }
            let count = e
                .shape
                .iter()
                .try_fold(1u64, |a, &b| a.checked_mul(b))
                .ok_or("tensor size overflow")?;
            if count > i32::MAX as u64 {
                return Err("tensor exceeds kernel index range".into());
            }
            if !file.plans.contains_key(e.dtype.st_name()) {
                return Err("missing Strata precision plan".into());
            }
            let plan = file.tensor_plan(e);
            plan.validate(FloatFmt::of(e.dtype).unwrap())
                .map_err(std::io::Error::other)?;
            if plan.seg == 0 || plan.chunk == 0 || plan.chunk.div_ceil(plan.seg) > 1024 {
                return Err("unsupported Strata chunk geometry".into());
            }
            let layers = if e.codec == Codec::Raw {
                1
            } else {
                options.depth_for(e).min(plan.layers())
            };
            if e.segments.len() < layers {
                return Err("missing prefix segments".into());
            }
            for (l, &(off, n)) in e.segments[..layers].iter().enumerate() {
                if off.checked_add(n).is_none_or(|v| v > file.layers[l].1) {
                    return Err("segment outside precision layer".into());
                }
                let data = segment(&file, e, l)?;
                if e.codec == Codec::Raw {
                    if n != count * 2 {
                        return Err("raw tensor extent mismatch".into());
                    }
                    continue;
                }
                let header = (count as usize).div_ceil(plan.chunk) * 4;
                let table = data.get(..header).ok_or("truncated chunk table")?;
                let end = table.as_chunks::<4>().0.iter().try_fold(header, |a, &b| {
                    a.checked_add(u32::from_le_bytes(b) as usize)
                });
                if end != Some(data.len()) {
                    return Err("invalid chunk extents".into());
                }
            }
        }
        Ok(Self {
            file,
            _handle: handle,
            path,
            options,
            ordinal,
            runtime: RefCell::new(Runtime {
                start: None,
                worker: None,
                staging: load::Staging::default(),
                rx: None,
                matrices: HashMap::new(),
                stats: StorageStats::default(),
                expected: 0,
                failed: None,
            }),
        })
    }
    pub fn index(&self, name: &str, shape: &[usize]) -> Result<usize> {
        self.file
            .entries
            .iter()
            .position(|e| {
                e.name == name && e.shape.iter().copied().eq(shape.iter().map(|&s| s as u64))
            })
            .ok_or_else(|| format!("missing or incompatible Strata tensor {name}").into())
    }
    pub fn norm(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let e = &self.file.entries[self.index(name, &[n])?];
        let mut bytes = vec![0; 2 * n];
        self.file
            .read_into(e, Some(self.options.depth_for(e)), &mut bytes)?;
        Ok(expand(&bytes))
    }
    pub(crate) fn staging(&self) -> (usize, usize) {
        let r = self.runtime.borrow();
        if r.worker.as_ref().is_some_and(|w| !w.is_finished()) {
            (r.staging.host, r.staging.pinned)
        } else {
            (0, 0)
        }
    }

    pub(crate) fn device_reservation(&self, configured: usize) -> usize {
        let r = self.runtime.borrow();
        if r.matrices.len() == r.expected && r.worker.as_ref().is_none_or(JoinHandle::is_finished) {
            r.stats.resident_weight_bytes
        } else {
            r.staging.maximum.min(configured)
        }
    }

    pub(crate) fn start(
        &self,
        device: &Device,
        schedule: Vec<usize>,
        workspace: (usize, usize),
        pool: &crate::engine::LoadPool<'_>,
    ) -> Result<()> {
        let mut r = self.runtime.borrow_mut();
        if r.start.is_some() {
            return Ok(());
        }
        let (tx, rx) = mpsc::channel();
        let file = self.file.clone();
        r.expected = schedule.len();
        let options = self.options.clone();
        let (path, ordinal, limit) = (self.path.clone(), self.ordinal, device.hybrid_limits().1);
        let buffers = load::staging(&file, &schedule, &options);
        if buffers.minimum > limit {
            return Err(format!(
                "Strata preparation exceeds the device budget ({} required, {limit} available)",
                buffers.minimum
            )
            .into());
        }
        pool.check_host(workspace.0 + buffers.host, buffers.pinned)?;
        let mut peak = buffers.maximum.min(limit);
        if peak > buffers.minimum {
            let available = pool.available_cuda(device)?;
            peak = peak
                .min(available.saturating_sub(workspace.1))
                .max(buffers.minimum);
        }
        pool.make_room([(device, peak + workspace.1, peak)])?;
        r.staging = buffers;
        let ctx = device.context().clone();
        let start = Instant::now();
        r.worker = Some(
            std::thread::Builder::new()
                .name("strata-admission".into())
                .spawn(move || {
                    let result = load::prepare(
                        file, schedule, &options, &path, ordinal, peak, buffers, ctx, &tx, start,
                    );
                    if let Err(e) = result {
                        let _ = tx.send(Err(e.to_string()));
                    }
                })?,
        );
        r.start = Some(start);
        r.rx = Some(rx);
        if peak < buffers.maximum {
            // Under a tight compact grant, exceptions can still decide the
            // outcome. Keep this handle private until every matrix fits.
            while r.matrices.len() < r.expected {
                r.receive()?;
            }
            r.worker
                .take()
                .unwrap()
                .join()
                .map_err(|_| "Strata worker failed")?;
        }
        Ok(())
    }
    pub fn row(&self, id: usize, row: usize, device: &Device) -> Result<Vec<f32>> {
        let e = &self.file.entries[id];
        let width = e.shape[1] as usize;
        if row >= e.shape[0] as usize {
            return Err("embedding row outside table".into());
        }
        {
            let mut state = self.runtime.borrow_mut();
            if let Some(matrix) = state.matrices.get(&id) {
                let result = device.embedding_row(matrix, row, width)?;
                state.stats.resident_embedding_rows += 1;
                return Ok(result);
            }
        }
        if e.codec == Codec::Raw {
            return Ok(expand(
                &segment(&self.file, e, 0)?[2 * row * width..2 * (row + 1) * width],
            ));
        }
        let plan = self.file.tensor_plan(e);
        let n = e.numel() as usize;
        let first = row * width;
        let mut result = Vec::with_capacity(width);
        let mut read = 0;
        for c in first / plan.chunk..=(first + width - 1) / plan.chunk {
            let chunk_start = c * plan.chunk;
            let chunk_len = (n - chunk_start).min(plan.chunk);
            let mut parts = Vec::new();
            for l in 0..self.options.depth_for(e).min(plan.layers()) {
                let seg = segment(&self.file, e, l)?;
                let headers = n.div_ceil(plan.chunk) * 4;
                let at = headers
                    + seg[..4 * c]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| u32::from_le_bytes(*b) as usize)
                        .sum::<usize>();
                let len = u32::from_le_bytes(seg[4 * c..4 * c + 4].try_into()?) as usize;
                parts.push(&seg[at..at + len]);
                read += len as u64;
            }
            let mut bytes = vec![0; chunk_len * 2];
            decode_chunk_bytes(
                FloatFmt::of(e.dtype).unwrap(),
                &plan,
                &parts,
                chunk_len,
                &mut bytes,
            );
            let lo = first.saturating_sub(chunk_start);
            let hi = (first + width - chunk_start).min(chunk_len);
            result.extend(expand(&bytes[lo * 2..hi * 2]));
        }
        self.runtime.borrow_mut().stats.embedding_chunk_bytes += read;
        Ok(result)
    }
    pub fn project(&self, id: usize, device: &Device, x: &[f32]) -> Result<Vec<f32>> {
        let mut r = self.runtime.borrow_mut();
        if let Some(e) = &r.failed {
            return Err(e.clone().into());
        }
        let clock = Instant::now();
        while r.matrices.len() < r.expected
            && (self.options.order != LoadOrder::Ordered || !r.matrices.contains_key(&id))
        {
            r.receive()?;
        }
        r.stats.wait_ms += clock.elapsed().as_secs_f64() * 1000.;
        let start = r.start.unwrap();
        r.stats
            .first_projection_start_ms
            .get_or_insert_with(|| start.elapsed().as_secs_f64() * 1000.);
        let m = r
            .matrices
            .get(&id)
            .ok_or("matrix missing after admission")?;
        let mut output = vec![0.; self.file.entries[id].shape[0] as usize];
        device.project_prepared(m, x, &mut output)?;
        r.stats
            .first_projection_end_ms
            .get_or_insert_with(|| start.elapsed().as_secs_f64() * 1000.);
        Ok(output)
    }
    pub fn stats(&self) -> StorageStats {
        let r = self.runtime.borrow();
        StorageStats {
            preparation_host_budget_bytes: r.staging.host,
            preparation_pinned_host_bytes: r.staging.pinned,
            ..r.stats.clone()
        }
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        let r = self.runtime.get_mut();
        drop(r.rx.take());
        if let Some(t) = r.worker.take() {
            let _ = t.join();
        }
    }
}
fn expand(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&w| f32::from_bits(u32::from(u16::from_le_bytes(w)) << 16))
        .collect()
}
fn segment<'a>(s: &'a Strata, e: &Entry, l: usize) -> Result<&'a [u8]> {
    let (off, n) = e.segments[l];
    let at = s
        .data_start
        .checked_add(s.layers[l].0)
        .and_then(|v| v.checked_add(off))
        .ok_or("segment overflow")?;
    let end = at.checked_add(n).ok_or("segment overflow")?;
    s.data
        .get(at as usize..end as usize)
        .ok_or_else(|| "truncated Strata segment".into())
}
