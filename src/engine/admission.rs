//! Aggregate promises against the actual state heaps of one loaded program.
//! Every request can privately extend its partial page. A sealed page earns
//! credit only while the very same allocation is still held by two claims.
use super::{DenseFile, Files, Model, Numerical, Prepared, Request, Result};
use crate::decoder::{History, Rows};
use crate::device::{Device, dense::PAGE};
use crate::placement::{display_reserve, usable, uuid_name};
use memmap2::Mmap;
use std::{
    collections::{BTreeMap, HashSet},
    mem::size_of_val,
    path::Path,
    sync::Arc,
};

pub(crate) const CONTROL_PER_POSITION: usize = 32;

/// Prompt, history, emitted IDs, terminal hidden row and allocator slack.
pub(crate) fn control_bytes(width: usize, extent: usize) -> usize {
    CONTROL_PER_POSITION * extent + 4 * width + 4096
}

#[derive(Clone, Copy)]
pub struct Claim<'a> {
    pub state: Option<&'a Request>,
    pub extent: usize,
    pub idle: bool,
    pub host_extra: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Capacity {
    pub host: usize,
    pub cuda: Vec<usize>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Allocation {
    pub host: usize,
    pub cuda: Vec<usize>,
    pub shared_kv: usize,
    pub bridge: usize,
}

impl Capacity {
    pub fn limiting(&self, usage: &Allocation) -> Option<String> {
        if usage.host > self.host {
            return Some(format!(
                "host memory ({} required, {} available)",
                usage.host, self.host
            ));
        }
        if usage.cuda.len() != self.cuda.len() {
            return Some("incompatible stage count".into());
        }
        for (stage, (&required, &available)) in usage.cuda.iter().zip(&self.cuda).enumerate() {
            if required > available {
                return Some(format!(
                    "CUDA stage {stage} ({} required, {} available)",
                    required, available
                ));
            }
        }
        None
    }
}

impl Model {
    /// Return elastically borrowed memory before another loader observes
    /// device free space. Resident programs and live request KV stay put.
    pub fn release_weight_copies(&self, ordinal: Option<usize>) {
        let owner = self.inner.borrow_owner();
        for gpu in owner.device.iter().chain(owner.second.iter().map(|s| &s.1)) {
            if ordinal.is_none_or(|n| n == gpu.context().ordinal()) {
                gpu.release_weight_copies();
            }
        }
    }

    fn cuda_limits(&self) -> Vec<usize> {
        match self.inner.borrow_dependent() {
            Prepared::Dense { model, .. } => model.stages.iter().map(|s| s.capacity().0).collect(),
            Prepared::Qwen4 { model, .. } => model.cuda_capacity(),
        }
    }
    pub fn capacity(&self) -> Result<Capacity> {
        Ok(Capacity {
            host: crate::placement::host_limit()?,
            cuda: self.cuda_limits(),
        })
    }

    /// Additional grant for a private FP32 host fork. Offloaded matrices
    /// never live in request state. Vec::clone copies only initialized rows,
    /// without the source's reserved growth capacity.
    pub fn ordered_prefix_bytes(&self, r: &Request) -> Result<Option<usize>> {
        self.check(r)?;
        let Numerical::Dense(state) = &r.state else {
            return Ok(None);
        };
        let History::Host(layers) = &state.past else {
            return Ok(None);
        };
        let mut bytes = control_bytes(state.hidden.len(), r.tokens.len())
            .saturating_add(size_of_val(layers.as_slice()));
        for layer in layers {
            for rows in [&layer.keys, &layer.values] {
                let Rows::Source(values) = rows else {
                    return Ok(None);
                };
                bytes = bytes.saturating_add(size_of_val(values.as_slice()));
            }
        }
        Ok(Some(bytes))
    }

    pub fn allocation(&self, claims: &[Claim<'_>], snapshots: usize) -> Result<Allocation> {
        let prepared = self.inner.borrow_dependent();
        // One worker owns the numerical queue. Only one row panel, score
        // workspace and pair of host relay slots need to be live at a time.
        let split = self.inner.borrow_owner().second.is_some();
        let width = match prepared {
            Prepared::Dense { model, .. } => model.cfg.hidden_size,
            Prepared::Qwen4 { .. } => 4 * 2048,
        };
        let bridge = if split { 2 * 16 * width * 4 } else { 0 };
        // Direct callers, the service and pooled workers must see the same
        // resident host bytes. The pool separately limits the pinned subset.
        let mut usage = Allocation {
            host: snapshots
                .saturating_add(bridge + self.host_working_set + self.loader_staging().0)
                .saturating_add(
                    self.progressive_head_stats()
                        .map_or(0, |s| s.allocated_bytes),
                )
                .saturating_add(self.vulkan_stats().map_or(0, |s| s.host_heap_bytes)),
            cuda: match prepared {
                Prepared::Dense { model, .. } => vec![0; model.stages.len()],
                Prepared::Qwen4 { model, .. } => model.cuda_budget(0),
            },
            shared_kv: 0,
            bridge,
        };
        let mut seen = HashSet::new();
        let mut scratch = false;
        for &Claim {
            state,
            extent,
            idle,
            host_extra,
        } in claims
        {
            let filled = state.map_or(0, |s| s.tokens.len());
            if let Some(r) = state {
                self.check(r)?;
            }
            if filled > extent || extent > self.context_limit() || (idle && filled != extent) {
                return Err("invalid request extent for admission".into());
            }
            usage.host = usage
                .host
                .saturating_add(host_extra)
                .saturating_add(control_bytes(width, extent));
            match prepared {
                Prepared::Qwen4 { model, .. } => {
                    usage.host = usage.host.saturating_add(model.state_budget(extent));
                    for (used, cost) in usage.cuda.iter_mut().zip(model.cuda_budget(extent)) {
                        *used = used.saturating_add(cost);
                    }
                    if claims.len() > 1
                        && model.native()
                        && let Some(Numerical::Qwen4(s)) = state.map(|r| &r.state)
                    {
                        let (host, cuda) = model.shared_indexed(s, &mut seen);
                        usage.host -= host;
                        usage.shared_kv += host;
                        for (used, credit) in usage.cuda.iter_mut().zip(cuda) {
                            *used -= credit;
                            usage.shared_kv += credit;
                        }
                    }
                }
                Prepared::Dense { model, .. } if !model.uses_bf16_kv() => {
                    usage.host = usage.host.saturating_add(self.state_budget(extent));
                }
                Prepared::Dense { model, .. } => {
                    let pages = extent.div_ceil(PAGE);
                    let sealed = filled / PAGE;
                    let spare = usize::from(!idle && !scratch);
                    scratch |= !idle;
                    let past = match state.map(|r| &r.state) {
                        Some(Numerical::Dense(s)) => Some(&s.past),
                        None => None,
                        _ => return Err("incompatible dense lease".into()),
                    };
                    let layers = model.cfg.num_hidden_layers;
                    usage.host = usage.host.saturating_add(
                        (pages + 1) * crate::placement::page_overhead(layers, model.stages.len()),
                    );
                    if model.stages.is_empty() {
                        let bytes = PAGE * model.cfg.kv_width() * 2;
                        let mut shared = 0;
                        if let Some(History::Host(parts)) = past {
                            for part in parts {
                                for rows in [&part.keys, &part.values] {
                                    if let Rows::Packed(v) = rows {
                                        for page in v.iter().take(sealed) {
                                            shared += usize::from(
                                                !seen.insert(Arc::as_ptr(page) as usize),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        usage.shared_kv += shared * bytes;
                        usage.host = usage
                            .host
                            .saturating_add(((pages + spare) * layers * 2 - shared) * bytes);
                    } else {
                        for (i, stage) in model.stages.iter().enumerate() {
                            let bytes = stage.capacity().1;
                            let shared = if let Some(History::Cuda(parts)) = past {
                                parts[i]
                                    .page_ids()
                                    .take(sealed)
                                    .filter(|&key| !seen.insert(key))
                                    .count()
                            } else {
                                0
                            };
                            usage.shared_kv += shared * bytes;
                            usage.cuda[i] =
                                usage.cuda[i].saturating_add((pages + spare - shared) * bytes);
                        }
                    }
                }
            }
        }
        Ok(usage)
    }

    /// Commit only after every affected heap has accepted the same generation.
    pub fn reserve(&self, capacity: &Capacity, usage: &Allocation) -> Result<()> {
        if let Some(reason) = capacity.limiting(usage) {
            return Err(format!("admission refused by {reason}").into());
        }
        if let Prepared::Qwen4 { model, .. } = self.inner.borrow_dependent() {
            model.apply_cuda_reservations(&usage.cuda)?;
        }
        Ok(())
    }

    pub fn check_extent(&self, positions: usize) -> Result<()> {
        self.check_extent_with_host(positions, 0)
    }

    fn loader_staging(&self) -> (usize, usize) {
        match &self.inner.borrow_owner().files {
            Files::Dense {
                weights: DenseFile::Strata(store),
                ..
            } => store.staging(),
            _ => (0, 0),
        }
    }

    pub(crate) fn check_extent_with_host(&self, positions: usize, host_extra: usize) -> Result<()> {
        if positions > self.context_limit() {
            return Err(format!(
                "request exceeds the model context of {} positions",
                self.context_limit()
            )
            .into());
        }
        let capacity = self.capacity()?;
        let usage = self.allocation(
            &[Claim {
                state: None,
                extent: positions,
                idle: false,
                host_extra,
            }],
            0,
        )?;
        self.reserve(&capacity, &usage)
    }
}

#[derive(Default)]
struct Heap<'a> {
    available: Option<usize>,
    required: usize,
    vulkan: usize,
    caches: Vec<(&'a Device, usize)>,
}

impl Heap<'_> {
    fn reclaimable(&self) -> impl Iterator<Item = usize> + '_ {
        self.caches
            .iter()
            .map(|(gpu, floor)| gpu.cached_bytes().saturating_sub(*floor))
    }

    // CUDA sees a pre-existing discrete Vulkan allocation as missing free
    // memory. Restore it before applying the display cap to the first snapshot.
    fn baseline(&self, free: usize, total: usize, display: Option<bool>) -> usize {
        if self.vulkan != 0 && self.vulkan == self.required {
            return usable(free.saturating_add(self.vulkan), total, display)
                .min(self.available.unwrap_or(usize::MAX));
        }
        self.available
            .unwrap_or_else(|| usable(free.saturating_add(self.required), total, display))
    }

    fn trim_to(&self, extra: usize) -> std::io::Result<()> {
        if self.reclaimable().sum::<usize>() > extra {
            let keep = water_level(self.reclaimable(), extra);
            for (old, floor) in &self.caches {
                let target = floor.saturating_add(keep);
                if old.cached_bytes() > target {
                    old.trim_copies(target);
                    old.complete_copies()?;
                }
            }
        }
        Ok(())
    }

    fn remaining(&self, free: usize, total: usize, display: Option<bool>) -> usize {
        // The live reading already excludes physical KV and resident bodies.
        // Count only actual reloadable copies here. The independent ledger
        // also protects future pages, cold floors and lazy resident heads.
        usable(
            free.saturating_add(self.reclaimable().sum()),
            total,
            display,
        )
        .min(
            self.baseline(free, total, display)
                .saturating_sub(self.required),
        )
    }
}

/// Bytes per worker. Pinned host storage is also part of the host budget.
/// The device ceiling applies separately to each physical UUID.
#[derive(Clone, Copy)]
pub struct PoolLimits {
    pub host: usize,
    pub pinned_host: usize,
    pub device: usize,
}

impl Default for PoolLimits {
    fn default() -> Self {
        Self {
            host: usize::MAX,
            pinned_host: usize::MAX,
            device: usize::MAX,
        }
    }
}

/// A read-only snapshot until all heaps have accepted the same generation.
#[derive(Default)]
pub struct LoadPool<'a> {
    heaps: BTreeMap<[u8; 16], Heap<'a>>,
    limits: PoolLimits,
    host: usize,
    pinned_host: usize,
    mappings: Vec<([u8; 32], &'a Arc<Mmap>)>,
}

impl<'a> LoadPool<'a> {
    #[cfg(test)]
    pub(crate) fn with_heap(id: [u8; 16], available: usize, required: usize) -> Self {
        let mut pool = Self::default();
        pool.heaps.insert(
            id,
            Heap {
                available: Some(available),
                required,
                ..Heap::default()
            },
        );
        pool
    }

    /// For idle handles. A server with active requests supplies their claims.
    pub fn new(models: impl Iterator<Item = &'a Model>) -> Result<Self> {
        let bookings = models
            .map(|m| Ok((m, m.allocation(&[], 0)?)))
            .collect::<Result<Vec<_>>>()?;
        Self::with_claims(&bookings, crate::placement::host_limit()?)
    }

    pub fn with_claims(models: &[(&'a Model, Allocation)], host_limit: usize) -> Result<Self> {
        Self::with_limits(
            models,
            PoolLimits {
                host: host_limit,
                ..Default::default()
            },
        )
    }

    pub fn with_limits(models: &[(&'a Model, Allocation)], limits: PoolLimits) -> Result<Self> {
        Self::with_staging(models, limits, 0)
    }

    /// A park or restore keeps its staging beside all admitted requests.
    pub fn with_staging(
        models: &[(&'a Model, Allocation)],
        limits: PoolLimits,
        temporary: usize,
    ) -> Result<Self> {
        let mut heaps = BTreeMap::<[u8; 16], Heap>::new();
        let mut host = temporary;
        let mut pinned_host = 0usize;
        let mut mappings = Vec::new();
        for &(model, ref usage) in models {
            // The host limit is shared. Compare it once with the full sum
            // below, including every peer and model-owned staging allocation.
            let capacity = Capacity {
                host: usize::MAX,
                cuda: model.cuda_limits(),
            };
            if let Some(reason) = capacity.limiting(usage) {
                return Err(format!("admission refused by {reason}").into());
            }
            host = host.saturating_add(usage.host);
            pinned_host = pinned_host.saturating_add(model.loader_staging().1);
            let owner = model.inner.borrow_owner();
            if let Files::Qwen4 {
                body,
                table,
                identity,
            } = &owner.files
            {
                mappings.extend([(identity.body_sha256, body), (identity.table_sha256, table)]);
            }
            if let Some((vk, _)) = &owner.portable {
                let stats = vk.stats();
                pinned_host = pinned_host.saturating_add(stats.host_staging_bytes);
                if stats.device_heap_bytes != 0 {
                    let heap = heaps.entry(vk.uuid()).or_default();
                    heap.available = Some(
                        heap.available
                            .unwrap_or(limits.device)
                            .min(stats.device_capacity_bytes),
                    );
                    heap.required = heap.required.saturating_add(stats.device_heap_bytes);
                    heap.vulkan = heap.vulkan.saturating_add(stats.device_heap_bytes);
                }
            }
            let devices = owner.device.iter().chain(owner.second.iter().map(|s| &s.1));
            for (i, gpu) in devices.enumerate() {
                let heap = heaps.entry(gpu.uuid()?).or_default();
                let (available, configured) = gpu.hybrid_limits();
                // The relay is already in usage.host. Do not charge RAM twice.
                pinned_host = pinned_host.saturating_add(gpu.stats().dense_relay_pinned_bytes);
                heap.available = Some(
                    heap.available
                        .unwrap_or(limits.device)
                        .min(gpu.pool_capacity()),
                );
                let bytes = match model.inner.borrow_dependent() {
                    Prepared::Dense { model, .. } if model.stages.is_empty() => {
                        let floor = model.cache_floor(gpu, configured);
                        if !matches!(
                            &owner.files,
                            Files::Dense {
                                weights: DenseFile::Strata(_),
                                ..
                            }
                        ) {
                            heap.caches.push((gpu, floor));
                        }
                        // Reference KV is on the host. Preserve score, input
                        // and ranking workspace beside each projection cache.
                        floor.saturating_add(model.reference_workspace().1)
                    }
                    program => {
                        if let Prepared::Qwen4 { model, .. } = program {
                            heap.caches.push((gpu, model.cuda_floor(i)));
                        }
                        // Stage capacity already excludes its resident program,
                        // non-evictable working set and scratch allocations.
                        available - capacity.cuda[i] + usage.cuda[i]
                    }
                };
                heap.required = heap.required.saturating_add(bytes);
            }
        }
        let pool = Self {
            heaps,
            limits,
            host,
            pinned_host,
            mappings,
        };
        pool.check_host(0, 0)?;
        for &id in pool.heaps.keys() {
            pool.check_heap(id, 0)?;
        }
        Ok(pool)
    }

    /// Include the complete incoming program, including Vulkan staging and
    /// optional host projections, before reclaiming a live peer's copies.
    pub(super) fn check_candidate(&self, model: &Model, usage: Allocation) -> Result<()> {
        let candidate = LoadPool::with_limits(
            &[(model, usage)],
            PoolLimits {
                device: self.limits.device,
                ..Default::default()
            },
        )?;
        self.check_host(candidate.host, candidate.pinned_host)?;
        for (id, heap) in candidate.heaps {
            self.check_heap(id, heap.required)?;
        }
        Ok(())
    }

    pub(crate) fn check_host(&self, extra: usize, pinned: usize) -> std::io::Result<()> {
        for (name, required, available) in [
            (
                "host memory",
                self.host.saturating_add(extra),
                self.limits.host,
            ),
            (
                "pinned host memory",
                self.pinned_host.saturating_add(pinned),
                self.limits.pinned_host,
            ),
        ] {
            if required > available {
                return Err(std::io::Error::other(format!(
                    "admission refused by {name} ({required} required, {available} available)"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn check_heap(&self, id: [u8; 16], extra: usize) -> std::io::Result<()> {
        let heap = self.heaps.get(&id);
        let available = heap.and_then(|h| h.available).unwrap_or(self.limits.device);
        let required = extra.saturating_add(heap.map_or(0, |h| h.required));
        if required > available {
            let api = if heap.is_some_and(|h| h.required > h.vulkan) {
                "CUDA"
            } else {
                "Vulkan"
            };
            return Err(std::io::Error::other(format!(
                "admission refused by shared {api} heap {} ({required} required, {available} available)",
                uuid_name(id)
            )));
        }
        Ok(())
    }

    pub(crate) fn prepare_vulkan(
        &self,
        id: [u8; 16],
        stats: &crate::vulkan::VulkanStats,
    ) -> std::io::Result<()> {
        let bytes = stats.device_heap_bytes;
        if bytes == 0 {
            return Ok(());
        }
        self.check_heap(id, bytes)?;
        if let Some(heap) = self.heaps.get(&id) {
            let available = heap
                .available
                .unwrap_or(self.limits.device)
                .min(stats.device_capacity_bytes);
            let extra = available
                .checked_sub(heap.required.saturating_add(bytes))
                .ok_or_else(|| std::io::Error::other("insufficient shared Vulkan heap"))?;
            heap.trim_to(extra)?;
        }
        Ok(())
    }

    /// Only the original immutable file bytes are interchangeable. Projection
    /// caches, tokenizers and request state remain bound to the whole program.
    pub(super) fn hybrid_weights(&self, path: &Path) -> Result<(Arc<Mmap>, [u8; 32])> {
        let (file, digest) = crate::catalog::identified_file(path)?;
        let len = file.metadata()?.len();
        if let Some((_, shared)) = self
            .mappings
            .iter()
            .find(|(key, m)| *key == digest && m.len() as u64 == len)
        {
            return Ok((Arc::clone(shared), digest));
        }
        // Same immutable-file contract as catalog::weights. The last handle
        // keeps the mapping alive even when the first model is unloaded.
        Ok((Arc::new(unsafe { Mmap::map(&file)? }), digest))
    }

    /// All committed host bytes, including optional per-model components.
    pub fn host_reserved_bytes(&self) -> usize {
        self.host
    }

    /// Reservations and actual reusable copies have different lifetimes.
    /// Mapped file extents are virtual sizes, independent of resident RAM.
    pub fn stats(&self) -> serde_json::Value {
        use serde_json::json;
        let mut seen = HashSet::new();
        let mut unique = 0;
        let mut reused = 0;
        for (_, map) in &self.mappings {
            if seen.insert(Arc::as_ptr(map)) {
                unique += map.len();
            } else {
                reused += map.len();
            }
        }
        let heaps: BTreeMap<_, _> = self.heaps.iter().map(|(&id, heap)| {
            let limit = heap.available.unwrap_or(self.limits.device);
            (uuid_name(id), json!({
                "limit_bytes": (limit != usize::MAX).then_some(limit),
                "reserved_bytes": heap.required,
                "vulkan_bytes": heap.vulkan,
                "cache_floor_bytes": heap.caches.iter().map(|(_, floor)| *floor).sum::<usize>(),
                "cache_limit_bytes": heap.caches.iter().map(|(gpu, _)| gpu.cache_limit()).sum::<usize>(),
                "cached_bytes": heap.caches.iter().map(|(gpu, _)| gpu.cached_bytes()).sum::<usize>(),
            }))
        }).collect();
        json!({
            "host_limit_bytes": self.limits.host,
            "host_reserved_bytes": self.host_reserved_bytes(),
            "pinned_host_limit_bytes": self.limits.pinned_host,
            "pinned_host_reserved_bytes": self.pinned_host,
            "qwen4_mapped_bytes": unique,
            "qwen4_reused_mapping_bytes": reused,
            "heaps": heaps,
        })
    }

    fn cache_grants(&self) -> Vec<(&Device, usize)> {
        let mut grants = Vec::new();
        for heap in self.heaps.values() {
            if !heap.caches.is_empty() {
                let extra = heap.available.unwrap() - heap.required;
                let demands: Vec<_> = heap
                    .caches
                    .iter()
                    .map(|&(gpu, floor)| {
                        let (heap, cap) = gpu.hybrid_limits();
                        (floor, heap.min(cap), gpu.cached_bytes())
                    })
                    .collect();
                for ((gpu, _), limit) in heap.caches.iter().zip(cache_limits(&demands, extra)) {
                    grants.push((*gpu, limit));
                }
            }
        }
        grants
    }

    pub(super) fn would_evict(&self) -> bool {
        self.cache_grants()
            .into_iter()
            .any(|(gpu, limit)| gpu.cached_bytes() > limit)
    }

    /// Preserve the original API for callers managing their own stream fences.
    pub fn commit(&self) {
        for (gpu, limit) in self.cache_grants() {
            gpu.resize_weight_cache(limit);
        }
    }

    /// A CudaSlice drop can enqueue an asynchronous free. Do not let a
    /// second handle spend those bytes before the old stream returns them.
    pub fn try_commit(&self) -> Result<()> {
        let grants = self.cache_grants();
        for &(gpu, limit) in &grants {
            if gpu.cached_bytes() > limit {
                gpu.trim_copies(limit);
                gpu.complete_copies()?;
            }
        }
        for (gpu, limit) in grants {
            gpu.resize_weight_cache(limit);
        }
        Ok(())
    }

    pub(crate) fn host_budget(&self, observed: usize) -> usize {
        observed.min(self.limits.host - self.host)
    }

    pub(crate) fn pinned_budget(&self) -> usize {
        self.limits.pinned_host - self.pinned_host
    }

    pub(crate) fn device_budget(
        &self,
        id: [u8; 16],
        free: usize,
        total: usize,
        display: Option<bool>,
    ) -> usize {
        self.heaps.get(&id).map_or_else(
            || usable(free, total, display).min(self.limits.device),
            |heap| {
                heap.remaining(free, total, display)
                    .min(self.limits.device.saturating_sub(heap.required))
            },
        )
    }

    pub(super) fn configure(&self, gpu: &mut Device, configured: usize) -> Result<()> {
        let id = gpu.uuid()?;
        let (free, total) = gpu.context().mem_get_info()?;
        let display = Some(display_reserve(id));
        let heap = self.heaps.get(&id);
        let observed = usable(
            free.saturating_add(
                heap.map_or(0, |h| h.caches.iter().map(|(g, _)| g.cached_bytes()).sum()),
            ),
            total,
            display,
        );
        // Keep executor eligibility tied to the loader's physical observation.
        // Carry the original pool cap forward even if the oldest owner exits.
        let baseline = heap
            .map_or(observed, |h| h.baseline(free, total, display))
            .min(self.limits.device);
        gpu.configure_heap(
            observed,
            configured,
            baseline,
            crate::placement::free_reserve(display),
        );
        Ok(())
    }

    pub(crate) fn available_cuda(&self, gpu: &Device) -> Result<usize> {
        let id = gpu.uuid()?;
        let (free, total) = gpu.context().mem_get_info()?;
        Ok(self.device_budget(id, free, total, Some(display_reserve(id))))
    }

    /// Validate every distinct stage's full commitment before trimming any
    /// handle. Reclaim only what must be physically uploaded during open.
    pub(crate) fn make_room<'b>(
        &self,
        stages: impl IntoIterator<Item = (&'b Device, usize, usize)>,
    ) -> Result<()> {
        let mut trims = Vec::new();
        for (gpu, required, upload) in stages {
            let id = gpu.uuid()?;
            let available = self.available_cuda(gpu)?;
            if required > available || upload > required {
                return Err(format!("insufficient shared CUDA heap {} for resident upload ({required} required, {available} available)", uuid_name(id)).into());
            }
            if let Some(heap) = self.heaps.get(&id) {
                trims.push((heap, available - upload));
            }
        }
        for (heap, extra) in trims {
            heap.trim_to(extra)?;
        }
        Ok(())
    }
}

/// Equal shares until a smaller demand is satisfied, then redistribute
/// that unused share. The answer is invariant to model iteration order.
fn water_level(demands: impl Iterator<Item = usize>, mut bytes: usize) -> usize {
    let mut demands: Vec<_> = demands.collect();
    demands.sort_unstable();
    for (i, &demand) in demands.iter().enumerate() {
        let share = bytes / (demands.len() - i);
        if share < demand {
            return share;
        }
        bytes -= demand;
    }
    usize::MAX
}

// First protect existing physical copies above the mandatory floors.
// Divide any remaining room fairly among caches below their logical caps.
fn cache_limits(caches: &[(usize, usize, usize)], mut extra: usize) -> Vec<usize> {
    let fair = water_level(caches.iter().map(|&(floor, cap, _)| cap - floor), extra);
    let warm = caches
        .iter()
        .map(|&(floor, cap, held)| held.min(cap).saturating_sub(floor));
    let level = water_level(warm.clone(), extra);
    let mut limits: Vec<_> = caches
        .iter()
        .zip(warm)
        .map(|(&(floor, _, _), demand)| {
            let granted = demand.min(level);
            extra -= granted;
            floor + granted
        })
        .collect();
    // Warm owners already above the fair share do not compete a second
    // time with cold peers for the remaining bytes.
    let cold = |floor: usize, cap: usize, used: usize| {
        floor.saturating_add(fair).min(cap).saturating_sub(used)
    };
    let level = water_level(
        caches
            .iter()
            .zip(&limits)
            .map(|(&(floor, cap, _), &used)| cold(floor, cap, used)),
        extra,
    );
    for (&(floor, cap, _), used) in caches.iter().zip(&mut limits) {
        *used += cold(floor, cap, *used).min(level);
    }
    limits
}

pub fn reserve_pool(models: &[(&Model, Allocation)], host_limit: usize) -> Result<()> {
    LoadPool::with_claims(models, host_limit)?.try_commit()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Placement;
    use crate::sampling::TopKPolicy;

    #[test]
    fn pinned_is_a_subset_and_one_device_partition_covers_both_apis() -> Result<()> {
        let id = [3; 16];
        let mut pool = LoadPool::with_heap(id, 100, 80);
        pool.limits = PoolLimits {
            host: 90,
            pinned_host: 30,
            device: 100,
        };
        pool.host = 60;
        pool.pinned_host = 12;
        pool.check_host(30, 18)?;
        assert!(pool.check_host(31, 0).is_err());
        assert!(pool.check_host(19, 19).is_err());
        assert_eq!(pool.pinned_budget(), 18);
        pool.check_heap(id, 20)?;
        assert!(pool.check_heap(id, 21).is_err());
        pool.check_heap([4; 16], 100)?;
        assert!(pool.check_heap([4; 16], 101).is_err());
        assert_eq!(
            pool.device_budget([4; 16], 1 << 30, 16 << 30, Some(true)),
            100
        );
        Ok(())
    }

    #[test]
    fn equal_length_is_insufficient_for_sharing_and_the_last_reader_owns_the_map() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = |name| dir.path().join(name);
        std::fs::write(path("a"), b"Q8 rows")?;
        std::fs::write(path("b"), b"Q8 rows")?;
        std::fs::write(path("c"), b"Q6 rows")?;
        let shared = {
            let (owner, key) = LoadPool::default().hybrid_weights(&path("a"))?;
            let pool = LoadPool {
                mappings: vec![(key, &owner)],
                ..Default::default()
            };
            let (shared, _) = pool.hybrid_weights(&path("b"))?;
            let (distinct, _) = pool.hybrid_weights(&path("c"))?;
            assert!(Arc::ptr_eq(&owner, &shared));
            assert!(!Arc::ptr_eq(&owner, &distinct));
            shared
        };
        assert_eq!(&shared[..], b"Q8 rows");
        Ok(())
    }

    #[test]
    fn device_budgets_use_physical_uuid_and_do_not_subtract_resident_bytes_twice() {
        let gib = 1usize << 30;
        let id = [1; 16];
        let pool = LoadPool::with_heap(id, 14 * gib, 6 * gib);
        let budget = |uuid, free| pool.device_budget(uuid, free, 16 * gib, Some(true));
        // Only part of the six GiB has been allocated. Protect all of it.
        assert_eq!(budget(id, 13 * gib), 8 * gib);
        assert_eq!(budget([2; 16], 13 * gib), 13 * gib - (512 << 20));
        // Existing resident bytes are already absent from the live reading.
        assert_eq!(budget(id, 10 * gib), 8 * gib);
        assert_eq!(budget(id, 7 * gib), 7 * gib - (512 << 20));
    }

    #[test]
    fn first_cuda_owner_reconstructs_vulkan_alias_before_display_reserve() {
        let gib = 1usize << 30;
        let heap = Heap {
            required: 3 * gib,
            ..Heap::default()
        };
        assert_eq!(
            heap.baseline(13 * gib, 16 * gib, Some(true)),
            16 * gib - (512 << 20)
        );
        assert_eq!(
            heap.remaining(13 * gib, 16 * gib, Some(true)),
            13 * gib - (512 << 20)
        );
        assert_eq!(
            heap.remaining(10 * gib, 16 * gib, Some(false)),
            10 * gib - (256 << 20)
        );
    }

    #[test]
    fn warm_copies_survive_cold_peers_and_only_excess_is_trimmed() {
        let pair = [(2, 12, 9), (2, 3, 0)];
        assert_eq!(cache_limits(&pair, 8), [9, 3]);
        assert_eq!(cache_limits(&pair, 3), [5, 2]);
        assert_eq!(cache_limits(&pair, 0), [2, 2]);
        assert_eq!(cache_limits(&pair, usize::MAX), [12, 3]);
        for extra in 0..30 {
            let mut reversed = cache_limits(&[pair[1], pair[0]], extra);
            reversed.reverse();
            assert_eq!(reversed, cache_limits(&pair, extra));
            assert!(reversed.iter().sum::<usize>() <= extra + 4);
        }
        assert_eq!(water_level([1, 7, 15].into_iter(), 11), 5);
    }

    #[test]
    fn shared_sealed_cpu_pages_are_charged_once_but_equal_inputs_are_not_aliases() -> Result<()> {
        let t = tempfile::tempdir()?;
        let pack =
            crate::pack::fixture::write(t.path(), [1, 2, 3, 4, 5, 6, 0, 7], true, "unknown")?;
        let mut model = Model::open(pack, Placement::Cpu)?;
        let policy = TopKPolicy::new(1, 0., 7)?;
        let mut a = model.request(policy)?;
        model.push(&mut a, &[2; 17])?;
        let mut b = model.fork(&a, policy)?;
        let mut c = model.request(policy)?;
        model.push(&mut c, &[2; 17])?;
        model.push(&mut b, &[4])?;
        let calc = |other: &Request| {
            model.allocation(
                &[
                    Claim {
                        state: Some(&a),
                        extent: 17,
                        idle: true,
                        host_extra: 0,
                    },
                    Claim {
                        state: Some(other),
                        extent: 32,
                        idle: false,
                        host_extra: 0,
                    },
                ],
                0,
            )
        };
        let reused = calc(&b)?;
        let separate = calc(&c)?;
        assert_eq!(reused.shared_kv, 16 * 32 * 4);
        assert_eq!(separate.shared_kv, 0);
        assert_eq!(separate.host - reused.host, reused.shared_kv);
        let bookings = [(&model, reused.clone())];
        let pool = LoadPool::with_claims(&bookings, reused.host + 100)?;
        assert_eq!(pool.host_budget(usize::MAX), 100);
        assert_eq!(pool.host_budget(50), 50);
        assert!(LoadPool::with_claims(&bookings, reused.host - 1).is_err());
        reserve_pool(&bookings, reused.host)?;
        let limits = Capacity {
            host: reused.host,
            cuda: vec![],
        };
        assert!(model.reserve(&limits, &reused).is_ok());
        assert!(model.reserve(&limits, &separate).is_err());
        Ok(())
    }
}
