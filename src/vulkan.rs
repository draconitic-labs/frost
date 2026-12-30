//! Explicit Vulkan placement of complete routed Qwen4 expert sets. The owner
//! retains the immutable GGUF mapping. No arithmetic fallback after binding.
mod gpu;

use crate::{device::ExpertBank, format::invalid, ple::WIDTH};
use gpu::Gpu;
pub(crate) use gpu::amd_placement;
use serde::Serialize;
use std::{cell::RefCell, io::Result};

pub(crate) const PANEL: usize = crate::delta::native::GRID;
const ACTIVE: usize = 8;
const INTERMEDIATE: usize = 512;
const EXPERTS: usize = 256;
const ROUTES: usize = PANEL * ACTIVE;
const TABLE: usize = ROUTES * 4;
// Keep the fixed descriptor prefix and the nine low route bits in sync with WGSL.
const _: () = assert!(ROUTES == 512 && BLOCKS.is_multiple_of(ROUTES));
const BLOCKS: usize = WIDTH * INTERMEDIATE / 256;
const SLOT: usize = 3 * BLOCKS * 272; // largest accepted triple (Q8_0)
const INPUT: usize = PANEL * WIDTH * 4;
const OUTPUT: usize = ACTIVE * INPUT;
const GAINS: usize = PANEL * ACTIVE * 4;
const MIDDLE: usize = PANEL * ACTIVE * INTERMEDIATE * 4;
const WAVE64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wave64.spv"));
const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/experts.spv"));

// Bytes per expert, in registration order. Mixed Q4/Q6/Q8 banks need
// different strides even within one release.
pub(crate) fn layer_sizes(body: &memmap2::Mmap) -> Result<[usize; 40]> {
    let weights = crate::weights::Weights::open(body)?;
    let targeted = crate::catalog::expert_read_ahead();
    let mut sizes = [0usize; 40];
    for (layer, size) in sizes.iter_mut().enumerate() {
        for kind in ["gate", "up", "down"] {
            let tensor = weights.tensor(&format!("blk.{layer}.ffn_{kind}_exps.weight"))?;
            let data = tensor.bank().data;
            let bytes = data.len();
            if !bytes.is_multiple_of(EXPERTS * ROUTES) || bytes > SLOT * EXPERTS {
                return Err(invalid("invalid expert bank extent"));
            }
            if targeted {
                // Both backends explicitly hint selected slabs. Suppress
                // sequential read-ahead only inside these sparse banks.
                let at = data.as_ptr().addr() - body.as_ptr().addr();
                let _ = body.advise_range(memmap2::Advice::Random, at, bytes);
            }
            *size += bytes / EXPERTS;
        }
        if *size == 0 || *size > SLOT {
            return Err(invalid("invalid expert slot"));
        }
    }
    Ok(sizes)
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VulkanStats {
    pub device_name: String,
    pub wave64: bool,
    pub vendor_id: u32,
    pub device_id: u32,
    pub layers: usize,
    pub slots: usize,
    // Buffer roles, independent of where the driver backs them.
    pub device_bytes: usize,
    pub staging_bytes: usize,
    // The same allocations grouped by physical backing for pool admission.
    pub host_heap_bytes: usize,
    pub host_staging_bytes: usize,
    pub device_heap_bytes: usize,
    pub device_capacity_bytes: usize,
    pub weight_upload_bytes: u64,
    pub expert_read_ahead_bytes: u64,
    pub activation_upload_bytes: u64,
    pub result_download_bytes: u64,
    pub launches: u64,
    pub expert_jobs: u64,
    pub submissions: u64,
    pub cache_hits: u64,
    pub evictions: u64,
}

/// One queue, cache and synchronous host transfer slot per admitted physical heap.
pub struct Experts {
    uuid: [u8; 16],
    identity: [u8; 32],
    state: RefCell<State>,
    read_ahead: bool,
}

struct State {
    gpu: Gpu,
    stats: VulkanStats,
    // A registration never aliases another mapping, even if its address is reused.
    registration: u64,
    resident: Vec<Option<(u64, usize)>>,
    cursor: usize,
    failed: bool,
}

pub(crate) struct Routed<'a> {
    owner: &'a Experts,
    registration: u64,
    banks: [ExpertBank<'a>; 3],
}

struct Job {
    expert: usize,
    routes: Vec<u32>,
    slot: usize,
}

impl Experts {
    /// Ordinal is the Vulkan loader's physical device index, independent of CUDA.
    pub fn open(ordinal: usize, budget_bytes: usize) -> Result<Self> {
        let experts = Self::plan_distinct(ordinal, budget_bytes, &[], &[], None)?;
        experts.prepare(&Default::default())?;
        Ok(experts)
    }
    pub(crate) fn plan_distinct(
        ordinal: usize,
        budget_bytes: usize,
        occupied: &[[u8; 16]],
        sizes: &[usize],
        expected: Option<[u8; 16]>,
    ) -> Result<Self> {
        if budget_bytes < 16 << 20 || cfg!(target_endian = "big") {
            return Err(invalid(
                "Vulkan requires a little-endian host and at least 16 MiB",
            ));
        }
        let mut stats = VulkanStats::default();
        let (gpu, uuid, identity) =
            Gpu::plan(ordinal, budget_bytes, &mut stats, occupied, sizes, expected)?;
        Ok(Self {
            uuid,
            identity,
            read_ahead: crate::catalog::expert_read_ahead(),
            state: RefCell::new(State {
                gpu,
                resident: vec![None; stats.slots],
                stats,
                registration: 0,
                cursor: 0,
                failed: false,
            }),
        })
    }

    pub(crate) fn prepare(&self, pool: &crate::engine::LoadPool<'_>) -> Result<()> {
        let mut state = self.state.borrow_mut();
        pool.prepare_vulkan(self.uuid, &state.stats)?;
        state.gpu.prepare()
    }

    pub fn uuid(&self) -> [u8; 16] {
        self.uuid
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn stats(&self) -> VulkanStats {
        self.state.borrow().stats.clone()
    }

    pub(crate) fn bind<'a>(&'a self, banks: [ExpertBank<'a>; 3]) -> Result<Routed<'a>> {
        for (i, bank) in banks.iter().enumerate() {
            let size = match bank.kind {
                8 => 272,
                12 => 144,
                13 => 176,
                14 => 210,
                23 => 136,
                _ => return Err(invalid("unsupported Vulkan routed GGUF encoding")),
            };
            let (width, rows) = if i == 2 {
                (INTERMEDIATE, WIDTH)
            } else {
                (WIDTH, INTERMEDIATE)
            };
            if bank.width != width
                || bank.rows != rows
                || bank.stride != width / 256 * size
                || bank.data.len() != EXPERTS * BLOCKS * size
            {
                return Err(invalid("invalid Vulkan routed bank"));
            }
        }
        let mut state = self.state.borrow_mut();
        state.registration = state
            .registration
            .checked_add(1)
            .ok_or_else(|| invalid("Vulkan bank ID overflow"))?;
        state.stats.layers = state.registration as usize;
        Ok(Routed {
            owner: self,
            registration: state.registration,
            banks,
        })
    }
}

impl Routed<'_> {
    #[cfg(test)]
    pub(crate) fn run(
        &self,
        ids: &[[usize; ACTIVE]],
        gains: &[[f32; ACTIVE]],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<usize> {
        self.run_while(ids, gains, x, out, || Ok(()))
    }

    /// Submit independent work once, between the first queue submit and
    /// its fence. An empty gains slice returns raw ranks for numerical checks.
    pub(crate) fn run_while(
        &self,
        ids: &[[usize; ACTIVE]],
        gains: &[[f32; ACTIVE]],
        x: &[f32],
        out: &mut [f32],
        parallel: impl FnOnce() -> Result<()>,
    ) -> Result<usize> {
        let mut parallel = Some(parallel);
        if ids.is_empty()
            || ids.len() > PANEL
            || x.len() != ids.len() * WIDTH
            || (!gains.is_empty() && gains.len() != ids.len())
            || out.len() != x.len() * if gains.is_empty() { ACTIVE } else { 1 }
        {
            return Err(invalid("invalid Vulkan expert panel"));
        }
        let mut groups: [Vec<u32>; EXPERTS] = std::array::from_fn(|_| Vec::new());
        for (i, &id) in ids.iter().flatten().enumerate() {
            let routes = groups
                .get_mut(id)
                .ok_or_else(|| invalid("invalid Vulkan expert ID"))?;
            if routes.len() == PANEL {
                return Err(invalid("too many routes for one Vulkan expert"));
            }
            routes.push(i as u32);
        }
        let mut state = self.owner.state.borrow_mut();
        if state.failed {
            return Err(invalid("failed Vulkan executor requires reload"));
        }
        // If all banks fit, give each layer contiguous slots. All its
        // routes can then share a descriptor, independent of first use.
        let direct = state.registration <= (state.stats.slots / EXPERTS) as u64;
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        for (expert, routes) in groups
            .into_iter()
            .enumerate()
            .filter(|(_, g)| !g.is_empty())
        {
            let key = Some((self.registration, expert));
            let slot = if direct {
                (self.registration as usize - 1) * EXPERTS + expert
            } else {
                state
                    .resident
                    .iter()
                    .position(|&k| k == key)
                    .unwrap_or(usize::MAX)
            };
            let job = Job {
                expert,
                routes,
                slot,
            };
            if state.resident.get(slot) == Some(&key) {
                hits.push(job);
            } else {
                misses.push(job);
            }
        }
        if self.owner.read_ahead && !misses.is_empty() {
            // Start I/O before computing hits. Every selected slot is read
            // normally on upload, even if the kernel declines the hint.
            for bank in &self.banks {
                let stride = bank.data.len() / EXPERTS;
                for job in &misses {
                    let start = job.expert * stride;
                    if crate::catalog::read_ahead(&bank.data[start..start + stride]) {
                        state.stats.expert_read_ahead_bytes += stride as u64;
                    }
                }
            }
        }
        // Consume all hits before recycling any cache slot. Each miss wave fits
        // both the upload slot and the cache, including at minimum capacity.
        let calls = hits.len() + misses.len();
        let mut remaining = calls;
        let mut input = x;
        let waves =
            std::iter::once(hits.as_mut_slice()).chain(misses.chunks_mut(state.gpu.upload_slots));
        for (wave, jobs) in waves.enumerate().filter(|(_, j)| !j.is_empty()) {
            let upload = wave > 0;
            if upload && !direct {
                for (i, job) in jobs.iter_mut().enumerate() {
                    job.slot = (state.cursor + i) % state.stats.slots;
                }
            }
            remaining -= jobs.len();
            let result = if remaining == 0 { &mut *out } else { &mut [] };
            let scales = if remaining == 0 { gains } else { &[] };
            // A failed submit/wait or a panic can leave memory in flight.
            // Disable the executor until a successful fence and host read.
            state.failed = true;
            let (transferred, launches) = state.gpu.submit(
                &self.banks,
                jobs,
                upload,
                input,
                (&mut *result, scales),
                parallel.take(),
            )?;
            state.failed = false;
            state.stats.weight_upload_bytes += transferred as u64;
            state.stats.activation_upload_bytes +=
                (std::mem::size_of_val(input) + std::mem::size_of_val(scales)) as u64;
            state.stats.result_download_bytes += std::mem::size_of_val(result) as u64;
            state.stats.submissions += 1;
            state.stats.launches += launches as u64;
            state.stats.expert_jobs += jobs.len() as u64;
            input = &[];
            if upload {
                for job in jobs {
                    if state.resident[job.slot]
                        .replace((self.registration, job.expert))
                        .is_some()
                    {
                        state.stats.evictions += 1;
                    }
                    state.cursor = (job.slot + 1) % state.stats.slots;
                }
            } else {
                state.stats.cache_hits += jobs.len() as u64;
            }
        }
        Ok(calls)
    }
}
