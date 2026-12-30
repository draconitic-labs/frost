//! Vulkan 1.1 boundary. Every owned handle starts null and is installed as soon
//! as creation succeeds so that partial initialization uses the same teardown.
use super::*;
use ash::{Entry, vk};
use sha2::{Digest, Sha256};
use std::{io::Error, mem::size_of_val, ptr};

const STAGING: usize = 0;
const PANEL_BUFFER: usize = 1;
const CACHE: usize = 2;
const PUSH: usize = 8;

enum Transfer {
    Upload,
    Readback,
}

fn error(e: impl std::fmt::Display) -> Error {
    Error::other(format!("Vulkan experts: {e}"))
}

struct Instance {
    raw: ash::Instance,
    _entry: Entry,
}
impl Instance {
    fn open() -> Result<Self> {
        let entry = unsafe { Entry::load() }.map_err(error)?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        Ok(Self {
            raw: unsafe { entry.create_instance(&info, None) }.map_err(error)?,
            _entry: entry,
        })
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { self.raw.destroy_instance(None) };
    }
}

#[derive(Default)]
struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    coherent: bool,
    size: u64,
    memory_type: u32,
}

#[derive(Clone, Copy)]
struct Slot {
    buffer: usize,
    offset: usize,
    size: usize,
}

// Buffers, sets and layouts are immutable for a GPU's lifetime. Only
// complete one-token hits on one descriptor use this recording.
type DecodeKey = (usize, [usize; 3], [u32; 3]);
pub(super) struct Gpu {
    _instance: Instance,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    decode: std::collections::HashMap<DecodeKey, vk::CommandBuffer>,
    staging: Option<usize>,
    fence: vk::Fence,
    descriptors: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    bindings: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    wave64: bool,
    pipelines: [vk::Pipeline; 7],
    buffers: Vec<Buffer>,
    pub(super) upload_slots: usize,
    slots: Vec<Slot>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let d = &self.device;
        unsafe {
            let _ = d.device_wait_idle();
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
            for p in self.pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_shader_module(self.shader, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.bindings, None);
            if self.staging.is_some() {
                d.unmap_memory(self.buffers[STAGING].memory);
            }
            for b in &self.buffers {
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.memory, None);
            }
            d.destroy_device(None);
        }
    }
}

// Apply a smaller reserve only when the Vulkan device identifies a real
// AMD primary node with no display connectors, even disconnected ones.
fn headless_node(node: &std::path::Path) -> bool {
    let Ok(card) = node.canonicalize() else {
        return false;
    };
    let Some(name) = card
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|n| n.starts_with("card"))
    else {
        return false;
    };
    let read = |p| std::fs::read_to_string(card.join(p)).unwrap_or_default();
    if read("device/vendor").trim() != "0x1002" || read("device/boot_vga").trim() != "0" {
        return false;
    }
    let prefix = format!("{name}-");
    std::fs::read_dir(&card).is_ok_and(|mut entries| {
        entries
            .all(|entry| entry.is_ok_and(|e| !e.file_name().to_string_lossy().starts_with(&prefix)))
    })
}

struct Budget {
    properties: vk::PhysicalDeviceMemoryProperties,
    reported: bool,
    reserve: u64,
    free: [u64; vk::MAX_MEMORY_HEAPS],
    left: usize,
}

impl Budget {
    fn new(instance: &ash::Instance, physical: vk::PhysicalDevice, left: usize) -> Result<Self> {
        let extensions =
            unsafe { instance.enumerate_device_extension_properties(physical) }.map_err(error)?;
        let supported = extensions
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
        let mut display = None;
        if supported
            && extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::physical_device_drm::NAME))
        {
            let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
            unsafe { instance.get_physical_device_properties2(physical, &mut props) };
            if drm.has_primary != 0
                && headless_node(std::path::Path::new(&format!(
                    "/sys/dev/char/{}:{}",
                    drm.primary_major, drm.primary_minor
                )))
            {
                display = Some(false);
            }
        }
        let mut usage = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default();
        if supported {
            props = props.push_next(&mut usage);
        }
        unsafe { instance.get_physical_device_memory_properties2(physical, &mut props) };
        let properties = props.memory_properties;
        // The Vulkan budget already accounts for the desktop and other
        // processes. Use the same growth allowance as CUDA, once per heap.
        let reserve = crate::placement::free_reserve(display) as u64;
        let free = std::array::from_fn(|i| {
            let total = properties.memory_heaps[i].size;
            let available = if supported {
                usage.heap_budget[i].saturating_sub(usage.heap_usage[i])
            } else {
                total
            };
            available.min(total).saturating_sub(reserve)
        });
        Ok(Self {
            properties,
            reported: supported,
            reserve,
            free,
            left,
        })
    }

    // Use the per-heap deductions, including alignment. A discrete local heap
    // can also back mapped transfers, while integrated local memory is RAM.
    fn heap_bytes(
        &self,
        before: [u64; vk::MAX_MEMORY_HEAPS],
        kind: vk::PhysicalDeviceType,
    ) -> (usize, usize) {
        let mut host = 0;
        let mut device = 0;
        for (i, initial) in before.into_iter().enumerate() {
            let bytes = (initial - self.free[i]) as usize;
            let heap = self.properties.memory_heaps[i];
            if kind == vk::PhysicalDeviceType::DISCRETE_GPU
                && heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            {
                device += bytes;
            } else {
                host += bytes;
            }
        }
        (host, device)
    }

    fn device_capacity(&self, kind: vk::PhysicalDeviceType) -> usize {
        if kind != vk::PhysicalDeviceType::DISCRETE_GPU {
            return 0;
        }
        self.properties
            .memory_heaps
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size.saturating_sub(self.reserve) as usize)
            .sum()
    }

    fn charge(&mut self, req: vk::MemoryRequirements, host: bool) -> Result<(u32, bool)> {
        use vk::MemoryPropertyFlags as F;
        let need = if host {
            F::HOST_VISIBLE
        } else {
            F::DEVICE_LOCAL
        };
        let (i, ty) = self.properties.memory_types[..self.properties.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                req.memory_type_bits & (1 << i) != 0
                    && t.property_flags.contains(need)
                    && req.size <= self.free[t.heap_index as usize]
            })
            .max_by_key(|(_, t)| {
                let f = t.property_flags;
                (
                    f.contains(F::DEVICE_LOCAL) != host,
                    f.contains(F::HOST_CACHED),
                    f.contains(F::HOST_COHERENT),
                )
            })
            .ok_or_else(|| {
                error("insufficient Vulkan heap capacity or incompatible memory type")
            })?;
        self.left = self
            .left
            .checked_sub(req.size as usize)
            .ok_or_else(|| error("buffer alignment exceeds Vulkan budget"))?;
        self.free[ty.heap_index as usize] -= req.size;
        Ok((i as u32, ty.property_flags.contains(F::HOST_COHERENT)))
    }
}

// Use the largest *single* available AMD heap, after the same physical
// reserves as explicit placement. Never pool unlike devices or count GTT.
fn amd_layers(free: u64, sizes: &[usize]) -> Option<(std::ops::Range<usize>, usize)> {
    // The live grant already leaves driver headroom. Only charge the
    // worker's shared staging buffer, panel and alignment against it.
    let overhead = 32 << 20;
    let available = usize::try_from(free).ok()?.saturating_sub(overhead);
    let mut best = None;
    for first in 0..sizes.len() {
        let mut bytes = 0;
        for (i, stride) in sizes[first..].iter().enumerate() {
            bytes += stride * EXPERTS;
            if bytes > available {
                break;
            }
            let range = first..first + i + 1;
            // Prefer more complete layers, then more bytes kept off PCIe.
            let key = (range.len(), bytes);
            if best.as_ref().is_none_or(|(previous, _)| *previous < key) {
                best = Some((key, range));
            }
        }
    }
    best.map(|((_, bytes), range)| (range, bytes + overhead))
}

/// Find a compatible compute device each time. The caller verifies the UUID
/// again at binding so a changed loader order cannot select another card.
pub(crate) fn amd_placement(sizes: &[usize]) -> Result<(crate::engine::VulkanPlacement, [u8; 16])> {
    let instance = Instance::open()?;
    let vk = &instance.raw;
    let devices = unsafe { vk.enumerate_physical_devices() }.map_err(error)?;
    let mut candidates = Vec::new();
    for (ordinal, device) in devices.into_iter().enumerate() {
        let p = unsafe { vk.get_physical_device_properties(device) };
        if p.api_version < vk::API_VERSION_1_1
            || p.vendor_id != 0x1002
            || p.device_type != vk::PhysicalDeviceType::DISCRETE_GPU
            || !unsafe { vk.get_physical_device_queue_family_properties(device) }
                .iter()
                .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        {
            continue;
        }
        let budget = Budget::new(vk, device, usize::MAX)?;
        if !budget.reported {
            // Never guess available VRAM for automatic placement.
            continue;
        }
        let free = budget
            .properties
            .memory_heaps
            .iter()
            .zip(budget.free)
            .filter(|(heap, _)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|(_, free)| free)
            .max()
            .unwrap_or_default();
        if let Some((layers, budget_bytes)) = amd_layers(free, sizes) {
            let mut ids = vk::PhysicalDeviceIDProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
            unsafe { vk.get_physical_device_properties2(device, &mut props) };
            let plan = crate::engine::VulkanPlacement {
                ordinal,
                budget_bytes,
                layers,
            };
            candidates.push((free, plan, ids.device_uuid));
        }
    }
    candidates
        .into_iter()
        .max_by_key(|(free, _, _)| *free)
        .map(|(_, plan, uuid)| (plan, uuid))
        .ok_or_else(|| {
            error("no discrete AMD Vulkan compute heap has room for a full routed layer")
        })
}

// Workgroup size alone cannot guarantee a full subgroup. Require the
// default width and the feature that makes all lanes participate. Other
// devices keep the shared-memory reduction and Vulkan 1.1 compatibility.
fn supports_wave64(vk: &ash::Instance, device: vk::PhysicalDevice) -> Result<bool> {
    if cfg!(test) && std::env::var_os("DRACONITIC_VULKAN_TEST_PORTABLE").is_some() {
        return Ok(false);
    }
    let extensions = unsafe { vk.enumerate_device_extension_properties(device) }.map_err(error)?;
    if !extensions.iter().any(|e| {
        e.spec_version >= 2
            && e.extension_name_as_c_str() == Ok(ash::ext::subgroup_size_control::NAME)
    }) {
        return Ok(false);
    }
    let mut group = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut group);
    let mut control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut control);
    unsafe {
        vk.get_physical_device_properties2(device, &mut props);
        vk.get_physical_device_features2(device, &mut features);
    }
    Ok(group.subgroup_size == 64
        && group
            .supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && group
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::SHUFFLE)
        && control.compute_full_subgroups == vk::TRUE)
}

fn shader_bytes(wave64: bool) -> &'static [u8] {
    if wave64 { WAVE64 } else { SHADER }
}

impl Gpu {
    pub(super) fn plan(
        ordinal: usize,
        bytes: usize,
        stats: &mut VulkanStats,
        occupied: &[[u8; 16]],
        sizes: &[usize],
        expected: Option<[u8; 16]>,
    ) -> Result<(Self, [u8; 16], [u8; 32])> {
        let instance = Instance::open()?;
        let vk = &instance.raw;
        let devices = unsafe { vk.enumerate_physical_devices() }.map_err(error)?;
        let physical = *devices
            .get(ordinal)
            .ok_or_else(|| error("unknown physical device ordinal"))?;
        let p = unsafe { vk.get_physical_device_properties(physical) };
        if p.api_version < vk::API_VERSION_1_1 {
            return Err(error("physical device requires Vulkan 1.1"));
        }
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut limits = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut ids)
            .push_next(&mut limits);
        unsafe { vk.get_physical_device_properties2(physical, &mut props) };
        if expected.is_some_and(|uuid| uuid != ids.device_uuid) {
            return Err(error("AMD device order changed during load"));
        }
        if occupied.contains(&ids.device_uuid) {
            return Err(error("Vulkan device is already assigned to a CUDA stage"));
        }
        stats.vendor_id = p.vendor_id;
        stats.device_id = p.device_id;
        stats.device_name = p
            .device_name_as_c_str()
            .map_err(error)?
            .to_string_lossy()
            .into_owned();
        let mut hash = Sha256::new();
        hash.update(b"vulkan-qwen4-routed-f32-v1");
        let wave64 = p.vendor_id == 0x1002 && supports_wave64(vk, physical)?;
        stats.wave64 = wave64;
        hash.update(shader_bytes(wave64));
        hash.update(ids.device_uuid);
        hash.update(ids.driver_uuid);
        hash.update(p.driver_version.to_le_bytes());
        let family = unsafe { vk.get_physical_device_queue_family_properties(physical) }
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| error("no compute queue"))? as u32;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let mut budget = Budget::new(vk, physical, bytes)?;
        let before = budget.free;
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        let names = [ash::ext::subgroup_size_control::NAME.as_ptr()];
        let mut control =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default().compute_full_subgroups(true);
        if wave64 {
            info = info.enabled_extension_names(&names).push_next(&mut control);
        }
        let buffer_limit = limits
            .max_memory_allocation_size
            .min(p.limits.max_storage_buffer_range as u64) as usize;
        if buffer_limit < SLOT {
            return Err(error("insufficient Vulkan buffer range"));
        }
        let device = unsafe { vk.create_device(physical, &info, None) }.map_err(error)?;
        let mut gpu = Self {
            slots: Vec::new(),
            _instance: instance,
            family,
            queue: unsafe { device.get_device_queue(family, 0) },
            device,
            pool: Default::default(),
            cmd: Default::default(),
            decode: Default::default(),
            staging: None,
            fence: Default::default(),
            descriptors: Default::default(),
            sets: Vec::new(),
            bindings: Default::default(),
            layout: Default::default(),
            wave64,
            shader: Default::default(),
            pipelines: Default::default(),
            buffers: Vec::new(),
            upload_slots: (bytes / 4 / SLOT).clamp(1, ACTIVE),
        };
        use vk::BufferUsageFlags as U;
        gpu.reserve(
            &mut budget,
            (INPUT + GAINS + gpu.upload_slots * SLOT).max(OUTPUT),
            U::TRANSFER_SRC | U::TRANSFER_DST,
            true,
        )?;
        stats.staging_bytes = bytes - budget.left;
        stats.host_staging_bytes = budget.heap_bytes(before, p.device_type).0;
        gpu.reserve(
            &mut budget,
            TABLE + INPUT + MIDDLE + OUTPUT + GAINS,
            U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST,
            false,
        )?;
        // Use a tightly packed layer per descriptor where possible. If an
        // explicit small budget requires eviction, every slot must instead
        // accommodate the largest bank triple that might occupy it.
        let full = !sizes.is_empty() && sizes.iter().sum::<usize>() * EXPERTS <= budget.left;
        let fallback_bytes = budget.left.min(40 * EXPERTS * SLOT);
        let mut reserve = |size: usize, count: usize| -> Result<()> {
            let per_buffer = (buffer_limit / size).min(EXPERTS);
            for start in (0..count).step_by(per_buffer) {
                let rows = (count - start).min(per_buffer);
                let buffer = gpu.buffers.len() - CACHE;
                gpu.reserve(
                    &mut budget,
                    rows * size,
                    U::STORAGE_BUFFER | U::TRANSFER_DST,
                    false,
                )?;
                gpu.slots.extend((0..rows).map(|row| Slot {
                    buffer,
                    offset: row * size,
                    size,
                }));
            }
            Ok(())
        };
        if full {
            for &size in sizes {
                reserve(size, EXPERTS)?;
            }
        } else {
            let stride = sizes.iter().copied().max().unwrap_or(SLOT);
            reserve(stride, fallback_bytes / stride)?;
        }
        stats.slots = gpu.slots.len();
        if stats.slots < gpu.upload_slots {
            return Err(error("insufficient Vulkan expert slots"));
        }
        stats.device_bytes = bytes - budget.left - stats.staging_bytes;
        (stats.host_heap_bytes, stats.device_heap_bytes) = budget.heap_bytes(before, p.device_type);
        stats.device_capacity_bytes = budget.device_capacity(p.device_type);
        // Keep the buffers unbound until their model has passed admission.
        Ok((gpu, ids.device_uuid, hash.finalize().into()))
    }

    fn reserve(
        &mut self,
        budget: &mut Budget,
        size: usize,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<()> {
        let d = &self.device;
        let info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(usage);
        self.buffers.push(Buffer::default());
        let b = self.buffers.last_mut().unwrap();
        unsafe {
            b.handle = d.create_buffer(&info, None).map_err(error)?;
            let req = d.get_buffer_memory_requirements(b.handle);
            let (index, coherent) = budget.charge(req, host)?;
            b.coherent = coherent;
            b.memory_type = index;
            b.size = req.size;
            Ok(())
        }
    }

    pub(super) fn prepare(&mut self) -> Result<()> {
        let d = &self.device;
        let n = self.buffers.len() - CACHE;
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let compute = vk::ShaderStageFlags::COMPUTE;
        let bindings = [0, 1].map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(storage)
                .descriptor_count(1)
                .stage_flags(compute)
        });
        let sizes = [vk::DescriptorPoolSize {
            ty: storage,
            descriptor_count: (2 * n) as u32,
        }];
        let words = ash::util::read_spv(&mut std::io::Cursor::new(shader_bytes(self.wave64)))?;
        unsafe {
            // Only allocate once every buffer has passed both its heap and plan budget.
            for b in &mut self.buffers {
                let info = vk::MemoryAllocateInfo::default()
                    .memory_type_index(b.memory_type)
                    .allocation_size(b.size);
                b.memory = d.allocate_memory(&info, None).map_err(error)?;
                d.bind_buffer_memory(b.handle, b.memory, 0).map_err(error)?;
            }
            // Each allocation is dedicated. Keep the whole staging allocation
            // mapped until teardown and keep noncoherent flushes at submission.
            self.staging = Some(
                d.map_memory(
                    self.buffers[STAGING].memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(error)?
                .expose_provenance(),
            );
            let info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(self.family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            self.pool = d.create_command_pool(&info, None).map_err(error)?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1);
            self.cmd = d.allocate_command_buffers(&info).map_err(error)?[0];
            self.fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(error)?;
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            self.bindings = d.create_descriptor_set_layout(&info, None).map_err(error)?;
            let info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(n as u32)
                .pool_sizes(&sizes);
            self.descriptors = d.create_descriptor_pool(&info, None).map_err(error)?;
            let layouts = vec![self.bindings; n];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.descriptors)
                .set_layouts(&layouts);
            self.sets = d.allocate_descriptor_sets(&info).map_err(error)?;
            for (i, &set) in self.sets.iter().enumerate() {
                for (binding, index) in [CACHE + i, PANEL_BUFFER].into_iter().enumerate() {
                    let buffer = [vk::DescriptorBufferInfo::default()
                        .buffer(self.buffers[index].handle)
                        .range(vk::WHOLE_SIZE)];
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(storage)
                        .buffer_info(&buffer);
                    d.update_descriptor_sets(&[write], &[]);
                }
            }
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(compute)
                .size((PUSH * 4) as u32)];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts[..1])
                .push_constant_ranges(&ranges);
            self.layout = d.create_pipeline_layout(&info, None).map_err(error)?;
            let info = vk::ShaderModuleCreateInfo::default().code(&words);
            self.shader = d.create_shader_module(&info, None).map_err(error)?;
            let infos = [
                c"gate_up",
                c"down",
                c"combine",
                c"gate_pair",
                c"down_pair",
                c"gate_four",
                c"down_four",
            ]
            .map(|name| {
                let mut stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(compute)
                    .module(self.shader)
                    .name(name);
                if self.wave64 {
                    stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                }
                vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(self.layout)
            });
            match d.create_compute_pipelines(vk::PipelineCache::null(), &infos, None) {
                Ok(pipelines) => self.pipelines.copy_from_slice(&pipelines),
                Err((partial, e)) => {
                    for p in partial {
                        d.destroy_pipeline(p, None);
                    }
                    return Err(error(e));
                }
            }
        }
        Ok(())
    }

    // Map the full dedicated allocation: WHOLE_SIZE then covers the last
    // noncoherent atom without touching a neighboring allocation.
    fn mapped(&self, direction: Transfer, transfer: impl FnOnce(*mut u8)) -> Result<()> {
        let b = &self.buffers[STAGING];
        let d = &self.device;
        let range = [vk::MappedMemoryRange::default()
            .memory(b.memory)
            .size(vk::WHOLE_SIZE)];
        unsafe {
            // submit owns this mapping exclusively until its fence completes.
            let address = self
                .staging
                .ok_or_else(|| error("missing staging mapping"))?;
            let ptr = ptr::with_exposed_provenance_mut::<u8>(address);
            let read = if matches!(direction, Transfer::Readback) && !b.coherent {
                d.invalidate_mapped_memory_ranges(&range)
            } else {
                Ok(())
            };
            let result = read.and_then(|_| {
                transfer(ptr.cast());
                if matches!(direction, Transfer::Upload) && !b.coherent {
                    d.flush_mapped_memory_ranges(&range)
                } else {
                    Ok(())
                }
            });
            result.map_err(error)
        }
    }

    fn copy(
        &self,
        cmd: vk::CommandBuffer,
        src: usize,
        from: usize,
        dst: usize,
        to: usize,
        size: usize,
    ) {
        let region = vk::BufferCopy::default()
            .src_offset(from as u64)
            .dst_offset(to as u64)
            .size(size as u64);
        unsafe {
            self.device.cmd_copy_buffer(
                cmd,
                self.buffers[src].handle,
                self.buffers[dst].handle,
                &[region],
            );
        }
    }

    fn barrier(
        &self,
        cmd: vk::CommandBuffer,
        src: vk::PipelineStageFlags,
        write: vk::AccessFlags,
        dst: vk::PipelineStageFlags,
        read: vk::AccessFlags,
    ) {
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(write)
            .dst_access_mask(read);
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                src,
                dst,
                vk::DependencyFlags::empty(),
                &[memory],
                &[],
                &[],
            );
        }
    }

    // A synchronous lease. Only the first wave uploads the activation panel;
    // the last downloads all original (token, rank) positions. The command pool
    // and host buffer remain exclusively borrowed through fence completion.
    pub(super) fn submit(
        &mut self,
        banks: &[ExpertBank<'_>; 3],
        jobs: &[Job],
        upload: bool,
        input: &[f32],
        result: (&mut [f32], &[[f32; ACTIVE]]),
        parallel: Option<impl FnOnce() -> Result<()>>,
    ) -> Result<(usize, usize)> {
        let (output, gains) = result;
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let sizes = banks.each_ref().map(|b| b.rows * b.stride);
        let size: usize = sizes.iter().sum();
        assert!(size_of_val(input) <= INPUT && size_of_val(output) <= OUTPUT);
        assert!(size <= SLOT && (!upload || jobs.len() <= self.upload_slots));
        if jobs.iter().any(|j| self.slots[j.slot].size < size) {
            return Err(error("expert bank exceeds reserved slot"));
        }
        let d = &self.device;
        let routes = grouped_routes(jobs, &self.slots);
        let mut packed = [0u32; ROUTES];
        for (word, &(_, descriptor, _)) in packed.iter_mut().zip(&routes) {
            *word = descriptor;
        }
        let size_table = routes.len() * 4;
        assert!((4..=TABLE).contains(&size_table));
        let key = (!upload
            && input.len() == WIDTH
            && gains.len() == 1
            && routes.len() == ACTIVE
            && routes.iter().all(|r| r.0 == routes[0].0 && r.2 == 1))
        .then(|| (routes[0].0, sizes, banks.each_ref().map(|b| b.kind)));
        assert!(size_of_val(gains) <= GAINS);
        assert!(gains.is_empty() || output.len() == gains.len() * WIDTH);
        if upload || !input.is_empty() || !gains.is_empty() {
            // Routed::run bounds each input by INPUT, each bank triple by SLOT,
            // and each upload by upload_slots. The CPU read follows the fence.
            self.mapped(Transfer::Upload, |p| unsafe {
                ptr::copy_nonoverlapping(input.as_ptr().cast(), p, size_of_val(input));
                ptr::copy_nonoverlapping(gains.as_ptr().cast(), p.add(INPUT), size_of_val(gains));
                // Use the unused upload area for the changing route table.
                if key.is_some() {
                    ptr::copy_nonoverlapping(
                        packed.as_ptr().cast(),
                        p.add(INPUT + GAINS),
                        size_table,
                    );
                }
                if upload {
                    let mut pos = INPUT + GAINS;
                    for job in jobs {
                        for (b, n) in banks.iter().zip(sizes) {
                            let start = job.expert * n;
                            ptr::copy_nonoverlapping(
                                b.data[start..start + n].as_ptr(),
                                p.add(pos),
                                n,
                            );
                            pos += n;
                        }
                    }
                }
            })?;
        }
        let (cmd, launches) = if let Some(&cmd) = key.as_ref().and_then(|k| self.decode.get(k)) {
            // Two single-descriptor projections and the final weighted sum.
            (cmd, 3)
        } else {
            let cmd = unsafe {
                if key.is_some() {
                    let info = vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .command_buffer_count(1);
                    d.allocate_command_buffers(&info).map_err(error)?[0]
                } else {
                    d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                        .map_err(error)?;
                    self.cmd
                }
            };
            let flags = if key.is_some() {
                vk::CommandBufferUsageFlags::empty()
            } else {
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
            };
            unsafe {
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(flags))
                    .map_err(error)?;
            }
            if !input.is_empty() {
                self.copy(cmd, STAGING, 0, PANEL_BUFFER, TABLE, size_of_val(input));
            }
            if !gains.is_empty() {
                self.copy(
                    cmd,
                    STAGING,
                    INPUT,
                    PANEL_BUFFER,
                    TABLE + INPUT + MIDDLE + OUTPUT,
                    size_of_val(gains),
                );
            }
            if upload {
                for (i, job) in jobs.iter().enumerate() {
                    self.copy(
                        cmd,
                        STAGING,
                        INPUT + GAINS + i * size,
                        CACHE + self.slots[job.slot].buffer,
                        self.slots[job.slot].offset,
                        size,
                    );
                }
            }
            if key.is_some() {
                self.copy(cmd, STAGING, INPUT + GAINS, PANEL_BUFFER, 0, size_table);
            } else {
                unsafe {
                    let bytes = std::slice::from_raw_parts(packed.as_ptr().cast(), size_table);
                    d.cmd_update_buffer(cmd, self.buffers[PANEL_BUFFER].handle, 0, bytes);
                }
            }
            self.barrier(
                cmd,
                S::TRANSFER,
                A::TRANSFER_WRITE,
                S::COMPUTE_SHADER,
                A::SHADER_READ,
            );
            let mut launches = 0;
            let mut push = [0u32; PUSH];
            push[1] = sizes[0] as u32;
            push[2] = (sizes[0] + sizes[1]) as u32;
            push[4..7].copy_from_slice(&banks.each_ref().map(|b| b.kind));
            let bind = vk::PipelineBindPoint::COMPUTE;
            for (phase, rows) in [INTERMEDIATE, WIDTH].into_iter().enumerate() {
                if phase == 1 {
                    self.barrier(
                        cmd,
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        S::COMPUTE_SHADER,
                        A::SHADER_READ,
                    );
                }
                push[3] = 0;
                for group in routes.chunk_by(|a, b| a.0 == b.0 && a.2 == b.2) {
                    let set = self.sets[group[0].0];
                    let span = group[0].2;
                    let pipeline = match span {
                        4 => phase + 5,
                        2 => phase + 3,
                        _ => phase,
                    };
                    unsafe {
                        d.cmd_bind_pipeline(cmd, bind, self.pipelines[pipeline]);
                        d.cmd_bind_descriptor_sets(cmd, bind, self.layout, 0, &[set], &[]);
                        let bytes =
                            std::slice::from_raw_parts(push.as_ptr().cast(), size_of_val(&push));
                        d.cmd_push_constants(
                            cmd,
                            self.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytes,
                        );
                        d.cmd_dispatch(cmd, rows as u32, (group.len() / span) as u32, 1);
                    }
                    push[3] += group.len() as u32;
                    launches += 1;
                }
            }
            if !gains.is_empty() {
                // The previous phases may still be reading the input and writing
                // the ranked results. The combine pipeline aliases the input only.
                self.barrier(
                    cmd,
                    S::COMPUTE_SHADER,
                    A::SHADER_READ | A::SHADER_WRITE,
                    S::COMPUTE_SHADER,
                    A::SHADER_READ | A::SHADER_WRITE,
                );
                unsafe {
                    d.cmd_bind_pipeline(cmd, bind, self.pipelines[2]);
                    d.cmd_dispatch(cmd, (WIDTH / 64) as u32, gains.len() as u32, 1);
                }
                launches += 1;
            }
            if !output.is_empty() {
                // All transfer reads must finish before readback reuses
                // their staging bytes. Compute must also finish writing the result.
                self.barrier(
                    cmd,
                    S::COMPUTE_SHADER | S::TRANSFER,
                    A::SHADER_WRITE | A::TRANSFER_READ,
                    S::TRANSFER,
                    A::TRANSFER_READ | A::TRANSFER_WRITE,
                );
                let source = if gains.is_empty() { INPUT + MIDDLE } else { 0 };
                self.copy(
                    cmd,
                    PANEL_BUFFER,
                    TABLE + source,
                    STAGING,
                    0,
                    size_of_val(output),
                );
                self.barrier(cmd, S::TRANSFER, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
            }
            unsafe {
                d.end_command_buffer(cmd).map_err(error)?;
            }
            if let Some(k) = key {
                self.decode.insert(k, cmd);
            }
            (cmd, launches)
        };
        unsafe {
            d.reset_fences(&[self.fence]).map_err(error)?;
            let buffers = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&buffers);
            d.queue_submit(self.queue, &[submit], self.fence)
                .map_err(error)?;
        }
        // Always wait, including when the independent computation failed.
        let other = parallel.map(|work| work());
        unsafe {
            d.wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(error)?;
        }
        other.transpose()?;
        if !output.is_empty() {
            self.mapped(Transfer::Readback, |p| unsafe {
                ptr::copy_nonoverlapping(p, output.as_mut_ptr().cast(), size_of_val(output));
            })?;
        }
        Ok((if upload { jobs.len() * size } else { 0 }, launches))
    }
}

fn grouped_routes(jobs: &[Job], slots: &[Slot]) -> Vec<(usize, u32, usize)> {
    // Use a common width for a short upload wave to avoid tail launches.
    let small = jobs.len() <= 16 && jobs.iter().map(|j| j.routes.len()).sum::<usize>() <= 16;
    let width = if small {
        [4, 2, 1]
            .into_iter()
            .find(|&n| jobs.iter().all(|j| j.routes.len().is_multiple_of(n)))
            .unwrap()
    } else {
        4
    };
    let mut routes = Vec::with_capacity(jobs.iter().map(|j| j.routes.len()).sum());
    for job in jobs {
        let Slot { buffer, offset, .. } = slots[job.slot];
        debug_assert!(offset.is_multiple_of(ROUTES) && u32::try_from(offset).is_ok());
        let base = offset as u32;
        let mut rest = job.routes.as_slice();
        for span in [4, 2, 1].into_iter().filter(|&s| s <= width) {
            let (batch, tail) = rest.split_at(rest.len() / span * span);
            routes.extend(batch.iter().map(|&r| (buffer, base | r, span)));
            rest = tail;
        }
    }
    // Stable ordering keeps each simultaneous group within one expert.
    routes.sort_by_key(|r| (r.2, r.0));
    routes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_verified_secondary_connectorless_amd_cards_get_compute_headroom() -> Result<()> {
        let root = tempfile::tempdir()?;
        let card = root.path().join("card3");
        assert!(!headless_node(&card));
        std::fs::create_dir_all(card.join("device"))?;
        std::fs::write(card.join("device/vendor"), "0x1002\n")?;
        assert!(!headless_node(&card));
        std::fs::write(card.join("device/boot_vga"), "1")?;
        assert!(!headless_node(&card));
        std::fs::write(card.join("device/boot_vga"), "0")?;
        assert!(headless_node(&card));
        std::fs::create_dir(card.join("card3-DP-1"))?;
        assert!(!headless_node(&card));
        Ok(())
    }

    #[test]
    fn amd_uses_only_the_available_dedicated_heap() {
        let gib = 1u64 << 30;
        let mut sizes = [432 << 12; 40];
        sizes[..10].fill(564 << 12);
        sizes[39] = 754 << 12;
        let one = (432 + 32) << 20;
        assert!(amd_layers(one - 1, &sizes).is_none());
        let (layer, bytes) = amd_layers(one, &sizes).unwrap();
        assert_eq!(layer, 10..11);
        assert_eq!(bytes, one as usize);
        // A dedicated heap with exactly enough for 18 layers must not
        // lose a complete layer to a second desktop allowance.
        let free = crate::placement::usable(8160 << 20, 8176 << 20, Some(false));
        let (layers, bytes) = amd_layers(free as u64, &sizes).unwrap();
        assert_eq!(layers.len(), 18);
        assert!(bytes <= free);
        let (bc, bytes) = amd_layers(6 * gib, &sizes).unwrap();
        // This argument is the usable grant after desktop headroom.
        // Fourteen contiguous 432 MiB layers and staging need 6,080 MiB.
        assert_eq!(bc, 10..24);
        assert_eq!(bytes, (14 * 432 + 32) << 20);
        assert_eq!(amd_layers(bytes as u64 - 1, &sizes).unwrap().0.len(), 13);
        let (mi, bytes) = amd_layers(30 * gib, &sizes).unwrap();
        assert_eq!(mi, 0..40);
        assert_eq!(bytes, sizes.iter().sum::<usize>() * EXPERTS + (32 << 20));
        assert!(amd_layers(4 * gib, &sizes).unwrap().0.len() < bc.len());
    }

    #[test]
    fn mixed_groups_preserve_all_ranks_and_never_cross_expert_boundaries() {
        let slots: Vec<_> = (0..PANEL)
            .map(|i| Slot {
                buffer: i / 12,
                offset: (i % 12) * SLOT,
                size: SLOT,
            })
            .collect();
        for n in 1..=PANEL {
            let jobs: Vec<_> = (0..ACTIVE)
                .map(|i| Job {
                    expert: i,
                    slot: 3 * i,
                    routes: (0..n).map(|t| (t * ACTIVE + i) as u32).collect(),
                })
                .collect();
            let grouped = grouped_routes(&jobs, &slots);
            let mut seen = vec![false; n * ACTIVE];
            for group in grouped.chunk_by(|a, b| (a.0, a.2) == (b.0, b.2)) {
                let span = group[0].2;
                assert!(matches!(span, 1 | 2 | 4));
                assert!(group.len().is_multiple_of(span));
                for same in group.chunks(span) {
                    for &(bank, desc, _) in same {
                        let rank = desc as usize & 511;
                        let slot = slots[jobs[rank % ACTIVE].slot];
                        assert_eq!((bank, desc as usize & !511), (slot.buffer, slot.offset));
                        assert_eq!(same[0].1 & !511, desc & !511);
                        assert!(!std::mem::replace(&mut seen[rank], true));
                    }
                }
            }
            assert!(seen.into_iter().all(|present| present));
        }
    }

    #[test]
    fn descriptors_preserve_slot_and_rank_across_batches() {
        let mut jobs = Vec::new();
        for i in 0..ACTIVE {
            jobs.push(Job {
                expert: i,
                slot: (i * 137 + 255) % 512,
                routes: (0..PANEL).map(|t| (t * ACTIVE + i) as u32).collect(),
            });
        }
        for width in [48, 256] {
            let slots: Vec<_> = (0..512)
                .map(|i| Slot {
                    buffer: i / width,
                    offset: (i % width) * SLOT,
                    size: SLOT,
                })
                .collect();
            let grouped = grouped_routes(&jobs, &slots);
            assert!(grouped.is_sorted_by_key(|r| (r.2, r.0)));
            for group in grouped.chunks_exact(4) {
                for row in group {
                    assert_eq!(row.2, 4);
                    assert_eq!(group[0].1 & !511, row.1 & !511);
                    assert_eq!(group[0].0, row.0);
                }
            }
            let mut rows = [None; PANEL * ACTIVE];
            for (buffer, packed, _) in grouped {
                let r = packed as usize & 511;
                assert!(
                    rows[r]
                        .replace(buffer * width + (packed as usize & !511) / SLOT)
                        .is_none()
                );
            }
            for (r, slot) in rows.iter().enumerate() {
                assert_eq!(*slot, Some(jobs[r % ACTIVE].slot));
            }
        }
    }

    const REQUEST: vk::MemoryRequirements = vk::MemoryRequirements {
        size: 512,
        alignment: 64,
        memory_type_bits: 3,
    };

    fn budget() -> Budget {
        use vk::MemoryPropertyFlags as F;
        let mut properties = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            memory_type_count: 2,
            ..Default::default()
        };
        properties.memory_types[0].property_flags = F::HOST_VISIBLE;
        properties.memory_heaps[1].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        properties.memory_types[1].heap_index = 1;
        properties.memory_types[1].property_flags = F::DEVICE_LOCAL | F::HOST_VISIBLE;
        Budget {
            reported: true,
            reserve: crate::placement::free_reserve(None) as u64,
            properties,
            free: [1024; vk::MAX_MEMORY_HEAPS],
            left: 2048,
        }
    }

    #[test]
    fn unified_heap_charges_host_staging_and_device_buffers_together() {
        let mut budget = budget();
        budget.free[0] = 0;
        let before = budget.free;
        assert_eq!(budget.charge(REQUEST, true).unwrap(), (1, false));
        assert_eq!(budget.charge(REQUEST, false).unwrap(), (1, false));
        assert!(budget.charge(REQUEST, true).is_err());
        assert_eq!(budget.left, 1024);
        assert_eq!(
            budget.heap_bytes(before, vk::PhysicalDeviceType::INTEGRATED_GPU),
            (1024, 0)
        );
    }

    #[test]
    fn discrete_staging_can_span_host_and_local_heaps() {
        let mut budget = budget();
        budget.free[0] = REQUEST.size;
        let before = budget.free;
        assert_eq!(budget.charge(REQUEST, true).unwrap(), (0, false));
        assert_eq!(budget.charge(REQUEST, true).unwrap(), (1, false));
        assert_eq!(budget.charge(REQUEST, false).unwrap(), (1, false));
        assert_eq!(
            budget.heap_bytes(before, vk::PhysicalDeviceType::DISCRETE_GPU),
            (512, 1024)
        );
    }
}
