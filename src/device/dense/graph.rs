//! Graphs are owned by exactly one resident stage. They reference only its
//! immutable weights and fixed scratch addresses, never request page pointers.
use super::{Device, DeviceStats, error};
use cudarc::driver::{CudaContext, CudaGraph, CudaStream, sys};
use std::{io, sync::Arc};

const SLOTS: usize = 8;
const SLOT_BYTES: usize = 4 << 20;
pub(super) const RESERVE: usize = SLOTS * SLOT_BYTES;

pub(super) fn requested() -> bool {
    std::env::var_os("DRACONITIC_CUDA_GRAPHS").as_deref() == Some(std::ffi::OsStr::new("1"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    pub rows: usize,
    pub live: usize,
}

struct Entry {
    shape: Shape,
    graph: CudaGraph,
    // Recording submits no work. Charge logical kernels once per actual launch.
    work: DeviceStats,
}

pub(super) struct Cache {
    #[cfg(test)]
    pub(super) reject_capture: bool,
    entries: Vec<Entry>,
    stream: Arc<CudaStream>,
}

impl Drop for Cache {
    fn drop(&mut self) {
        // In a split model another device may currently be bound.
        let _ = self.stream.context().bind_to_thread();
    }
}

impl Cache {
    pub(super) fn new(d: &Device, layers: usize) -> Option<Self> {
        // 10 compact or 14 GGUF kernel nodes per block and at most one final norm.
        if layers > 64 {
            return None;
        }
        // Use a private cudarc wrapper for the same retained primary context.
        // Its single-stream launches do not wait on events recorded outside
        // capture. Other users retain their ordinary event tracking.
        let ctx = CudaContext::new(d.context().ordinal()).ok()?;
        if &ctx != d.context() || ctx.is_managing_stream_synchronization() {
            return None;
        }
        // SAFETY: Stage borrows the owning Device for its entire lifetime.
        // This wrapper never escapes it. All copies, graph launches and the
        // completion fence run on this same nonblocking stream, in order.
        let stream = unsafe { ctx.wrap_borrowed_stream(d.stream.cu_stream()) };
        Some(Self {
            #[cfg(test)]
            reject_capture: false,
            entries: Vec::with_capacity(SLOTS),
            stream,
        })
    }

    fn capture(
        &self,
        shape: Shape,
        record: impl FnOnce(&CudaStream, &mut DeviceStats) -> io::Result<()>,
    ) -> Option<Entry> {
        let st = &self.stream;
        let before = st.context().mem_get_info().ok()?.0;
        st.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .ok()?;
        let mut work = DeviceStats::default();
        let recorded = record(st, &mut work);
        // End even a failed recording. No captured command has run yet.
        let graph = st.end_capture(sys::CUgraphInstantiate_flags(0)).ok()??;
        recorded.ok()?;
        #[cfg(test)]
        if self.reject_capture {
            return None;
        }
        graph.upload().ok()?;
        st.synchronize().ok()?;
        // The driver owns graph storage. In addition to a hard slot/node
        // bound and an explicit placement reserve, decline visible excess.
        let after = st.context().mem_get_info().ok()?.0;
        if before.saturating_sub(after) > SLOT_BYTES {
            return None;
        }
        Some(Entry { shape, graph, work })
    }

    /// False means no graph was submitted and the ordinary path is safe.
    pub(super) fn launch(
        &mut self,
        shape: Shape,
        stats: &mut DeviceStats,
        record: impl FnOnce(&CudaStream, &mut DeviceStats) -> io::Result<()>,
    ) -> io::Result<bool> {
        let st = &self.stream;
        if let Some(i) = self.entries.iter().position(|entry| entry.shape == shape) {
            self.entries[i..].rotate_left(1);
            stats.dense_graph_replays += 1;
        } else {
            st.synchronize().map_err(error)?;
            if self.entries.len() == SLOTS {
                self.entries.remove(0);
            }
            let Some(entry) = self.capture(shape, record) else {
                if st.capture_status().map_err(error)?
                    != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
                {
                    return Err(error("CUDA graph capture did not end"));
                }
                st.synchronize().map_err(error)?;
                return Ok(false);
            };
            self.entries.push(entry);
            stats.dense_graph_captures += 1;
        }
        let entry = self.entries.last().unwrap();
        // A failed launch may have changed KV. Propagate it, never retry it.
        entry.graph.launch().map_err(error)?;
        stats.launches += entry.work.launches;
        stats.dense_body_launches += entry.work.dense_body_launches;
        stats.attention_launches += entry.work.attention_launches;
        stats.projected_weight_bytes += entry.work.projected_weight_bytes;
        Ok(true)
    }
}
