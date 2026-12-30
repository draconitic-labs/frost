//! Hybrid CUDA reservations. Layers execute serially on a stage. A projection
//! or routed launch pins only its own weights until its synchronous return.
use super::*;
use crate::{device::Device, qwen::moe::ACTIVE};
use std::ops::Range;

pub(super) struct Stage<'a> {
    device: &'a Device,
    plan: Plan,
}

/// Stream the largest immutable launch beside token gathers, model controls,
/// the complete score panel and sampling buffers.
pub(crate) fn host_working_set(peak: usize, vocab: usize) -> usize {
    let arena = crate::device::indexed::stage_bytes();
    // Allow both stages their reusable host buffers plus offsets and page views.
    let staging = if arena == 0 {
        0
    } else {
        2 * (arena + (4 << 20))
    };
    peak + (128 << 20)
        + (4 * PANEL + 64) * vocab
        + staging
        + if crate::device::pool::enabled() {
            2 << 20
        } else {
            0
        }
}

pub(crate) fn host_budget(program: DeltaProgram, positions: usize, cuda: bool) -> usize {
    let n = positions.min(CONTEXT as usize);
    let sparse = DEPTH / 4;
    let history = if program == DeltaProgram::Legacy {
        QsaState::state_budget(n)
    } else {
        QsaState::compact_host_budget(n, cuda)
    };
    sparse * history + (DEPTH - sparse) * DeltaState::state_budget_for(n, program) + (128 << 10)
}

pub(crate) struct Plan {
    pub(crate) scratch: usize,
    heap: usize,
    configured: usize,
    pub(crate) floor: usize,
    pub(crate) recurrent: usize,
    indexed: usize,
}

impl Plan {
    pub(crate) fn new(
        layers: Range<usize>,
        program: DeltaProgram,
        vocab: usize,
        heap: usize,
        configured: usize,
        working_set: usize,
    ) -> Self {
        let sparse = layers.end / 4 - layers.start / 4;
        let recurrent = (layers.len() - sparse) * DeltaState::cuda_budget(program);
        let indexed = if program == DeltaProgram::Legacy {
            0
        } else {
            sparse
        };
        // Shared work buffers can grow while the old allocation is still live.
        // 32 MiB covers two indexed partial buffers (16 x 16 x 33 x 258
        // floats each), row pointers, inputs, routed outputs, ranker and a
        // legacy replay journal. Also allow two full score panels on the head.
        let scratch = (32 << 20)
            + if indexed > 0 {
                crate::device::indexed::stage_bytes() + crate::device::pool::scratch()
            } else {
                0
            }
            + if layers.end == DEPTH {
                2 * PANEL * vocab * 4
            } else {
                0
            };
        Self {
            scratch,
            heap,
            configured,
            // A smaller original budget already routes oversized launches to CPU.
            floor: working_set.min(configured),
            recurrent,
            indexed,
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.heap.saturating_sub(self.scratch + self.floor)
    }

    pub(crate) fn budget(&self, positions: usize) -> usize {
        // Even an idle model must preserve its launch floor and scratch.
        if positions > CONTEXT as usize || self.scratch + self.floor > self.heap {
            return usize::MAX;
        }
        if positions == 0 {
            return 0;
        }
        self.recurrent + self.indexed_bytes(positions)
    }

    pub(crate) fn indexed_bytes(&self, positions: usize) -> usize {
        // A private verifier shares sealed pages. One incomplete page may
        // be copied per layer; newly opened pages fit the promised extent.
        self.indexed
            * (QsaState::compact_device_budget(positions) + QsaState::compact_device_budget(1))
    }

    pub(crate) fn limit(&self, total: usize) -> Option<usize> {
        // Scratch allocations persist across requests, including on release.
        (self.budget(0) == 0 && total <= self.capacity())
            .then(|| self.configured.min(self.heap - self.scratch - total))
    }
}

// Rank-two tensors are projected individually. A routed launch can require
// two expert banks (gate and up) for every assignment in a full panel. Use
// twice the largest slab, even if assignments alias or run on Vulkan.
#[derive(Clone, Copy, Default)]
pub(crate) struct WorkingSet {
    pub(crate) peak: usize,
    pub(crate) shared: usize,
    pub(crate) experts: usize,
}

pub(crate) fn working_set<'a>(
    layouts: impl Iterator<Item = (&'a str, &'a [usize], usize)>,
    layers: &Range<usize>,
) -> WorkingSet {
    let mut set = WorkingSet::default();
    for (name, dims, bytes) in layouts {
        let owner = name
            .strip_prefix("blk.")
            .and_then(|s| s.split_once('.'))
            .and_then(|(i, _)| i.parse::<usize>().ok());
        let final_stage = layers.end == DEPTH;
        let mtp = owner == Some(DEPTH);
        if !(owner.is_some_and(|i| layers.contains(&i))
            || (final_stage && (name.starts_with("output") || mtp)))
        {
            continue;
        }
        // Reserve sufficient space for the optional proposer as before, but
        // only report the target's banks in a normal placement plan.
        let peak = match dims {
            [_, _] => {
                if !mtp {
                    set.shared += bytes;
                }
                bytes
            }
            [_, _, experts] => {
                if !mtp {
                    set.experts += bytes;
                }
                (bytes / experts).saturating_mul(2 * (PANEL * ACTIVE).min(*experts))
            }
            _ => continue,
        };
        set.peak = set.peak.max(peak);
    }
    set
}

pub(super) fn stages<'a>(
    weights: &Weights<'_>,
    device: Option<&'a Device>,
    split: Option<(usize, &'a Device)>,
    program: DeltaProgram,
    vocab: usize,
) -> Vec<Stage<'a>> {
    let Some(first) = device else {
        return Vec::new();
    };
    let stage = |device: &'a Device, layers: Range<usize>| {
        let (heap, configured) = device.hybrid_limits();
        let largest = working_set(weights.layouts(), &layers).peak;
        let mut plan = Plan::new(layers, program, vocab, heap, configured, largest);
        // Only an unsplit native prompt may own an additional residual grid.
        if split.is_none() && program != DeltaProgram::Legacy {
            plan.scratch += device.residual_storage();
        }
        Stage { device, plan }
    };
    match split {
        Some((at, second)) => vec![stage(first, 0..at), stage(second, at..DEPTH)],
        None => vec![stage(first, 0..DEPTH)],
    }
}

impl TextModel<'_> {
    pub(crate) fn cuda_floor(&self, i: usize) -> usize {
        self.cuda[i].plan.floor
    }

    /// Persistent request credits after preserving the stage working set.
    /// Primary then secondary, or empty for a CPU model.
    pub(crate) fn cuda_capacity(&self) -> Vec<usize> {
        self.cuda.iter().map(|s| s.plan.capacity()).collect()
    }

    pub(crate) fn cuda_budget(&self, positions: usize) -> Vec<usize> {
        self.cuda.iter().map(|s| s.plan.budget(positions)).collect()
    }

    /// Match sparse histories to stages in the original layer order. The
    /// recurrent state, scratch and each verifier tail retain full charges.
    pub(crate) fn shared_indexed(
        &self,
        request: &TextRequest,
        seen: &mut std::collections::HashSet<usize>,
    ) -> (usize, Vec<usize>) {
        let mut host = 0;
        let mut credits = request.tail.iter().filter_map(|state| match state {
            History::Sparse(q) => {
                let (bytes, cuda) = q.shared_bytes(seen);
                host += bytes;
                Some(cuda)
            }
            History::Delta(_) => None,
        });
        let device = self
            .cuda
            .iter()
            .map(|s| credits.by_ref().take(s.plan.indexed).sum())
            .collect();
        // On CPU the iterator still has all the host histories to visit.
        credits.for_each(|bytes| debug_assert_eq!(bytes, 0));
        (host, device)
    }

    /// Validate all stages before evicting anything. Totals include every
    /// active request and retained prefix. Release restores cache headroom.
    pub(crate) fn apply_cuda_reservations(&self, totals: &[usize]) -> Result<()> {
        if totals.len() != self.cuda.len() {
            return Err(invalid("wrong number of hybrid CUDA stage reservations"));
        }
        let limits = self
            .cuda
            .iter()
            .zip(totals)
            .enumerate()
            .map(|(i, (s, &total))| {
                s.plan.limit(total).ok_or_else(|| {
                    std::io::Error::other(format!(
                        "hybrid CUDA stage {i} requires {total} state bytes, capacity {}",
                        s.plan.capacity()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for (stage, limit) in self.cuda.iter().zip(limits) {
            stage.device.resize_weight_cache(limit);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DeltaProgram::*;

    fn plan(layers: Range<usize>, program: DeltaProgram) -> Plan {
        Plan::new(layers, program, 2048, 512 << 20, 400 << 20, 128 << 20)
    }

    #[test]
    fn split_and_page_boundaries() {
        for program in [Legacy, Native11, Native24] {
            let whole = plan(0..DEPTH, program);
            let first = plan(0..27, program);
            let second = plan(27..DEPTH, program);
            let mut prev = 0;
            for n in [0, 1, 63, 64, 65, 1024, CONTEXT as usize] {
                let bytes = whole.budget(n);
                assert_eq!(bytes, first.budget(n) + second.budget(n));
                assert!(bytes >= prev);
                prev = bytes;
            }
            assert_eq!(whole.budget(usize::MAX), usize::MAX);
            assert_eq!(whole.budget(1), whole.budget(64));
            let page = QsaState::compact_device_budget(1);
            if program == Legacy {
                assert_eq!(whole.budget(1), 30 * 32 * 128 * 128 * 4);
                assert_eq!(whole.budget(65), whole.budget(1));
                assert_eq!(plan(39..40, program).budget(65), 0);
            } else {
                assert_eq!(whole.budget(65) - whole.budget(64), 10 * page);
                assert_eq!(plan(39..40, program).budget(65), 3 * page);
                assert_eq!(first.budget(65) - first.budget(64), 6 * page);
            }
        }
    }

    #[test]
    fn capacity_protects_head_scratch_and_restores_cache() {
        let first = plan(0..28, Native11);
        let last = plan(28..DEPTH, Native11);
        assert_eq!(first.capacity() - last.capacity(), 2 * PANEL * 2048 * 4);
        assert_eq!(last.limit(last.capacity()), Some(128 << 20));
        assert_eq!(last.limit(last.capacity() + 1), None);
        assert_eq!(last.limit(0), Some(400 << 20));
        let small = Plan::new(0..28, Legacy, 0, 32 << 20, 8 << 20, 128 << 20);
        assert_eq!(small.capacity(), 0);
        assert_eq!(small.limit(0), None);
        assert!(small.budget(0) > small.capacity());
        let no_scratch = Plan::new(0..28, Native11, 0, 1, 0, 0);
        assert_eq!(no_scratch.limit(0), None);
        assert!(no_scratch.budget(0) > no_scratch.capacity());
        assert_eq!(small.limit(1), None);
        let head = Plan::new(39..DEPTH, Legacy, 2048, 64 << 20, 64 << 20, 8 << 20);
        assert_eq!(head.budget(1), 0);
        assert_eq!(head.limit(0), Some((32 << 20) - 2 * PANEL * 2048 * 4));
        let tiny = Plan::new(39..DEPTH, Legacy, 2048, 40 << 20, 40 << 20, 8 << 20);
        assert!(tiny.budget(1) > tiny.capacity());
    }

    #[test]
    fn bound_weights_include_routed_panel_and_final_head() {
        let layouts = [
            ("blk.0.attn.weight", &[1, 500][..], 500),
            ("blk.27.ffn_gate_exps.weight", &[1, 3, 256][..], 3 * 256),
            ("blk.28.attn.weight", &[1, 100][..], 100),
            ("output.weight", &[1, 800][..], 800),
            ("token_embd.weight", &[1, 3000][..], 3000),
        ];
        assert_eq!(
            working_set(layouts.into_iter(), &(0..28)).peak,
            2 * 16 * 8 * 3
        );
        assert_eq!(working_set(layouts.into_iter(), &(28..DEPTH)).peak, 800);
        assert_eq!(working_set(layouts.into_iter(), &(0..27)).peak, 500);
    }
}
