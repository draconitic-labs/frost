use super::{HIDDEN, PANEL, Trace, observe, sigmoid, tensor};
use crate::weights::{Tensor, Weights};
use std::{io::Result, num::NonZeroUsize};

pub(super) const EXPERTS: usize = 256;
pub(super) const ACTIVE: usize = 8;
const INTERMEDIATE: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertOrder {
    Token,
    Grouped,
    Batched,
}

struct ExpertMatrices<'a> {
    gate: Tensor<'a>,
    up: Tensor<'a>,
    down: Tensor<'a>,
}

#[derive(Default)]
struct Scratch(Vec<f32>);

// Gate and up share a launch. Down runs after they finish. Size both
// launches for disjoint routes, independently of cache hits or ID overlap.
fn native_panel(cap: usize, [gate, up, down]: [usize; 3]) -> Option<NonZeroUsize> {
    NonZeroUsize::new((cap / (gate + up).max(down) / ACTIVE).min(PANEL))
}

impl<'a> ExpertMatrices<'a> {
    fn banks(&self) -> [crate::device::ExpertBank<'a>; 3] {
        [self.gate.bank(), self.up.bank(), self.down.bank()]
    }

    fn pair_bytes(&self) -> usize {
        let [gate, up, down] = self.banks().map(|bank| bank.stride * bank.rows);
        2 * PANEL * ACTIVE * (gate + up).max(down)
    }

    fn pin_native(&mut self) -> Option<NonZeroUsize> {
        let gpu = self.gate.device()?;
        let cap = gpu.native_weight_limit()?;
        let banks = self.banks();
        let rows = native_panel(cap, banks.each_ref().map(|b| b.stride * b.rows))
            .filter(|_| banks.iter().all(|b| gpu.supports_routed(b.kind)));
        if rows.is_none() {
            // Grouped and single-token execution must make the same choice.
            self.gate = self.gate.on_host();
            self.up = self.up.on_host();
            self.down = self.down.on_host();
        }
        rows
    }

    fn pinned_batches(
        &self,
        rows: NonZeroUsize,
        routes: &[Route],
        inputs: &[f32],
        output: &mut [f32],
    ) -> Result<usize> {
        let mut rows = rows.get();
        // The physical allowance can shrink after admission.
        if routes.len() > PANEL
            && rows > PANEL
            && self.pair_bytes() > self.gate.device().unwrap().cache_limit()
        {
            rows = PANEL;
        }
        for ((batch, input), out) in routes
            .chunks(rows)
            .zip(inputs.chunks(rows * HIDDEN))
            .zip(output.chunks_mut(rows * HIDDEN))
        {
            if !self.batch(batch, input, out)? {
                return Err(std::io::Error::other(
                    "pinned CUDA expert launch unavailable",
                ));
            }
        }
        Ok(routes.len().div_ceil(rows))
    }

    fn batch(&self, routes: &[Route], inputs: &[f32], output: &mut [f32]) -> Result<bool> {
        let Some(gpu) = self.gate.device() else {
            return Ok(false);
        };
        let ids: Vec<_> = routes.iter().flat_map(|r| r.ids).collect();
        let weights: Vec<_> = routes.iter().map(|r| r.weights).collect();
        gpu.routed(self.banks(), None, &ids, &weights, inputs, output)
    }

    fn run(
        &self,
        expert: usize,
        inputs: &[f32],
        out: &mut [f32],
        scratch: &mut Scratch,
    ) -> Result<()> {
        let n = inputs.len() / HIDDEN;
        scratch.0.resize(2 * n * INTERMEDIATE, 0.0);
        let paired = match self.gate.device() {
            Some(gpu) if expert == 0 && self.gate.dims().len() == 2 => {
                gpu.shared_gate_up([self.gate.bank(), self.up.bank()], inputs, &mut scratch.0)?
            }
            _ => false,
        };
        let (gates, ups) = scratch.0.split_at_mut(n * INTERMEDIATE);
        if !paired {
            self.gate
                .project_many(inputs, expert * INTERMEDIATE, INTERMEDIATE, gates)?;
            self.up
                .project_many(inputs, expert * INTERMEDIATE, INTERMEDIATE, ups)?;
        }
        crate::activation::multiply(gates, None);
        for (gate, up) in gates.iter_mut().zip(ups) {
            *gate *= *up;
        }
        self.down.project_many(gates, expert * HIDDEN, HIDDEN, out)
    }
}

pub(super) struct Moe<'a> {
    router: Tensor<'a>,
    shared_gate: Tensor<'a>,
    routed: ExpertMatrices<'a>,
    cuda_panel: Option<NonZeroUsize>,
    portable: Option<crate::vulkan::Routed<'a>>,
    shared: ExpertMatrices<'a>,
}

#[derive(Debug)]
struct Route {
    ids: [usize; ACTIVE],
    weights: [f32; ACTIVE],
}

fn select(scores: &[f32]) -> Route {
    let mut order: [usize; EXPERTS] = std::array::from_fn(|i| i);
    // For equal scores the lower expert index wins. All finite logits have
    // the same rank under softmax, so only the selected scores need an exp.
    let compare = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
    order.select_nth_unstable_by(ACTIVE, compare);
    order[..ACTIVE].sort_unstable_by(compare);
    let ids: [usize; ACTIVE] = order[..ACTIVE].try_into().unwrap();
    let maximum = scores[ids[0]];
    let mut weights = ids.map(|id| (scores[id] - maximum).exp());
    let sum: f32 = weights.iter().sum();
    for x in &mut weights {
        *x /= sum;
    }
    Route { ids, weights }
}

impl<'a> Moe<'a> {
    pub(super) fn open(weights: &Weights<'a>, layer: usize) -> Result<Self> {
        let get = |stem: &str, shape: &[usize]| {
            tensor(weights, &format!("blk.{layer}.ffn_{stem}.weight"), shape)
        };
        let mut moe = Self {
            router: get("gate_inp", &[HIDDEN, EXPERTS])?,
            shared_gate: get("gate_inp_shexp", &[HIDDEN])?,
            portable: None,
            cuda_panel: None,
            routed: ExpertMatrices {
                gate: get("gate_exps", &[HIDDEN, INTERMEDIATE, EXPERTS])?,
                up: get("up_exps", &[HIDDEN, INTERMEDIATE, EXPERTS])?,
                down: get("down_exps", &[INTERMEDIATE, HIDDEN, EXPERTS])?,
            },
            shared: ExpertMatrices {
                gate: get("gate_shexp", &[HIDDEN, INTERMEDIATE])?,
                up: get("up_shexp", &[HIDDEN, INTERMEDIATE])?,
                down: get("down_shexp", &[INTERMEDIATE, HIDDEN])?,
            },
        };
        moe.cuda_panel = moe.routed.pin_native();
        Ok(moe)
    }

    // Two adjacent panels fit the existing 256 byte-valued job indices.
    // Permit that footprint only within the model's original host peak.
    pub(super) fn allow_pair(&mut self, host_peak: usize) {
        if self.cuda_panel == NonZeroUsize::new(PANEL) && self.routed.pair_bytes() <= host_peak {
            self.cuda_panel = NonZeroUsize::new(2 * PANEL);
        }
    }

    pub(super) fn on_vulkan(&mut self, experts: &'a crate::vulkan::Experts) -> Result<()> {
        let m = &self.routed;
        self.portable = Some(experts.bind([m.gate.bank(), m.up.bank(), m.down.bank()])?);
        Ok(())
    }

    // In legacy CUDA dispatch the set of requested slabs can change which
    // executor runs a surviving row. Vulkan always owns its entire layer.
    pub(super) fn fixed_executor(&self) -> bool {
        self.portable.is_some() || self.cuda_panel.is_some() || self.routed.gate.device().is_none()
    }

    pub(super) fn has_portable(&self) -> bool {
        self.portable.is_some()
    }

    pub(super) fn run(
        &self,
        x: &[f32],
        order: ExpertOrder,
        layer: usize,
        trace: &mut Option<&mut Trace<'_>>,
        masks: &mut [super::routes::Mask],
        first_output: usize,
    ) -> Result<(Vec<f32>, usize)> {
        self.run_while(x, order, layer, trace, masks, first_output, || Ok(()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_while(
        &self,
        x: &[f32],
        order: ExpertOrder,
        layer: usize,
        trace: &mut Option<&mut Trace<'_>>,
        masks: &mut [super::routes::Mask],
        first_output: usize,
        mut overlap: impl FnMut() -> Result<()>,
    ) -> Result<(Vec<f32>, usize)> {
        let n = x.len() / HIDDEN;
        let mut logits = vec![0.0; n * EXPERTS];
        self.router.project_many(x, 0, EXPERTS, &mut logits)?;
        let routes: Vec<_> = logits.chunks_exact(EXPERTS).map(select).collect();
        debug_assert!(masks.is_empty() || masks.len() == routes.len());
        for (mask, route) in masks.iter_mut().zip(&routes) {
            mask.set(layer, &route.ids);
        }
        if trace.is_some() {
            let ids: Vec<_> = routes
                .iter()
                .flat_map(|r| r.ids.map(|i| i as f32))
                .collect();
            let weights: Vec<_> = routes.iter().flat_map(|r| r.weights).collect();
            observe(trace, layer, "router_ids", &ids);
            observe(trace, layer, "router_weights", &weights);
        }
        let routes = &routes[first_output..];
        if routes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let x = &x[first_output * HIDDEN..];
        let n = routes.len();
        let mut output = vec![0.0; n * HIDDEN];
        let mut scratch = Scratch::default();
        let cuda = self.portable.is_none() && order == ExpertOrder::Batched;
        let mut gates = vec![0.0; n];
        // The shared gate is a single host dot product. Preserve its
        // position after the eight ordered routed terms in the CUDA mix.
        let join = cuda && n == 1 && self.cuda_panel.is_some();
        if join {
            self.shared_gate.project_many(x, 0, 1, &mut gates)?;
            if self.routed.gate.device().unwrap().routed(
                self.routed.banks(),
                Some((&self.shared.banks(), sigmoid(gates[0]))),
                &routes[0].ids,
                std::slice::from_ref(&routes[0].weights),
                x,
                &mut output,
            )? {
                return Ok((output, 1));
            }
        }
        let mut shared = vec![0.0; n * HIDDEN];
        // The shared branch consumes the same immutable activation. Run the
        // original whole projection while the first AMD panel is in flight.
        let calls = if let Some(portable) = &self.portable {
            use crate::vulkan::PANEL;
            let mut calls = 0;
            for ((rows, input), out) in routes
                .chunks(PANEL)
                .zip(x.chunks(PANEL * HIDDEN))
                .zip(output.chunks_mut(PANEL * HIDDEN))
            {
                let mut ids = [[0; ACTIVE]; PANEL];
                let mut gains = [[0.0; ACTIVE]; PANEL];
                for (i, row) in rows.iter().enumerate() {
                    ids[i] = row.ids;
                    gains[i] = row.weights;
                }
                calls += portable.run_while(
                    &ids[..rows.len()],
                    &gains[..rows.len()],
                    input,
                    out,
                    || {
                        if calls == 0 {
                            self.shared.run(0, x, &mut shared, &mut scratch)?;
                            self.shared_gate.project_many(x, 0, 1, &mut gates)?;
                            overlap()?;
                        }
                        Ok(())
                    },
                )?;
            }
            calls
        } else {
            let calls = if cuda && let Some(rows) = self.cuda_panel {
                self.routed.pinned_batches(rows, routes, x, &mut output)?
            } else if cuda && self.routed.batch(routes, x, &mut output)? {
                1
            } else {
                self.mix_on_host(routes, x, order, &mut scratch, &mut output)?
            };
            self.shared.run(0, x, &mut shared, &mut scratch)?;
            if !join {
                self.shared_gate.project_many(x, 0, 1, &mut gates)?;
            }
            calls
        };
        for (t, dst) in output.chunks_exact_mut(HIDDEN).enumerate() {
            let gate = sigmoid(gates[t]);
            for (y, &value) in dst.iter_mut().zip(&shared[t * HIDDEN..]) {
                *y += gate * value;
            }
        }
        Ok((output, calls))
    }

    fn mix_on_host(
        &self,
        routes: &[Route],
        x: &[f32],
        order: ExpertOrder,
        scratch: &mut Scratch,
        output: &mut [f32],
    ) -> Result<usize> {
        let n = routes.len();
        let mut selected = vec![0.0; n * ACTIVE * HIDDEN];
        let calls = if order == ExpertOrder::Token || n == 1 {
            for (t, (route, input)) in routes.iter().zip(x.chunks_exact(HIDDEN)).enumerate() {
                for (rank, &expert) in route.ids.iter().enumerate() {
                    let start = (t * ACTIVE + rank) * HIDDEN;
                    self.routed.run(
                        expert,
                        input,
                        &mut selected[start..start + HIDDEN],
                        scratch,
                    )?;
                }
            }
            n * ACTIVE
        } else {
            let mut assignments: [Vec<(usize, usize)>; EXPERTS] =
                std::array::from_fn(|_| Vec::new());
            for (t, route) in routes.iter().enumerate() {
                for (rank, &id) in route.ids.iter().enumerate() {
                    assignments[id].push((t, rank));
                }
            }
            let mut group_in = Vec::new();
            let mut group_out = Vec::new();
            let mut calls = 0;
            for (expert, group) in assignments
                .iter()
                .enumerate()
                .filter(|(_, g)| !g.is_empty())
            {
                calls += 1;
                if let [(t, rank)] = group.as_slice() {
                    let start = (t * ACTIVE + rank) * HIDDEN;
                    self.routed.run(
                        expert,
                        &x[t * HIDDEN..(t + 1) * HIDDEN],
                        &mut selected[start..start + HIDDEN],
                        scratch,
                    )?;
                    continue;
                }
                group_in.clear();
                for &(t, _) in group {
                    group_in.extend_from_slice(&x[t * HIDDEN..(t + 1) * HIDDEN]);
                }
                group_out.resize(group.len() * HIDDEN, 0.0);
                self.routed
                    .run(expert, &group_in, &mut group_out, scratch)?;
                for (&(t, rank), row) in group.iter().zip(group_out.chunks_exact(HIDDEN)) {
                    let start = (t * ACTIVE + rank) * HIDDEN;
                    selected[start..start + HIDDEN].copy_from_slice(row);
                }
            }
            calls
        };
        for (t, dst) in output.chunks_exact_mut(HIDDEN).enumerate() {
            // Reassemble in router rank order regardless of dispatch order.
            for (rank, &weight) in routes[t].weights.iter().enumerate() {
                let start = (t * ACTIVE + rank) * HIDDEN;
                for (y, &value) in dst.iter_mut().zip(&selected[start..start + HIDDEN]) {
                    *y += weight * value;
                }
            }
        }
        Ok(calls)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_panel_bounds_both_launches_for_disjoint_routes() {
        for sizes in [[144, 144, 176], [136, 176, 210], [2, 3, 7]] {
            let [gate, up, down] = sizes;
            let token = (gate + up).max(down) * ACTIVE;
            assert_eq!(native_panel(0, sizes), None);
            assert_eq!(native_panel(token - 1, sizes), None);
            for n in 1..=PANEL {
                for bytes in [token * n, token * (n + 1) - 1] {
                    assert_eq!(native_panel(bytes, sizes).unwrap().get(), n);
                }
            }
            assert_eq!(native_panel(usize::MAX, sizes).unwrap().get(), PANEL);
        }
    }

    #[test]
    fn tied_or_shifted_scores_select_the_same_normalized_experts() {
        let mut scores = [-600.0; EXPERTS];
        for (i, v) in scores[40..49].iter_mut().enumerate() {
            *v = 400.0 + (i / 3) as f32;
        }
        let expected = [46, 47, 48, 43, 44, 45, 40, 41];
        let a = select(&scores);
        let b = select(&scores.map(|v| v - 400.0));
        assert_eq!(a.ids, expected);
        assert_eq!(b.ids, expected);
        assert_eq!(a.weights, b.weights);
        assert!((a.weights.iter().sum::<f32>() - 1.0).abs() < 3e-7);
    }
}

#[cfg(test)]
mod portable_tests {
    use super::*;
    use crate::vulkan::Experts;
    use memmap2::{Mmap, MmapMut};

    // Sparse anonymous GGUF: only the eight exercised experts need backing.
    fn fixture(kinds: [u32; 3]) -> Result<Mmap> {
        fixture_shared(kinds, false)
    }

    fn fixture_shared(kinds: [u32; 3], q8: bool) -> Result<Mmap> {
        let mut header = b"GGUF\x03\0\0\0\x08\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0".to_vec();
        let mut offset = 0usize;
        let mut sections = Vec::new();
        for (i, stem) in ["gate", "up", "down"].iter().enumerate() {
            let name = format!("blk.0.ffn_{stem}_exps.weight");
            let shape = if i == 2 {
                [INTERMEDIATE, HIDDEN]
            } else {
                [HIDDEN, INTERMEDIATE]
            };
            let size = match kinds[i] {
                8 => 272,
                12 => 144,
                13 => 176,
                14 => 210,
                23 => 136,
                _ => unreachable!(),
            };
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.as_bytes());
            header.extend(3u32.to_le_bytes());
            for d in [shape[0], shape[1], EXPERTS] {
                header.extend((d as u64).to_le_bytes());
            }
            header.extend(kinds[i].to_le_bytes());
            header.extend((offset as u64).to_le_bytes());
            let n = size * HIDDEN * INTERMEDIATE / 256;
            sections.push((offset, n * ACTIVE, if kinds[i] == 8 { 34 } else { size }));
            offset += EXPERTS * n;
        }
        // The sign of input zero swaps one route. Exercise the shared
        // gate and all three shared projections on that same coordinate.
        let mut ones = Vec::new();
        for (stem, dims) in [
            ("gate_inp", &[HIDDEN, EXPERTS][..]),
            ("gate_inp_shexp", &[HIDDEN]),
            ("gate_shexp", &[HIDDEN, INTERMEDIATE]),
            ("up_shexp", &[HIDDEN, INTERMEDIATE]),
            ("down_shexp", &[INTERMEDIATE, HIDDEN]),
        ] {
            let name = format!("blk.0.ffn_{stem}.weight");
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.as_bytes());
            header.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                header.extend((d as u64).to_le_bytes());
            }
            if q8 && dims.len() == 2 && stem.ends_with("_shexp") {
                header.extend(8u32.to_le_bytes());
                header.extend((offset as u64).to_le_bytes());
                let n = dims.iter().product::<usize>() / 32 * 34;
                sections.push((offset, n, 34));
                offset += n;
                continue;
            }
            header.extend(0u32.to_le_bytes());
            header.extend((offset as u64).to_le_bytes());
            ones.push(
                offset
                    + if stem == "gate_inp" {
                        4 * ACTIVE * HIDDEN
                    } else {
                        0
                    },
            );
            offset += 4 * dims.iter().product::<usize>();
        }
        // A sparse mixer lets the overlap test run both sides of a
        // block without any downloaded tensors.
        use crate::qwen::{CHANNELS, RANK, STREAMS};
        for (suffix, dims) in [
            ("norm", &[CHANNELS][..]),
            ("down_inject", &[CHANNELS, RANK + STREAMS]),
            ("up", &[RANK, CHANNELS]),
        ] {
            let name = format!("blk.0.hc_attn_{suffix}.weight");
            header[8] += 1;
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.as_bytes());
            header.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                header.extend((d as u64).to_le_bytes());
            }
            header.extend(0u32.to_le_bytes());
            header.extend((offset as u64).to_le_bytes());
            ones.push(offset);
            offset += 4 * dims.iter().product::<usize>();
        }
        let base = header.len().next_multiple_of(32);
        let mut file = MmapMut::map_anon(base + offset)?;
        file[..header.len()].copy_from_slice(&header);
        for start in ones {
            file[base + start..base + start + 4].copy_from_slice(&1f32.to_le_bytes());
        }
        let mut seed = 433u32;
        for (start, n, size) in sections {
            let bytes = &mut file[base + start..base + start + n];
            for byte in bytes.iter_mut() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (seed >> 24) as u8;
            }
            for b in bytes.chunks_exact_mut(size) {
                let scale = if size == 210 { 208 } else { 0 };
                let d = if size == 34 { 0x1400_u16 } else { 0x0100_u16 };
                b[scale..scale + 2].copy_from_slice(&d.to_le_bytes());
                if size == 144 || size == 176 {
                    b[2..4].copy_from_slice(&0x0c00_u16.to_le_bytes());
                }
            }
        }
        file.make_read_only()
    }

    #[test]
    #[ignore = "requires CUDA and a Vulkan 1.1 compute device"]
    fn overlapped_attention_preserves_causal_rows_and_routes() -> Result<()> {
        use crate::delta::native::GRID;
        use crate::qwen::{
            Block, CHANNELS, Mixer,
            routes::{History, Mask},
        };
        let ordinal =
            std::env::var("DRACONITIC_VULKAN_TEST_ORDINAL").map_or(0, |n| n.parse().unwrap());
        let amd = Experts::open(ordinal, 32 << 20)?;
        let gpu = crate::device::Device::new(0, 128 << 20)?;
        let body = fixture([12, 12, 13])?;
        let weights = Weights::open(&body)?.on_device(Some(&gpu));
        let mut moe = Moe::open(&weights, 0)?;
        moe.on_vulkan(&amd)?;
        let block = Block {
            attn_mix: Mixer::open(&weights, 0, "attn")?,
            ffn_mix: Mixer::open(&weights, 0, "attn")?,
            attention: (),
            moe,
        };
        let run = |serial: bool, rows: usize| -> Result<_> {
            let mut panel = vec![0.; rows * CHANNELS];
            for (i, row) in panel.chunks_exact_mut(CHANNELS).enumerate() {
                row[0] = if i % 3 == 0 { -2. } else { 1. };
            }
            let mut masks = vec![Mask::EMPTY; rows];
            let mut trace = |_: usize, _: &str, _: &[f32]| {};
            let mut observer: Option<&mut Trace<'_>> = if serial { Some(&mut trace) } else { None };
            let mut prior = 0.;
            let mut sizes = Vec::new();
            block.run(
                &mut panel,
                None,
                ExpertOrder::Batched,
                0,
                &mut observer,
                &mut masks,
                0..0,
                |x, y| {
                    sizes.push(x.len() / HIDDEN);
                    for (row, dst) in x.chunks_exact(HIDDEN).zip(y.chunks_exact_mut(HIDDEN)) {
                        dst[0] = prior;
                        prior = row[0] * 0.01;
                    }
                    Ok(())
                },
            )?;
            let mut history = History::default();
            for batch in masks.chunks(PANEL) {
                history.append(batch);
            }
            assert_eq!(history.stats().recent_union, ACTIVE + 1);
            assert!(
                panel
                    .chunks_exact(CHANNELS)
                    .all(|row| row[1..HIDDEN].iter().any(|&v| v != 0.))
            );
            Ok((panel, sizes))
        };
        for rows in [GRID, 2 * GRID] {
            let (expected, sizes) = run(true, rows)?;
            assert_eq!(sizes, [rows]);
            let (actual, sizes) = run(false, rows)?;
            assert_eq!(sizes, [rows / 2, rows / 2]);
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        Ok(())
    }

    #[test]
    fn terminal_rows_keep_routes_but_only_dispatch_the_live_suffix() -> Result<()> {
        use crate::qwen::routes::{History, Mask};
        let body = fixture([12, 12, 13])?;
        let moe = Moe::open(&Weights::open(&body)?, 0)?;
        assert!(moe.fixed_executor());
        let mut x = vec![0.; 4 * HIDDEN];
        for (row, value) in x.chunks_exact_mut(HIDDEN).zip([-1., -2., -3., 1.]) {
            row[0] = value;
        }
        let run = |first| -> Result<_> {
            let mut masks = [Mask::EMPTY; 4];
            let result = moe.run(&x, ExpertOrder::Batched, 39, &mut None, &mut masks, first)?;
            let mut history = History::default();
            history.append(&masks);
            let stats = history.stats();
            assert_eq!(stats.latest_union, ACTIVE + 1);
            assert_eq!(stats.recent_adjacent_overlap, 3 * ACTIVE - 1);
            Ok(result)
        };
        let (full, calls) = run(0)?;
        assert_eq!(calls, ACTIVE + 1);
        let (last, calls) = run(3)?;
        assert_eq!(calls, ACTIVE);
        assert_eq!(last.len(), HIDDEN);
        assert!(last[1..].iter().any(|&v| v != 0.));
        assert!(
            last.iter()
                .zip(&full[3 * HIDDEN..])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(run(4)?, (Vec::new(), 0));
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn joined_q8_shared_expert_keeps_last_rank_across_physical_grants() -> Result<()> {
        let body = fixture_shared([12, 12, 13], true)?;
        let cap = 2 * HIDDEN * INTERMEDIATE * (ACTIVE * 144 + 8 * 34) / 256;
        let mut gpu = crate::device::Device::new(0, cap)?;
        gpu.pin_native_experts(cap);
        let moe = Moe::open(&Weights::open(&body)?.on_device(Some(&gpu)), 0)?;
        let x: Vec<_> = (0..HIDDEN).map(|i| (i as f32 * 0.813).sin()).collect();
        let run = |limit| -> Result<_> {
            gpu.resize_weight_cache(limit);
            let before = gpu.stats();
            let (out, calls) = moe.run(&x, ExpertOrder::Batched, 0, &mut None, &mut [], 0)?;
            assert_eq!(calls, 1);
            let after = gpu.stats();
            assert!(after.weight_bytes <= limit);
            assert_eq!(after.launches - before.launches, 7);
            assert_eq!(after.routed_assignments - before.routed_assignments, 8);
            assert_eq!(after.routed_groups - before.routed_groups, 8);
            Ok((
                out,
                after.activation_upload_bytes - before.activation_upload_bytes,
                after.result_download_bytes - before.result_download_bytes,
            ))
        };
        let (expected, old_up, old_down) = run(cap - 1)?;
        let (joined, new_up, new_down) = run(cap)?;
        assert_eq!((old_up - new_up, old_down - new_down), (7964, 10240));
        assert!(joined.iter().any(|x| x.abs() > 0.01));
        assert!(
            joined
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn exact_device_product_keeps_rank_weights_when_the_gate_upload_disappears() -> Result<()> {
        let body = fixture_shared([12, 12, 13], true)?;
        let cap = 2 * HIDDEN * INTERMEDIATE * (ACTIVE * 144 + 8 * 34) / 256;
        let mut gpu = crate::device::Device::new(0, cap)?;
        gpu.pin_native_experts(cap);
        gpu.enable_pool_index()?;
        let x: Vec<_> = (0..5 * HIDDEN).map(|i| (i as f32 * 0.813).sin()).collect();
        let run = |gpu: &crate::device::Device, n, limit| -> Result<_> {
            gpu.resize_weight_cache(limit);
            let moe = Moe::open(&Weights::open(&body)?.on_device(Some(gpu)), 0)?;
            let before = gpu.stats();
            let (out, _) = moe.run(
                &x[..n * HIDDEN],
                ExpertOrder::Batched,
                0,
                &mut None,
                &mut [],
                0,
            )?;
            let after = gpu.stats();
            assert!(out.iter().any(|x| x.abs() > 0.01));
            Ok((
                out.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                after.activation_upload_bytes - before.activation_upload_bytes,
                after.result_download_bytes - before.result_download_bytes,
                after.device_expert_gates - before.device_expert_gates,
            ))
        };
        // Shared rank joined, separate after a shrink, then multiple rows.
        let cases = [(1, cap, 9), (1, cap - 1, 8), (5, cap, 40)];
        let expected = cases.map(|(n, cap, _)| run(&gpu, n, cap));
        gpu.enable_mixer()?;
        for ((n, limit, jobs), prior) in cases.into_iter().zip(expected) {
            let (reference, up, down, old_count) = prior?;
            let (out, sent, received, count) = run(&gpu, n, limit)?;
            assert_eq!(reference, out);
            assert_eq!(old_count, 0);
            assert_eq!(count, jobs * INTERMEDIATE as u64);
            assert_eq!((up - sent, down - received), (4 * count, 4 * count));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn pinned_experts_agree_across_cache_pressure_and_chunk_boundaries() -> Result<()> {
        // Two Q4_K banks for eight distinct IDs occupy exactly nine MiB.
        let body = fixture([12, 12, 13])?;
        let shared = vec![0u8; 9 << 20];
        let x: Vec<_> = (0..2 * HIDDEN).map(|i| (i as f32 * 0.813).sin()).collect();
        let routes = [0, 1].map(|t| Route {
            ids: std::array::from_fn(|i| (i + t) % ACTIVE),
            weights: std::array::from_fn(|i| 1. / (1 + i + t) as f32),
        });
        for cap in [shared.len() - 1, shared.len()] {
            let mut gpu = crate::device::Device::new(0, cap)?;
            gpu.pin_native_experts(cap);
            let weights = Weights::open(&body)?.on_device(Some(&gpu));
            let mut m = ExpertMatrices {
                gate: weights.tensor("blk.0.ffn_gate_exps.weight")?,
                up: weights.tensor("blk.0.ffn_up_exps.weight")?,
                down: weights.tensor("blk.0.ffn_down_exps.weight")?,
            };
            let rows = m.pin_native();
            if cap < shared.len() {
                assert!(rows.is_none());
                assert!([m.gate, m.up, m.down].iter().all(|t| t.device().is_none()));
                continue;
            }
            let rows = rows.unwrap();
            assert_eq!(rows.get(), 1);
            let mut expected = vec![f32::NAN; ACTIVE * x.len()];
            let mut scratch = Scratch::default();
            for (i, out) in expected.chunks_exact_mut(HIDDEN).enumerate() {
                let t = i / ACTIVE;
                m.run(
                    routes[t].ids[i % ACTIVE],
                    &x[t * HIDDEN..(t + 1) * HIDDEN],
                    out,
                    &mut scratch,
                )?;
            }
            assert!(gpu.project(
                12,
                &shared,
                HIDDEN,
                144 * (HIDDEN / 256),
                false,
                &x[..HIDDEN],
                &mut vec![0.; 8192]
            )?);
            assert_eq!(gpu.stats().expert_weight_bytes, 0);
            let before = gpu.stats();
            let mut actual = vec![f32::NAN; x.len()];
            assert_eq!(m.pinned_batches(rows, &routes, &x, &mut actual)?, 2);
            let mut mixed = vec![0.0f32; x.len()];
            for (i, row) in expected.chunks_exact(HIDDEN).enumerate() {
                let t = i / ACTIVE;
                for (y, &v) in mixed[t * HIDDEN..].iter_mut().zip(row) {
                    *y += routes[t].weights[i % ACTIVE] * v;
                }
            }
            assert!(
                actual
                    .iter()
                    .zip(&mixed)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let after = gpu.stats();
            // Count router weights and all three pointer tables in the upload.
            // No up rows or individual down results leave device scratch.
            let jobs = routes.len() * ACTIVE;
            let gate_bytes = jobs * INTERMEDIATE * 4;
            let row_bytes = x.len() * 4;
            assert_eq!(
                after.activation_upload_bytes - before.activation_upload_bytes,
                (row_bytes + gate_bytes + jobs * (4 + 3 * 8)) as u64
            );
            assert_eq!(
                after.result_download_bytes - before.result_download_bytes,
                (gate_bytes + row_bytes) as u64
            );
            // One paired gate/up, product, down and mix per one-token batch.
            assert_eq!(after.launches - before.launches, 2 * 4);

            // Check every individual down result as before. One full panel
            // selects one rank per row, reusing just eight distinct IDs.
            let mut one_hot = Vec::new();
            let mut repeated = Vec::new();
            for (route, row) in routes.iter().zip(x.chunks_exact(HIDDEN)) {
                for rank in 0..ACTIVE {
                    let mut weights = [0.; ACTIVE];
                    weights[rank] = 1.;
                    one_hot.push(Route {
                        ids: route.ids,
                        weights,
                    });
                    repeated.extend_from_slice(row);
                }
            }
            actual.resize(expected.len(), f32::NAN);
            assert!(m.batch(&one_hot, &repeated, &mut actual)?);
            assert_eq!(actual, expected);
            let stats = gpu.stats();
            assert_eq!(stats.routed_groups - after.routed_groups, 4 * ACTIVE as u64);
            assert_eq!(
                stats.routed_assignments - after.routed_assignments,
                16 * ACTIVE as u64
            );

            let zero = Route {
                ids: [0; ACTIVE],
                weights: [-0.; ACTIVE],
            };
            assert!(m.batch(&[zero], &x[..HIDDEN], &mut actual[..HIDDEN])?);
            assert!(actual[..HIDDEN].iter().all(|v| v.to_bits() == 0));
            assert!(gpu.stats().peak_weight_bytes <= cap);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn full_byte_job_indices_keep_rounded_outputs_through_a_smaller_grant() -> Result<()> {
        let body = fixture([12, 12, 13])?;
        // Two complete Q4_K banks, each 256 * 512 rows of width 2048.
        let cap = 2 * EXPERTS * INTERMEDIATE * HIDDEN / 256 * 144;
        let mut gpu = crate::device::Device::new(0, cap)?;
        gpu.pin_native_experts(cap);
        let mut moe = Moe::open(&Weights::open(&body)?.on_device(Some(&gpu)), 0)?;
        moe.allow_pair(cap - 1);
        assert_eq!(moe.cuda_panel.unwrap().get(), PANEL);
        moe.allow_pair(cap);
        assert_eq!(moe.cuda_panel.unwrap().get(), 2 * PANEL);
        let n = 2 * PANEL;
        let routes: Vec<_> = (0..n)
            .map(|t| Route {
                ids: std::array::from_fn(|i| (i + t) % ACTIVE),
                weights: std::array::from_fn(|i| 1. / (1 + i + t) as f32),
            })
            .collect();
        let x: Vec<_> = (0..n * HIDDEN).map(|i| (i as f32 * 0.17).sin()).collect();
        let run = |limit| -> Result<_> {
            gpu.resize_weight_cache(limit);
            let before = gpu.stats();
            let mut output = vec![0.; x.len()];
            let calls =
                moe.routed
                    .pinned_batches(moe.cuda_panel.unwrap(), &routes, &x, &mut output)?;
            let after = gpu.stats();
            assert!(after.weight_bytes <= limit);
            assert_eq!(after.routed_assignments - before.routed_assignments, 256);
            Ok((calls, after.routed_groups - before.routed_groups, output))
        };
        let (calls, groups, expected) = run(cap - 1)?;
        assert_eq!((calls, groups), (2, 64));
        let (calls, groups, actual) = run(cap)?;
        assert_eq!((calls, groups), (1, 56));
        assert!(actual.iter().any(|&x| x != 0.));
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires an NVIDIA CUDA device"]
    fn routed_mix_matches_grouped_and_token_dispatch() -> Result<()> {
        let x: Vec<_> = (0..2 * HIDDEN).map(|i| (i as f32 * 0.813).sin()).collect();
        for (kinds, pinned) in [
            ([23, 23, 13], true),
            ([12, 12, 13], false),
            ([12, 13, 14], true),
            ([13, 13, 14], true),
        ] {
            let body = fixture(kinds)?;
            let cap = 32 << 20;
            let mut gpu = crate::device::Device::new(0, cap)?;
            if pinned {
                gpu.pin_native_experts(cap);
            }
            let weights = Weights::open(&body)?.on_device(Some(&gpu));
            let moe = Moe::open(&weights, 0)?;
            let run = |order| moe.run(&x, order, 0, &mut None, &mut [], 0);
            let (mixed, calls) = run(ExpertOrder::Batched)?;
            assert_eq!(calls, 1);
            // F32 router and three F32 shared-expert projections, plus
            // four routed launches (five for different gate/up layouts).
            assert_eq!(gpu.stats().launches, 8 + u64::from(kinds[0] != kinds[1]));
            assert!(mixed.iter().any(|&v| v != 0.));
            assert_eq!(moe.fixed_executor(), pinned);
            if pinned {
                let (last, calls) = moe.run(&x, ExpertOrder::Batched, 0, &mut None, &mut [], 1)?;
                assert_eq!(calls, 1);
                assert_eq!(last.len(), HIDDEN);
                assert!(
                    last.iter()
                        .zip(&mixed[HIDDEN..])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            for order in [ExpertOrder::Grouped, ExpertOrder::Token] {
                let (reference, _) = run(order)?;
                assert!(
                    mixed
                        .iter()
                        .zip(reference)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{kinds:?} {order:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan 1.1 compute device"]
    fn routed_slab_matches_host_through_evictions() -> Result<()> {
        // Keep the original two-row test. Seven rows exercise the small
        // mixed-wave dispatch bound, eight take the four-way shader.
        check_routed_slab::<2>()?;
        check_routed_slab::<7>()?;
        check_routed_slab::<8>()?;
        // Exercise the high route bit and the last element of every region.
        check_routed_slab::<{ crate::vulkan::PANEL }>()
    }

    fn check_routed_slab<const ROWS: usize>() -> Result<()> {
        let ordinal =
            std::env::var("DRACONITIC_VULKAN_TEST_ORDINAL").map_or(0, |n| n.parse().unwrap());
        let gpu = Experts::open(ordinal, 16 << 20)?;
        let stats = gpu.stats();
        assert!(stats.slots < ACTIVE && stats.device_bytes + stats.staging_bytes <= 16 << 20);
        let ids: [[usize; ACTIVE]; ROWS] = std::array::from_fn(|i| {
            let mut row = [5, 1, 0, 6, 7, 3, 2, 4];
            row.rotate_left(i % ACTIVE);
            row
        });
        let x: Vec<_> = (0..HIDDEN * ids.len())
            .map(|i| (i as f32 * 0.813).sin())
            .collect();
        let real = std::env::var_os("DRACONITIC_VULKAN_TEST_BODY")
            .map(|p| {
                let file = std::fs::File::open(p)?;
                unsafe { Mmap::map(&file) }
            })
            .transpose()?;
        let mut cases = vec![(0, [23, 23, 13]), (8, [12, 12, 13]), (32, [13, 13, 14])];
        if real.is_none() {
            cases.push((39, [14, 8, 8]));
            cases.push((16, [12, 12, 12]));
        }
        for &(layer, kinds) in &cases {
            let synthetic;
            let (body, layer) = if let Some(body) = real.as_ref() {
                (body, layer)
            } else {
                synthetic = fixture(kinds)?;
                (&synthetic, 0)
            };
            let weights = Weights::open(body)?;
            let get = |stem| weights.tensor(&format!("blk.{layer}.ffn_{stem}_exps.weight"));
            let m = ExpertMatrices {
                gate: get("gate")?,
                up: get("up")?,
                down: get("down")?,
            };
            let banks = [m.gate.bank(), m.up.bank(), m.down.bank()];
            assert_eq!(banks.each_ref().map(|b| b.kind), kinds);
            let bound = gpu.bind(banks)?;
            let mut expected = vec![0.; x.len() * ACTIVE];
            let mut scratch = Scratch::default();
            for (i, &expert) in ids.iter().flatten().enumerate() {
                let start = (i / ACTIVE) * HIDDEN;
                m.run(
                    expert,
                    &x[start..start + HIDDEN],
                    &mut expected[i * HIDDEN..(i + 1) * HIDDEN],
                    &mut scratch,
                )?;
            }
            let mut got = vec![f32::NAN; expected.len()];
            assert_eq!(bound.run(&ids, &[], &x, &mut got)?, ACTIVE);
            // Compare both reductions through independent, identical runs.
            use sha2::{Digest, Sha256};
            let mut digest = Sha256::new();
            for value in &got {
                digest.update(value.to_le_bytes());
            }
            eprintln!("slab {ROWS} {kinds:?} {:x}", digest.finalize());
            // The grouped shaders must preserve each row's exact single-row
            // projection, including every router order in this fixture.
            let mut single = vec![f32::NAN; HIDDEN * ACTIVE];
            for (t, id) in ids.iter().enumerate() {
                bound.run(
                    std::slice::from_ref(id),
                    &[],
                    &x[t * HIDDEN..(t + 1) * HIDDEN],
                    &mut single,
                )?;
                assert!(
                    single
                        .iter()
                        .zip(&got[t * HIDDEN * ACTIVE..])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{kinds:?} t={t}"
                );
            }
            let mut replay = vec![f32::NAN; expected.len()];
            assert_eq!(bound.run(&ids, &[], &x, &mut replay)?, ACTIVE);
            assert!(
                got.iter()
                    .zip(&replay)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let gains: [[f32; ACTIVE]; ROWS] = std::array::from_fn(|t| {
                std::array::from_fn(|rank| ((rank + 1 + 2 * t) as f32) / 47.0)
            });
            let mut mixed = vec![f32::NAN; x.len()];
            let mut count = 0;
            assert_eq!(
                bound.run_while(&ids, &gains, &x, &mut mixed, || {
                    count += 1;
                    Ok(())
                })?,
                ACTIVE
            );
            assert_eq!(count, 1);
            for (i, a) in mixed.iter().enumerate() {
                let t = i / HIDDEN;
                let b = (0..ACTIVE).fold(0.0, |sum, rank| {
                    sum + gains[t][rank] * got[(t * ACTIVE + rank) * HIDDEN + i % HIDDEN]
                });
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "rank mix {kinds:?} {i}: {a} vs {b}"
                );
            }
            let mut max = 0f32;
            for (&a, &b) in got.iter().zip(&expected) {
                let delta = (a - b).abs();
                assert!(delta <= 2e-5 * (1. + b.abs()), "{kinds:?} {a} vs {b}");
                max = max.max(delta);
            }
            eprintln!("{kinds:?} max absolute difference {max}");
        }
        let stats = gpu.stats();
        eprintln!("{stats:?}");
        assert_eq!(
            stats.cache_hits,
            ((ROWS + 2) * cases.len() * stats.slots) as u64
        );
        assert!(stats.evictions > 0);
        assert!(stats.launches < stats.expert_jobs * 2);
        assert_eq!(
            stats.activation_upload_bytes,
            (cases.len() * (4 * x.len() + ids.len() * ACTIVE) * 4) as u64
        );
        assert_eq!(
            stats.result_download_bytes,
            (cases.len() * (3 * ACTIVE + 1) * x.len() * 4) as u64
        );
        if let Some(body) = real.as_ref() {
            let weights = Weights::open(body)?;
            let mut moe = Moe::open(&weights, 8)?;
            let (reference, _) = moe.run(&x, ExpertOrder::Token, 8, &mut None, &mut [], 0)?;
            moe.on_vulkan(&gpu)?;
            let (actual, _) = moe.run(&x, ExpertOrder::Batched, 8, &mut None, &mut [], 0)?;
            assert!(gpu.stats().launches > stats.launches);
            for (a, b) in reference.iter().zip(&actual) {
                assert!(
                    (a - b).abs() <= 2e-5 * (1. + a.abs()),
                    "router mixture {a} vs {b}"
                );
            }
        }
        Ok(())
    }
}
