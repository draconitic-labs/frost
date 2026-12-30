//! Admit both routed phases before launching either. Recycle the first
//! phase's weight slots only after its stream has completed.
use super::*;

pub(crate) struct ExpertBank<'a> {
    pub data: &'a [u8],
    pub kind: u32,
    pub stride: usize,
    pub width: usize,
    pub rows: usize,
}

// A descriptor holds a count and up to five original token-major job
// indices in consecutive bytes. Never reorder the final router reduction.
// An empty list tells both launches to use the disjoint single-job layout.
fn grouped_jobs(ids: &[usize]) -> io::Result<Vec<u64>> {
    // All 256 job indices fit in a byte. The group lookup needs an
    // additional sentinel distinct from the final possible group.
    let mut last = [u16::MAX; 256];
    if ids.len() > 256 {
        return Err(error("too many routed assignments"));
    }
    let mut groups = Vec::<u64>::with_capacity(ids.len());
    for (job, &expert) in ids.iter().enumerate() {
        let slot = last
            .get_mut(expert)
            .ok_or_else(|| error("invalid expert"))?;
        if *slot == u16::MAX || groups[*slot as usize] & 255 == 5 {
            *slot = groups.len() as u16;
            groups.push(0);
        }
        let word = &mut groups[*slot as usize];
        *word += 1;
        *word |= (job as u64) << (8 * (*word & 255));
    }
    if groups.len() == ids.len() {
        groups.clear();
    }
    Ok(groups)
}

// One copy per immutable extent even when several route groups read it.
struct BankPlan<'a> {
    jobs: usize,
    shared: usize,
    keys: Vec<Key>,
    protected: HashSet<Key>,
    slabs: Vec<(Key, &'a [u8])>,
}

impl<'a> BankPlan<'a> {
    fn new(banks: &[ExpertBank<'a>], ids: &[usize]) -> io::Result<Self> {
        let mut protected = HashSet::new();
        let mut slabs = Vec::new();
        let mut keys = Vec::with_capacity(banks.len() * ids.len());
        for b in banks {
            let size = b
                .stride
                .checked_mul(b.rows)
                .filter(|&n| n != 0)
                .ok_or_else(|| error("invalid expert size"))?;
            for &id in ids {
                let bytes = b
                    .data
                    .chunks_exact(size)
                    .nth(id)
                    .ok_or_else(|| error("expert outside tensor"))?;
                let key = (bytes.as_ptr() as usize, bytes.len());
                if protected.insert(key) {
                    slabs.push((key, bytes));
                }
                keys.push(key);
            }
        }
        Ok(Self {
            jobs: ids.len(),
            shared: 0,
            keys,
            protected,
            slabs,
        })
    }

    // The final slab of each matrix is a common expert. It uses a
    // separate format and must never be charged to routed residency.
    fn append_shared(&mut self, banks: &[ExpertBank<'a>]) -> io::Result<()> {
        for b in banks {
            let key = (b.data.as_ptr() as usize, b.data.len());
            if b.data.len() != b.stride * b.rows || !self.protected.insert(key) {
                return Err(error("invalid shared expert slab"));
            }
            self.keys.push(key);
            self.slabs.push((key, b.data));
        }
        self.shared = banks.len();
        Ok(())
    }
}

impl Device {
    fn prepare_banks(
        &self,
        m: &mut Memory,
        plan: BankPlan<'_>,
        groups: &[u64],
        routed: bool,
    ) -> io::Result<bool> {
        let BankPlan {
            jobs,
            shared,
            keys,
            protected,
            slabs,
        } = plan;
        if !m.cache.prepare(
            slabs.iter().map(|(key, _)| *key),
            routed,
            &protected,
            self.limit,
            &mut m.stats,
        )? {
            return Ok(false);
        }
        let upload = slabs
            .iter()
            .filter(|(k, _)| m.cache.get(*k).is_none())
            .map(|(k, _)| k.1)
            .sum();
        self.make_upload_room(m, upload, &protected)?;
        let routed_count = slabs.len() - shared;
        if routed && self.expert_read_ahead {
            for (key, bytes) in &slabs[..routed_count] {
                if m.cache.get(*key).is_none() && crate::catalog::read_ahead(bytes) {
                    m.stats.expert_read_ahead_bytes += bytes.len() as u64;
                }
            }
        }
        for (i, (key, bytes)) in slabs.into_iter().enumerate() {
            if m.cache.get(key).is_none() {
                let expert = routed && i < routed_count;
                let start = std::time::Instant::now();
                let data = self.stream.clone_htod(bytes).map_err(error)?;
                let cost = start.elapsed();
                m.cache.admit(key, data, expert, &mut m.stats);
                if expert {
                    m.cache.note_transfer(key, cost);
                }
            }
            m.cache.touch(key, m.stats.launches);
        }
        m.route_words.clear();
        self.append_routes(m, &keys, jobs, shared, groups);
        self.upload_routes(m)?;
        Ok(true)
    }

    fn append_routes(
        &self,
        m: &mut Memory,
        keys: &[Key],
        jobs: usize,
        shared: usize,
        groups: &[u64],
    ) {
        let address = |key: Key| m.cache.get(key).unwrap().device_ptr(&self.stream).0;
        let words = &mut m.route_words;
        if shared != 0 {
            let route_end = keys.len() - shared;
            for (i, &key) in keys.iter().enumerate() {
                let job = if i < route_end { i % jobs } else { jobs };
                words.extend([address(key), 1 | (job as u64) << 8]);
            }
        } else if groups.is_empty() {
            words.extend(keys.iter().copied().map(address));
        } else {
            for bank in keys.chunks_exact(jobs) {
                for &word in groups {
                    let first = (word >> 8) as u8 as usize;
                    words.extend([address(bank[first]), word]);
                }
            }
        }
    }

    fn upload_routes(&self, m: &mut Memory) -> io::Result<()> {
        let addresses = &m.route_words;
        if m.pointers.len() < addresses.len() {
            m.pointers = self.stream.alloc_zeros(addresses.len()).map_err(error)?
        }
        self.stream
            .memcpy_htod(addresses, &mut m.pointers)
            .map_err(error)?;
        m.stats.activation_upload_bytes += (addresses.len() * 8) as u64;
        Ok(())
    }

    fn project_banks(
        &self,
        m: &mut Memory,
        banks: &[ExpertBank<'_>],
        jobs: usize,
        per_input: usize,
        visits: usize,
        first_word: usize,
    ) -> io::Result<()> {
        let rows = banks[0].rows;
        let width = banks[0].width;
        let words = if visits == jobs { visits } else { 2 * visits };
        let paired = banks
            .iter()
            .all(|b| (b.kind, b.stride) == (banks[0].kind, banks[0].stride));
        let span = if paired { banks.len() } else { 1 };
        let cfg = LaunchConfig {
            grid_dim: ((rows * 32).div_ceil(128) as u32, visits as u32, span as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        for i in (0..banks.len()).step_by(span) {
            let b = &banks[i];
            let start = first_word + i * words;
            let tab = m.pointers.slice(start..start + span * words);
            let mut dest = m
                .output
                .slice_mut(i * rows * jobs..(i + span) * rows * jobs);
            // SAFETY: all slabs live through synchronization. Groups form a
            // partition of the jobs and paired banks write disjoint outputs.
            unsafe {
                self.stream
                    .launch_builder(&self.functions[&(100 + b.kind)])
                    .arg(&tab)
                    .arg(&m.input)
                    .arg(&mut dest)
                    .arg(&(width as i32))
                    .arg(&(b.stride as i32))
                    .arg(&(rows as i32))
                    .arg(&(per_input as i32))
                    .arg(&(jobs as i32))
                    .launch(cfg)
            }
            .map_err(error)?;
        }
        m.stats.projected_weight_bytes += banks
            .iter()
            .map(|b| (b.stride * b.rows * visits) as u64)
            .sum::<u64>();
        m.stats.launches += (banks.len() / span) as u64;
        Ok(())
    }

    /// One shared expert appears at every position. Use the same bank
    /// layout as a repeated route, but keep both slabs in the shared cache.
    pub(crate) fn shared_gate_up(
        &self,
        banks: [ExpertBank<'_>; 2],
        x: &[f32],
        out: &mut [f32],
    ) -> io::Result<bool> {
        let [gate, up] = &banks;
        let n = x
            .len()
            .checked_div(gate.width)
            .ok_or_else(|| error("empty input width"))?;
        if !(1..=5).contains(&n)
            || gate.kind != up.kind
            || !self.supports_routed(gate.kind)
            || self.native_weight_limit().is_none()
        {
            return Ok(false);
        }
        if (gate.rows, gate.width, gate.stride) != (up.rows, up.width, up.stride)
            || x.len() != n * gate.width
            || out.len() != n * gate.rows * 2
            || banks.iter().any(|b| b.data.len() != b.stride * b.rows)
        {
            return Err(error("invalid shared expert geometry"));
        }
        let mut mem = self.memory.borrow_mut();
        let m = &mut *mem;
        let ids = &[0; 5][..n];
        let groups = if n == 1 {
            Vec::new()
        } else {
            grouped_jobs(ids)?
        };
        // A constrained stage can always use the original two projections.
        if !m.cache.fits(gate.data.len() + up.data.len())
            || !self.prepare_banks(m, BankPlan::new(&banks, ids)?, &groups, false)?
        {
            return Ok(false);
        }
        if m.input.len() < x.len() {
            m.input = self.stream.alloc_zeros(x.len()).map_err(error)?;
        }
        if m.output.len() < out.len() {
            m.output = self.stream.alloc_zeros(out.len()).map_err(error)?;
        }
        self.stream.memcpy_htod(x, &mut m.input).map_err(error)?;
        self.time_start()?;
        self.project_banks(m, &banks, n, 1, 1, 0)?;
        self.time_end()?;
        self.stream
            .memcpy_dtoh(&m.output.slice(..out.len()), out)
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        m.stats.activation_upload_bytes += (x.len() * 4) as u64;
        m.stats.result_download_bytes += (out.len() * 4) as u64;
        Ok(true)
    }

    pub(crate) fn routed<const ACTIVE: usize>(
        &self,
        banks: [ExpertBank<'_>; 3],
        shared: Option<(&[ExpertBank<'_>; 3], f32)>,
        ids: &[usize],
        weights: &[[f32; ACTIVE]],
        x: &[f32],
        out: &mut [f32],
    ) -> io::Result<bool> {
        self.routed_block(&banks, shared, ids, weights, x, out)
    }

    /// Inkling uses one combined gate/up slab per expert, followed by
    /// soft-capped SiTU and a down projection. Keep the packed slab intact.
    pub(crate) fn routed_situ(
        &self,
        banks: [ExpertBank<'_>; 2],
        ids: &[usize],
        weights: &[[f32; 8]],
        x: &[f32],
        out: &mut [f32],
    ) -> io::Result<bool> {
        self.routed_block(&banks, None, ids, weights, x, out)
    }

    fn routed_block<const ACTIVE: usize>(
        &self,
        banks: &[ExpertBank<'_>],
        shared: Option<(&[ExpertBank<'_>; 3], f32)>,
        ids: &[usize],
        weights: &[[f32; ACTIVE]],
        x: &[f32],
        out: &mut [f32],
    ) -> io::Result<bool> {
        if ids.is_empty() || !banks.iter().all(|b| self.supports_routed(b.kind)) {
            return Ok(false);
        }
        let (first_banks, last_bank) = banks.split_at(banks.len() - 1);
        let gate = &first_banks[0];
        let down = &last_bank[0];
        let fused = first_banks.len() == 1;
        let jobs = ids.len() + usize::from(shared.is_some());
        let elements = down.width * jobs;
        if ids.len() != weights.len() * ACTIVE
            || (fused && (shared.is_some() || down.width != 1152 || gate.rows != 2 * down.width))
            || (!fused
                && first_banks
                    .iter()
                    .any(|b| (b.rows, b.width) != (down.width, down.rows)))
            || gate.width != down.rows
            || x.len() != weights.len() * gate.width
            || out.len() != x.len()
            || out.len() > elements
        {
            return Err(error("invalid grouped expert geometry"));
        }

        let groups = if weights.len() == 1 {
            Vec::new()
        } else {
            grouped_jobs(ids)?
        };
        let visits = if groups.is_empty() {
            ids.len()
        } else {
            groups.len()
        };
        let mut first = BankPlan::new(first_banks, ids)?;
        let mut finish = BankPlan::new(last_bank, ids)?;
        if let Some((common, _)) = shared {
            if weights.len() != 1
                || jobs > 256
                || self.native_weight_limit().is_none()
                || banks.iter().zip(common).any(|(a, b)| {
                    (a.rows, a.width) != (b.rows, b.width) || !self.supports_routed(b.kind)
                })
            {
                return Ok(false);
            }
            first.append_shared(&common[..2])?;
            finish.append_shared(&common[2..])?;
            // A grant can shrink after opening. Leave both caches untouched
            // if the original separate launches are required.
            let cap = self.cache_limit();
            if [&first, &finish]
                .iter()
                .any(|plan| plan.slabs.iter().map(|(k, _)| k.1).sum::<usize>() > cap)
            {
                return Ok(false);
            }
        }
        let mut mem = self.memory.borrow_mut();
        let m = &mut *mem;
        // Legacy expert dispatch preserves the shared set. Native eligibility
        // depends only on the configured cap. Under this exclusive borrow
        // neither phase can reduce the capacity available to the other.
        if !m
            .cache
            .eligible(finish.slabs.iter().map(|s| s.0), true, self.limit)?
        {
            return Ok(false);
        }
        // For a warm route all three banks are already admitted. Pack both
        // phases in a single table, refreshing live device pointers on each
        // call. The exclusive borrow prevents eviction through the final wait.
        let resident = m.cache.pinned_experts
            && self.timer.is_none()
            && (fused || self.functions.contains_key(&mixer::EXPERT_PRODUCT))
            && first
                .slabs
                .iter()
                .chain(&finish.slabs)
                .all(|(k, _)| m.cache.get(*k).is_some());
        let down_offset = if resident {
            m.route_words.clear();
            self.append_routes(m, &first.keys, first.jobs, first.shared, &groups);
            let offset = m.route_words.len();
            self.append_routes(m, &finish.keys, finish.jobs, finish.shared, &groups);
            self.upload_routes(m)?;
            for &(key, _) in first.slabs.iter().chain(&finish.slabs) {
                m.cache.touch(key, m.stats.launches);
            }
            m.stats.resident_route_panels += 1;
            offset
        } else {
            if !self.prepare_banks(m, first, &groups, true)? {
                return Ok(false);
            }
            0
        };
        // Reuse input for the gated product, then the mixed result. Router
        // weights occupy its disjoint tail. Never resize away a live up row.
        let output_len = (2 * elements).max(down.rows * jobs);
        if m.input.len() < elements + jobs {
            m.input = self.stream.alloc_zeros(elements + jobs).map_err(error)?;
        }
        if m.output.len() < output_len {
            m.output = self.stream.alloc_zeros(output_len).map_err(error)?;
        }
        self.stream.memcpy_htod(x, &mut m.input).map_err(error)?;
        self.time_start()?;
        let per_input = ACTIVE + usize::from(shared.is_some());
        self.project_banks(m, first_banks, jobs, per_input, visits, 0)?;
        if let Some((common, _)) = shared {
            self.project_banks(m, &common[..2], jobs, per_input, 1, 4 * ACTIVE)?;
        }
        self.time_end()?;
        let device_product = if fused {
            Some(&self.functions[&142])
        } else {
            self.functions.get(&mixer::EXPERT_PRODUCT)
        };
        let host_gates = if device_product.is_some() {
            0
        } else {
            elements
        };
        let mut activated = std::mem::take(&mut m.gate_scratch);
        activated.resize(host_gates + jobs, 0.);
        if host_gates != 0 {
            self.stream
                .memcpy_dtoh(&m.output.slice(..elements), &mut activated[..elements])
                .map_err(error)?;
        }
        if !resident {
            // A miss can evict the first phase's slabs or replace its table.
            self.stream.synchronize().map_err(error)?;
            self.accumulate_time(&mut m.stats)?;
        }
        m.stats.activation_upload_bytes += (x.len() * 4) as u64;
        m.stats.result_download_bytes += (host_gates * 4) as u64;

        // Gate/up slabs can now be evicted, even under a single-row budget.
        if !resident && !self.prepare_banks(m, finish, &groups, true)? {
            return Err(error("admitted CUDA down projection lost its reservation"));
        }
        if host_gates != 0 {
            crate::activation_rows(
                &mut activated[..host_gates],
                per_input * gate.rows,
                |_, row| crate::activation::multiply(row, None),
            );
        }
        activated[host_gates..host_gates + ids.len()].copy_from_slice(weights.as_flattened());
        if let Some((_, weight)) = shared {
            activated[host_gates + ids.len()] = weight;
        }
        self.stream
            .memcpy_htod(
                &activated,
                &mut m.input.slice_mut(elements - host_gates..elements + jobs),
            )
            .map_err(error)?;
        self.time_start()?;
        // The ordinary product reads up. The device product additionally
        // consumes the gate directly. Neither touches the input tail.
        let (kernel, src) = match device_product {
            Some(kernel) => {
                m.stats.device_expert_gates += elements as u64;
                (kernel, m.output.slice(..2 * elements))
            }
            None => (
                &self.functions[&140],
                m.output.slice(elements..2 * elements),
            ),
        };
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&mut m.input)
                .arg(&src)
                .arg(&(elements as i32))
                .launch(LaunchConfig::for_num_elems(elements as u32))
        }
        .map_err(error)?;
        self.project_banks(m, last_bank, jobs, 1, visits, down_offset)?;
        if let Some((common, _)) = shared {
            self.project_banks(m, &common[2..], jobs, 1, 1, down_offset + 2 * ACTIVE)?;
        }
        let (mut mixed, weights) = m.input.split_at_mut(elements);
        // Every thread reads all ranks of one coordinate, then writes it once.
        unsafe {
            self.stream
                .launch_builder(&self.functions[&141])
                .arg(&m.output)
                .arg(&weights.slice(..jobs))
                .arg(&mut mixed)
                .arg(&(down.rows as i32))
                .arg(&(per_input as i32))
                .arg(&(out.len() as i32))
                .launch(LaunchConfig::for_num_elems(out.len() as u32))
        }
        .map_err(error)?;
        self.time_end()?;
        self.stream
            .memcpy_dtoh(&mixed.slice(..out.len()), out)
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        self.accumulate_time(&mut m.stats)?;
        m.stats.launches += 2;
        m.stats.routed_assignments += ids.len() as u64;
        m.stats.routed_groups += visits as u64;
        m.stats.activation_upload_bytes += (activated.len() * 4) as u64;
        m.gate_scratch = activated;
        m.stats.result_download_bytes += (out.len() * 4) as u64;
        Ok(true)
    }
}

#[test]
fn repeated_experts_share_a_traversal_without_losing_rank_or_tail() {
    let ids: Vec<_> = (0..16)
        .flat_map(|t| [255, t, 32, 33, 34, 35, 36, 37 + t % 3])
        .collect();
    let groups = grouped_jobs(&ids).unwrap();
    let mut seen = vec![false; ids.len()];
    for word in &groups {
        let bytes = word.to_le_bytes();
        assert!((1..=5).contains(&bytes[0]));
        for &job in &bytes[1..=bytes[0] as usize] {
            assert_eq!(ids[job as usize], ids[bytes[1] as usize]);
            assert!(!std::mem::replace(&mut seen[job as usize], true));
        }
    }
    assert!(seen.into_iter().all(|s| s));
    assert_eq!(groups.len(), 6 * 4 + 16 + 2 + 1 + 1);
    assert!(grouped_jobs(&[0, 1, 2, 3]).unwrap().is_empty());
    assert!(grouped_jobs(&[0, 256]).is_err());
}

#[test]
fn last_job_in_a_full_pair_keeps_its_rank() {
    let mut ids: Vec<_> = (0..256).collect();
    assert!(grouped_jobs(&ids).unwrap().is_empty());
    ids[255] = 0;
    let groups = grouped_jobs(&ids).unwrap();
    assert_eq!(groups.len(), 255);
    assert_eq!(&groups[0].to_le_bytes()[..3], &[2, 0, 255]);
    ids.push(1);
    assert!(grouped_jobs(&ids).is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn unaffordable_down_bank_preserves_the_warm_cache_before_gate_up() -> io::Result<()> {
    // Two IQ4_XS rows fit below one BF16 row. A failed legacy attempt
    // previously evicted the warm matrix, uploaded and ran the first pair.
    const W: usize = 256;
    let pair = vec![0u8; W * 136 * 2];
    let down = vec![0u8; 2 * W * W];
    let mut gpu = Device::new(0, down.len())?;
    gpu.resize_weight_cache(pair.len());
    let x = vec![0.; W];
    let mut output = vec![0.; W];
    let warm = vec![0u8; W * 136];
    assert!(gpu.project(23, &warm, W, 136, false, &x, &mut output)?);
    let before = gpu.stats();
    let run = |gpu: &Device, output: &mut [f32]| {
        let bank = |data, kind, stride| ExpertBank {
            data,
            kind,
            stride,
            width: W,
            rows: W,
        };
        gpu.routed(
            [
                bank(&pair[..W * 136], 23, 136),
                bank(&pair[W * 136..], 23, 136),
                bank(&down, 30, W * 2),
            ],
            None,
            &[0],
            &[[1.]],
            &x,
            output,
        )
    };
    // A legacy fallback leaves the logical shared set in place, too.
    assert!(!run(&gpu, &mut output)?);
    gpu.pin_native_experts(down.len());
    gpu.resize_weight_cache(pair.len());
    assert!(run(&gpu, &mut output).is_err());
    let after = gpu.stats();
    assert_eq!(before.weight_upload_bytes, after.weight_upload_bytes);
    assert_eq!(before.launches, after.launches);
    assert_eq!(before.evictions, after.evictions);
    assert_eq!(before.weight_bytes, after.weight_bytes);
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn shared_pair_matches_independent_banks_and_respects_a_smaller_cache() -> io::Result<()> {
    const WIDTH: usize = 256;
    const ROWS: usize = 128;
    const STRIDE: usize = WIDTH / 32 * 34;
    let mut data = vec![0; 2 * ROWS * STRIDE];
    for (i, b) in data.chunks_exact_mut(34).enumerate() {
        b[..2].copy_from_slice(&0x3000_u16.to_le_bytes());
        for (j, v) in b[2..].iter_mut().enumerate() {
            *v = (i * 37 + i / 53 + j * 13) as u8;
        }
    }
    let bytes = data.len();
    let (a, b) = data.split_at(bytes / 2);
    let banks = || {
        [a, b].map(|data| ExpertBank {
            data,
            kind: 8,
            width: WIDTH,
            stride: STRIDE,
            rows: ROWS,
        })
    };
    let mut gpu = Device::new(0, bytes)?;
    gpu.pin_native_experts(bytes);
    for n in [1, 5] {
        let input: Vec<_> = (0..n * WIDTH).map(|i| (i as f32 * 0.11).sin()).collect();
        let mut expected = vec![0.; 2 * n * ROWS];
        for (w, out) in [a, b].into_iter().zip(expected.chunks_exact_mut(n * ROWS)) {
            assert!(gpu.project(8, w, WIDTH, STRIDE, false, &input, out)?);
        }
        let mut output = vec![0.; expected.len()];
        gpu.resize_weight_cache(bytes - 1);
        assert!(!gpu.shared_gate_up(banks(), &input, &mut output)?);
        gpu.resize_weight_cache(bytes);
        let before = gpu.stats();
        assert!(gpu.shared_gate_up(banks(), &input, &mut output)?);
        let after = gpu.stats();
        assert_eq!(after.launches, before.launches + 1);
        assert_eq!(after.expert_weight_bytes, 0);
        assert!(
            output
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    Ok(())
}
