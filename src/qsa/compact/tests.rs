use super::*;
use crate::device::Device;

#[test]
fn int8_blocks_use_stored_half_scales_and_signed_codes() {
    let mut values = [0.; GROUP * 3];
    values[..5].copy_from_slice(&[-127., 127., 0.5, 1.5, -2.5]);
    values[GROUP] = f16::from_bits(1).to_f32();
    let mut bytes = [0xff; BLOCK * 3];
    pack(&values, &mut bytes).unwrap();
    assert_eq!(&bytes[..7], &[0, 60, 129, 127, 0, 2, 254]);
    assert_eq!(&bytes[BLOCK..BLOCK + 3], &[1, 0, 1]);
    assert_eq!(&bytes[2 * BLOCK..], &[0; BLOCK]);
    unpack(&bytes, &mut values);
    assert_eq!(&values[..5], &[-127., 127., 0., 2., -2.]);
    for bad in [f32::INFINITY, f32::NAN, f32::MAX] {
        values[0] = bad;
        assert!(pack(&values, &mut bytes).is_err());
    }
}

fn selected(n: usize, scores: &[f32]) -> Vec<u32> {
    let mut s = Selector::new(n);
    if n >= FIRST_SPARSE {
        for (g, &v) in scores.iter().enumerate().rev() {
            s.push(g, v);
        }
    }
    assert!(s.pairs.capacity() <= 1024);
    s.finish()
}

#[test]
fn bounded_rank_matches_full_partition_and_recorded_cutoff_order() {
    for n in (2048..=2060)
        .chain(4095..=4100)
        .chain([0, 1, 2, 3, 4, 7, 8, 6144, 8196, 65536, 65539, CONTEXT])
    {
        let scores: Vec<_> = (0..n / POOL)
            .map(|i| match i % 13 {
                0 => -0.,
                1 => 0.,
                2 => f32::NAN,
                _ => (i * 131 % 333) as f32,
            })
            .collect();
        let rows = selected(n, &scores);
        assert_eq!(rows.len(), (n / POOL).min(KEEP) * POOL + n % POOL);
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        assert!(
            rows.iter()
                .copied()
                .map(|t| t as usize)
                .eq(select_rows(&scores, n))
        );
        let tied = vec![1.; n / POOL];
        assert!(
            selected(n, &tied)
                .into_iter()
                .map(|t| t as usize)
                .eq(select_rows(&tied, n))
        );
    }

    // Reconstruct only the recorded layer-3 ordering at the cutoff. These
    // are ordinal controls, not saved model scores or a long model run.
    let holes: &[&[usize]] = &[&[478], &[430], &[283], &[145], &[249, 359], &[145, 198]];
    for (n, &drop) in (2052..).zip(holes) {
        let mut scores = vec![1.; n / POOL];
        if n == 2052 {
            for g in [357, 362, 423, 478] {
                scores[g] = 0.;
            }
        } else {
            for &g in drop {
                scores[g] = 0.;
            }
        }
        assert!(
            selected(n, &scores)
                .into_iter()
                .map(|t| t as usize)
                .eq((0..n).filter(|t| !drop.contains(&(t / POOL))))
        );
    }
}

fn history(n: usize, cuda: bool) -> History {
    let mut h = History::new(cuda);
    h.reserve(n).unwrap();
    for i in 0..n {
        let page = Arc::get_mut(&mut h.pages[i / PAGE]).unwrap();
        page.allocate().unwrap();
        let kv: [f32; 2 * KV] =
            std::array::from_fn(|c| ((c * 71 + i * 37) % 149) as f32 / 64. - 1.);
        pack(&kv, &mut page.rows[(i % PAGE) * ROW..][..ROW]).unwrap();
        if (i + 1).is_multiple_of(POOL) {
            page.set_pool(
                (i % PAGE) / POOL,
                &std::array::from_fn(|c| ((c + i) % 127) as f32 / 32.),
            );
        }
    }
    h.len = n;
    h
}

#[test]
fn snapshot_rejects_other_programs_damage_and_invalid_payloads() {
    for n in [0, 1, 2, 3, 4, 7, 8, 64, 65, 2048, 2049, 2051, 2052, 2055] {
        let h = history(n, false);
        let bytes = h.snapshot(3, &[-0.; INDEX], false).unwrap();
        assert_eq!(bytes.len(), 56 + n * 1056 + n.div_ceil(4) * 512);
        let mut s = History::restore(3, &bytes, None).unwrap();
        assert_eq!(s.position(), n as u64);
        assert!(s.reserve_tokens(usize::MAX).is_err());
        assert_eq!(s.tail_sum[0].is_sign_negative(), n % POOL != 0);
        assert!(bytes == s.compact.unwrap().snapshot(3, &s.tail_sum, false).unwrap());
        assert!(History::restore(7, &bytes, None).is_err());
        let mut wrong = bytes;
        wrong[..8].copy_from_slice(CUDA);
        assert!(History::restore(3, &wrong, None).is_err());
    }
    let image = history(1, false).snapshot(3, &[0.; INDEX], false).unwrap();
    assert!(History::restore(3, &image[..image.len() - 1], None).is_err());
    for (at, data) in [(12, 1), (23, 1), (HEADER + 1, 0xff), (HEADER + 2, 128)] {
        let mut bad = image.clone();
        bad[at] = data;
        assert!(History::restore(3, &bad, None).is_err());
        let (data, hash) = bad.split_at_mut(image.len() - 32);
        hash.copy_from_slice(&Sha256::digest(data));
        assert!(History::restore(3, &bad, None).is_err());
    }
}

fn reduction(
    gpu: Option<&Device>,
    start: usize,
    ids: &[Vec<u32>],
    table_words: usize,
    launches: u64,
) -> Vec<f32> {
    let n = start + ids.len();
    let mut h = history(n, gpu.is_some());
    let qg: Vec<f32> = (0..ids.len() * QG)
        .map(|i| (i % 59) as f32 / 30. - 1.)
        .collect();
    let mut expected = vec![0f32; qg.len() / 2];
    for (i, rows) in ids.iter().enumerate() {
        let mut decoded = vec![[0.; 2 * KV]; rows.len()];
        for (&t, kv) in rows.iter().zip(&mut decoded) {
            let t = t as usize;
            unpack(&h.pages[t / PAGE].rows[t % PAGE * ROW..][..ROW], kv);
        }
        for head in 0..QUERY_HEADS {
            let j = i * QUERY_HEADS + head;
            let base = head / 8 * HEAD;
            let mut weights: Vec<_> = decoded
                .iter()
                .map(|kv| dot(&qg[j * 2 * HEAD..][..HEAD], &kv[base..][..HEAD]) / 16.)
                .collect();
            let peak = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for w in &mut weights {
                *w = (*w - peak).exp();
            }
            let mass = weights.iter().sum::<f32>();
            for (kv, w) in decoded.iter().zip(weights) {
                for k in 0..HEAD {
                    expected[j * HEAD + k] += w / mass * kv[KV + base + k];
                }
            }
        }
    }
    let mut got = vec![0.; expected.len()];
    if let Some(gpu) = gpu {
        let before = gpu.stats();
        let dense = ids
            .iter()
            .enumerate()
            .all(|(i, v)| v.iter().copied().eq(0..=(start + i) as u32));
        h.device
            .as_mut()
            .unwrap()
            .attend(
                &mut Window::new(gpu),
                (&h.pages, |p| p.rows.as_slice()),
                start,
                (!dense).then_some(ids),
                &qg,
                &mut got,
            )
            .unwrap();
        assert_eq!(
            h.device.unwrap().bytes(),
            QsaState::compact_device_budget(n)
        );
        let after = gpu.stats();
        assert_eq!(after.indexed_launches - before.indexed_launches, launches);
        let reads = after.indexed_kv_read_bytes - before.indexed_kv_read_bytes;
        let saved = after.indexed_kv_saved_bytes - before.indexed_kv_saved_bytes;
        let overlap = if dense && launches == 2 {
            ids.chunks_exact(2).map(|p| p[0].len()).sum::<usize>()
        } else {
            0
        };
        assert_eq!(saved, (overlap * ROW) as u64);
        assert_eq!(
            reads + saved,
            (ids.iter().map(Vec::len).sum::<usize>() * ROW) as u64
        );
        assert_eq!(
            after.activation_upload_bytes - before.activation_upload_bytes,
            (n * ROW + table_words * 8 + got.len() * 4) as u64
        );
    } else {
        h.attend_cpu(ids, &qg, &mut got);
    }
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b).abs() < 3e-6, "{a} != {b}");
    }
    got
}

fn reductions(gpu: Option<&Device>) {
    reduction(gpu, 0, &[vec![0]], 1, 1);
    // The same two queries take the direct path alone, and the ordered
    // merge with an empty second tile when a longer sibling is present.
    let dense: Vec<Vec<u32>> = (63..=65).map(|n| (0..n).collect()).collect();
    let direct = reduction(gpu, 62, &dense[..2], 1, 1);
    let merged = reduction(gpu, 62, &dense, 2, 2);
    assert!(
        direct
            .iter()
            .zip(merged)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // Two overlapping pairs straddle a 64-row tile boundary. The last
    // sibling has no partner and must never read an extra query.
    let longer: Vec<Vec<u32>> = (126..=130).map(|n| (0..n).collect()).collect();
    reduction(gpu, 125, &longer, 3, 2);

    // Arbitrary selections use the same tile boundaries and retain holes.
    let selected = [
        (0..130).step_by(2).collect(),
        (1..131).step_by(2).collect(),
        (0..132).collect(),
    ];
    reduction(gpu, 129, &selected, 3 + 65 + 65 + 33, 2);
    let short = [(0..128).step_by(2).collect(), vec![0, 64, 128]];
    reduction(gpu, 127, &short, 2 + 64 + 3, 1);

    // Skip a group at the page boundary and append every possible tail.
    // The 64-row sibling must leave its second tile empty.
    let grouped: Vec<Vec<u32>> = (0..4)
        .map(|tail| (0..60).chain(64..68 + tail).collect())
        .collect();
    let direct = reduction(gpu, 67, &grouped[..1], 1 + 16, 1);
    let merged = reduction(gpu, 67, &grouped, 4 + 16 + 3 * 17, 2);
    assert!(
        direct
            .iter()
            .zip(merged)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn masked_panel_online_matches_materialized_softmax() {
    reductions(None);
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn cuda_shared_tiles_match_materialized_softmax() {
    let gpu = Device::new(0, 64 << 20).unwrap();
    reductions(Some(&gpu));
}

// One synthetic, full-geometry layer. Each Q8 projection row has a single
// nonzero block, with different coefficients and coordinates across heads.
fn layer_fixture() -> Vec<u8> {
    let tensors = [
        ("attn_q", INPUT, QG),
        ("attn_k", INPUT, KV),
        ("attn_v", INPUT, KV),
        ("attn_output", QUERY_HEADS * HEAD, INPUT),
        ("indexer.q_proj", INPUT, IQ),
        ("indexer.k_proj", INPUT, INDEX),
        ("attn_q_norm", HEAD, 1),
        ("attn_k_norm", HEAD, 1),
        ("indexer.q_norm", INDEX, 1),
        ("indexer.k_norm", INDEX, 1),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let mut payload = Vec::new();
    for (i, (name, width, height)) in tensors.into_iter().enumerate() {
        let name = format!("blk.3.{name}.weight");
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend((if height == 1 { 1u32 } else { 2 }).to_le_bytes());
        bytes.extend((width as u64).to_le_bytes());
        if height != 1 {
            bytes.extend((height as u64).to_le_bytes());
        }
        bytes.extend((if height == 1 { 0u32 } else { 8 }).to_le_bytes());
        bytes.extend((payload.len() as u64).to_le_bytes());
        if height == 1 {
            for _ in 0..width {
                payload.extend(1f32.to_le_bytes());
            }
        } else {
            for r in 0..height {
                let b = payload.len() + (r * 7 + i * 5) % (width / 32) * 34;
                payload.resize(payload.len() + width / 32 * 34, 0);
                payload[b..b + 2].copy_from_slice(&f16::from_f32(1. / 64.).to_le_bytes());
                for j in 0..32 {
                    payload[b + 2 + j] = ((r * 19 + j * 7 + i) % 15) as u8;
                }
            }
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend(payload);
    bytes
}

fn branch(gpu: Option<&Device>) {
    let file = layer_fixture();
    let weights = Weights::open(&file).unwrap().on_device(gpu);
    let layer = QsaLayer::open_compact(&weights, 3).unwrap();
    let reference = QsaLayer::open(&weights, 3).unwrap();
    let x: Vec<_> = (0..9 * INPUT)
        .map(|j| (j % 113) as f32 / 60. - 1.)
        .collect();
    let mut parent = layer.state();
    parent.compact = Some(history(2048, gpu.is_some()));
    layer
        .prefill(&mut parent, &x[..2 * INPUT], &mut vec![0.; 2 * INPUT])
        .unwrap();
    let checkpoint = layer.snapshot(&parent).unwrap();
    assert!(reference.restore(&checkpoint).is_err());
    assert!(
        layer
            .restore(&reference.snapshot(&reference.state()).unwrap())
            .is_err()
    );
    let mut proposed = parent.clone();
    let mut verified = vec![0.; 7 * INPUT];
    let mut tails = Vec::new();
    layer
        .compact_panel(
            &mut proposed,
            &x[2 * INPUT..],
            &mut verified,
            None,
            Some(&mut tails),
        )
        .unwrap();
    assert!(verified.iter().any(|&v| v != 0.));
    let mut serial = layer.restore(&checkpoint).unwrap();
    let mut single = vec![0.; INPUT];
    for (i, input) in x[2 * INPUT..].chunks_exact(INPUT).enumerate() {
        let rows = layer
            .step_with_selection(&mut serial, input, &mut single)
            .unwrap();
        let n = 2051 + i;
        assert_eq!(rows.len(), 2048 + n % 4);
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        assert!(rows[2048..].iter().copied().eq(n / 4 * 4..n));
        assert_eq!(single, &verified[i * INPUT..][..INPUT]);
        let saved = layer.snapshot(&serial).unwrap();
        let mut cut = proposed.clone();
        cut.retain_window(2050, &tails, i + 1).unwrap();
        assert!(layer.snapshot(&cut).unwrap() == saved);
        serial = layer.restore(&saved).unwrap();
    }
    assert!(layer.snapshot(&serial).unwrap() == layer.snapshot(&proposed).unwrap());
    let a = &parent.compact.as_ref().unwrap().pages;
    let b = &proposed.compact.as_ref().unwrap().pages;
    assert!(Arc::ptr_eq(&a[0], &b[0]));
    assert!(!Arc::ptr_eq(a.last().unwrap(), b.last().unwrap()));
    assert!(layer.snapshot(&parent).unwrap() == checkpoint);

    // Retain only the first consumed input. A different fourth member closes
    // the group with exactly the three raw operands of the accepted branch.
    let mut accepted = proposed;
    accepted.retain_window(2050, &tails, 1).unwrap();
    let raw = layer.snapshot(&accepted).unwrap();
    let mut rejected = accepted.clone();
    layer
        .step(&mut rejected, &x[3 * INPUT..4 * INPUT], &mut single)
        .unwrap();
    let mut invalid = vec![f32::NAN; INPUT];
    assert!(layer.step(&mut accepted, &invalid, &mut single).is_err());
    assert!(layer.snapshot(&accepted).unwrap() == raw);
    layer
        .step(&mut accepted, &x[4 * INPUT..5 * INPUT], &mut single)
        .unwrap();
    let mut replay = layer.restore(&raw).unwrap();
    layer
        .step(&mut replay, &x[4 * INPUT..5 * INPUT], &mut invalid)
        .unwrap();
    assert_eq!(single, invalid);
    assert!(layer.snapshot(&accepted).unwrap() == layer.snapshot(&replay).unwrap());
    assert!(layer.snapshot(&accepted).unwrap() != layer.snapshot(&rejected).unwrap());
    assert!(layer.snapshot(&parent).unwrap() == checkpoint);

    // Discard a complete extra page on either side of the host/device mirror.
    let mut state = layer.state();
    state.compact = Some(history(PAGE - 1, gpu.is_some()));
    let mut serial = state.clone();
    let mut tails = Vec::new();
    layer
        .compact_panel(
            &mut state,
            &x[..3 * INPUT],
            &mut verified[..3 * INPUT],
            None,
            Some(&mut tails),
        )
        .unwrap();
    assert_eq!(state.compact.as_ref().unwrap().pages.len(), 2);
    state.retain_window(PAGE - 1, &tails, 1).unwrap();
    assert_eq!(state.compact.as_ref().unwrap().pages.len(), 1);
    assert_eq!(
        state.device_bytes(),
        if gpu.is_some() { PAGE * ROW } else { 0 }
    );
    assert_eq!(state.tail_sum, [0.; INDEX]);
    layer.step(&mut serial, &x[..INPUT], &mut single).unwrap();
    assert_eq!(single, &verified[..INPUT]);
    // Replace the rejected page with a different row at position 64.
    let replacement = &x[3 * INPUT..4 * INPUT];
    layer.step(&mut serial, replacement, &mut single).unwrap();
    layer.step(&mut state, replacement, &mut invalid).unwrap();
    assert_eq!(single, invalid);
    assert!(layer.snapshot(&serial).unwrap() == layer.snapshot(&state).unwrap());
}

#[test]
fn cpu_panel_rollback_and_restore_across_group_closure() {
    branch(None);
}

#[test]
#[ignore = "requires an NVIDIA CUDA device"]
fn cuda_panel_rollback_and_restore_across_group_closure() {
    branch(Some(&Device::new(0, 64 << 20).unwrap()));
}

#[test]
#[ignore = "requires CUDA for the partial page and resident pooled-index checks"]
fn terminal_writes_match_full_queries_through_a_live_successor() -> Result<()> {
    let mut gpu = Device::new(0, 128 << 20)?;
    gpu.enable_pool_index()?;
    let file = layer_fixture();
    let weights = Weights::open(&file)?.on_device(Some(&gpu));
    let layer = QsaLayer::open_compact(&weights, 3)?;
    let x: Vec<_> = (0..68 * INPUT)
        .map(|j| (j % 113) as f32 / 60. - 1.)
        .collect();
    for (base, rows, dead) in [(0, 64, 48), (2048, 55, 32), (16384, 64, 48)] {
        let mut suffix = layer.state();
        suffix.compact = Some(history(base, true));
        // Give the candidate sole ownership of a partly uploaded page.
        layer.prefill(&mut suffix, &x[..3 * INPUT], &mut vec![0.; 3 * INPUT])?;
        let image = layer.snapshot(&suffix)?;
        let mut all = layer.restore(&image)?;
        let input = &x[3 * INPUT..][..rows * INPUT];
        let mut got = vec![0.; (rows - dead) * INPUT];
        assert!(layer.prefill(&mut suffix, input, &mut got).is_err());
        assert!(layer.snapshot(&suffix)? == image);
        let mut expect = vec![0.; rows * INPUT];
        layer.prefill(&mut all, input, &mut expect)?;
        let before = gpu.stats();
        layer.compact_panel(&mut suffix, input, &mut got, None, None)?;
        let after = gpu.stats();
        assert!(
            expect[dead * INPUT..]
                .iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(layer.snapshot(&suffix)? == layer.snapshot(&all)?);
        if base >= 16384 {
            assert_eq!(
                after.pool_queries - before.pool_queries,
                (rows - dead) as u64
            );
            assert_eq!(after.pool_retries, before.pool_retries);
        }
        let next = &x[67 * INPUT..];
        let a = layer.step_with_selection(&mut all, next, &mut expect[..INPUT])?;
        let b = layer.step_with_selection(&mut suffix, next, &mut got[..INPUT])?;
        assert_eq!(a, b);
        assert!(
            expect[..INPUT]
                .iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(layer.snapshot(&suffix)? == layer.snapshot(&all)?);
    }
    Ok(())
}

#[test]
fn transposed_scores_preserve_rounding_causal_cuts_and_image_order() {
    let mut seed = 1937u32;
    let mut value = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * 2f32.powi(-32 - ((seed >> 26) as i32))
    };
    // Partial pages straddle both selection algorithms. The suffix belongs
    // only to later queries. Earlier selectors must not see future groups.
    for start in [2048, 4093, 8191, 16401] {
        let end = start + 16;
        let mut h = History::new(false);
        h.reserve(end).unwrap();
        h.len = start;
        let keys: Vec<[f32; INDEX]> = (0..end / POOL)
            .map(|_| std::array::from_fn(|_| value()))
            .collect();
        for (g, key) in keys.iter().enumerate() {
            Arc::get_mut(&mut h.pages[g / POOLS])
                .unwrap()
                .set_pool(g % POOLS, key);
        }
        let skip = FIRST_SPARSE.saturating_sub(start + 1);
        let queries: Vec<[f32; IQ]> = (skip..16)
            .map(|_| std::array::from_fn(|_| value()))
            .collect();
        let rows = h.select(end, queries.as_flattened());
        if skip == 0 {
            assert_eq!(h.select(start + 1, &queries[0])[0], rows[0]);
            let tied = vec![0.; IQ];
            let expected = select_rows(&vec![0.; (start + 1) / POOL], start + 1);
            assert!(
                h.select(start + 1, &tied)[0]
                    .iter()
                    .map(|&id| id as usize)
                    .eq(expected)
            );
        }
        for (i, q) in queries.iter().enumerate() {
            let n = start + skip + i + 1;
            let expected: Vec<_> = keys[..n / POOL].iter().map(|k| score_pool(q, k)).collect();
            for (p, scores) in expected.chunks(POOLS).enumerate() {
                let actual = h.pages[p].scores(q);
                let portable = h.pages[p].score_lanes(q);
                assert_eq!(portable.map(f32::to_bits), actual.map(f32::to_bits));
                for (a, b) in actual.iter().zip(scores) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            assert!(
                rows[skip + i]
                    .iter()
                    .map(|&r| r as usize)
                    .eq(select_rows(&expected, n))
            );
        }
        h.len = end;
        let tail = [3.25; INDEX];
        let bytes = h.snapshot(3, &tail, false).unwrap();
        let mut words = bytes[HEADER + end * ROW..].chunks_exact(4);
        for key in keys.iter().chain((end % POOL != 0).then_some(&tail)) {
            for x in key {
                assert_eq!(words.next().unwrap(), x.to_le_bytes());
            }
        }
        let restored = History::restore(3, &bytes, None).unwrap();
        assert_eq!(
            restored
                .compact
                .unwrap()
                .snapshot(3, &restored.tail_sum, false)
                .unwrap(),
            bytes
        );
    }
}

#[test]
#[ignore = "a CUDA stage with 256 MiB of free scratch for a full pooled-index differential"]
fn device_index_matches_host_through_a_segment_and_a_rejected_tail() -> Result<()> {
    use crate::device::pool::BLOCK;
    let mut gpu = Device::new(0, 16 << 20)?;
    gpu.enable_pool_index()?;
    let mut rng = 321u32;
    let mut rand = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng as i32 as f32 / 2147483648.0
    };
    let mut hist = History::new(true);
    // Only pooled keys are required. Never allocate a million KV rows here.
    for _ in 0..CONTEXT / PAGE {
        let mut page = Page {
            rows: Vec::new(),
            disk: None,
            pools: vec![[0.; POOLS]; INDEX],
        };
        for lane in 0..POOLS {
            page.set_pool(lane, &std::array::from_fn(|_| rand()));
        }
        hist.pages.push(Arc::new(page));
    }
    let mut iq: Vec<f32> = (0..16 * IQ).map(|_| rand()).collect();
    // Require the earliest ids to survive a completely tied query.
    iq[IQ..2 * IQ].fill(0.);
    for (prior, batch, passes) in [
        (16383, 1, 0),
        (16384, 16, 1),
        (262143, 5, 1),
        (264192, 8, 1),
        (264192, 9, 2),
        (524288, 4, 1),
        (259 * BLOCK, 4, 1),
        (259 * BLOCK, 5, 3),
        (CONTEXT - 16, 16, 4),
        (CONTEXT - 4, 4, 1),
        (CONTEXT - 1, 1, 1),
    ] {
        hist.len = prior;
        let q = &iq[..batch * IQ];
        let end = prior + batch;
        let begin = std::time::Instant::now();
        let expect = hist.select(end, q);
        let host = begin.elapsed();
        let first = hist.indexed_select(&gpu, end, q)?;
        assert_eq!(expect, first);
        let before = gpu.stats();
        let begin = std::time::Instant::now();
        let warm = hist.indexed_select(&gpu, end, q)?;
        let elapsed = begin.elapsed();
        let after = gpu.stats();
        assert_eq!(expect, warm);
        assert_eq!(after.pool_upload_bytes, before.pool_upload_bytes);
        assert_eq!(after.indexed_launches - before.indexed_launches, 2 * passes);
        assert_eq!(after.pool_retries, 0);
        assert_eq!(
            after.pool_queries - before.pool_queries,
            if prior >= 16384 { batch as u64 } else { 0 }
        );
        println!("prior {prior} x {batch}, host {host:?}, resident {elapsed:?}");
    }
    let mut sibling = hist.clone();
    let mut seen = std::collections::HashSet::new();
    for (i, h) in [&hist, &sibling].into_iter().enumerate() {
        let d = h.device.as_ref().unwrap();
        assert_eq!(d.shared_bytes(h.len / PAGE, &mut seen), d.bytes() * i);
    }
    let cut = BLOCK * 10 - 3;
    sibling.len = cut;
    sibling.pages.truncate((cut + 12).div_ceil(PAGE));
    sibling.device.as_mut().unwrap().truncate(cut);
    let index = cut / PAGE;
    let old = sibling.pages[index].as_ref();
    let mut new = old.clone();
    new.set_pool((cut % PAGE) / POOL, &[100.; INDEX]);
    sibling.pages[index] = Arc::new(new);
    for n in [cut, cut + 4] {
        sibling.len = n;
        let expected = sibling.select(n + 8, &iq[..8 * IQ]);
        assert_eq!(
            expected,
            sibling.indexed_select(&gpu, n + 8, &iq[..8 * IQ])?
        );
    }
    assert_eq!(
        hist.select(CONTEXT, &iq[..IQ]),
        hist.indexed_select(&gpu, CONTEXT, &iq[..IQ])?
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA and DRACONITIC_QSA_STREAM=1 DRACONITIC_QSA_RESIDENT=2176"]
fn sealed_cuda_rows_survive_cut_restore_and_fork() -> Result<()> {
    let n = exclusive_pages() * PAGE;
    assert_eq!(n, 2176);
    let gpu = Device::new(0, 128 << 20)?;
    let file = layer_fixture();
    let weights = Weights::open(&file)?.on_device(Some(&gpu));
    let layer = QsaLayer::open_compact(&weights, 3)?;
    let image = history(n - 3, true).snapshot(3, &[0.; INDEX], true)?;
    let mut state = layer.restore(&image)?;
    assert!(layer.snapshot(&state)? == image);
    let x = vec![0.0125; 6 * INPUT];
    let mut y = vec![0.; x.len()];
    let mut tails = Vec::new();
    layer.compact_panel(&mut state, &x, &mut y, None, Some(&mut tails))?;
    let h = state.compact.as_ref().unwrap();
    assert!(h.pages[..n / PAGE].iter().all(|p| p.rows.is_empty()));
    assert_eq!(h.pages[n / PAGE].rows.len(), PAGE * ROW);
    let mut seen = Default::default();
    assert_eq!(state.shared_bytes(&mut seen), (0, 0));
    assert_eq!(
        state.clone().shared_bytes(&mut seen).0,
        n / POOL * INDEX * 4
    );
    let complete = layer.snapshot(&state)?;
    let mut cut = state.clone();
    cut.retain_window(n - 3, &tails, 2)?;
    let mut serial = layer.restore(&layer.snapshot(&cut)?)?;
    let mut expected = vec![0.; 4 * INPUT];
    layer.prefill(&mut serial, &x[2 * INPUT..], &mut expected)?;
    layer.prefill(&mut cut, &x[2 * INPUT..], &mut y[..4 * INPUT])?;
    assert_eq!(&expected, &y[..4 * INPUT]);
    assert!(layer.snapshot(&cut)? == complete);
    assert!(layer.snapshot(&state)? == complete);
    Ok(())
}

#[test]
fn disk_pages_are_private_across_cuts_and_forks() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut h = history(3 * PAGE, false);
    let original = h.snapshot(3, &[0.; INDEX], false)?;
    h.seal_disk(0, dir.path())?;
    h.seal_disk(1, dir.path())?;
    assert_eq!(std::fs::read_dir(dir.path())?.count(), 0);
    assert_eq!(h.snapshot(3, &[0.; INDEX], false)?, original);
    let mut fork = h.clone();
    fork.len = 2 * PAGE - 1;
    fork.pages.truncate(2);
    fork.reserve(2 * PAGE)?;
    let tail = Arc::get_mut(&mut fork.pages[1]).unwrap();
    assert!(tail.disk.is_none());
    assert_eq!(tail.rows, h.pages[1].payload());
    tail.rows[(PAGE - 1) * ROW] ^= 1;
    fork.len += 1;
    fork.seal_disk(1, dir.path())?;
    assert_ne!(fork.pages[1].payload(), h.pages[1].payload());
    assert_eq!(h.snapshot(3, &[0.; INDEX], false)?, original);
    drop(h);
    assert_eq!(fork.pages[0].payload().len(), PAGE * ROW);
    Ok(())
}

#[test]
fn cold_storage_rejects_missing_or_undersized_filesystems() -> Result<()> {
    let root = tempfile::tempdir()?;
    assert!(check_scratch(&root.path().join("missing"), 1).is_err());
    assert!(check_scratch(root.path(), usize::MAX).is_err());
    assert_eq!(std::fs::read_dir(root.path())?.count(), 0);
    Ok(())
}

#[test]
#[ignore = "requires CUDA streaming, a 2176-position prefix and a QSA disk directory"]
fn cold_pages_survive_causal_selection_cut_and_restore() -> Result<()> {
    assert!(disk_dir().is_some());
    let n = exclusive_pages() * PAGE + 2 * PAGE;
    assert_eq!(n, 2304);
    let gpu = Device::new(0, 128 << 20)?;
    let file = layer_fixture();
    let weights = Weights::open(&file)?.on_device(Some(&gpu));
    let layer = QsaLayer::open_compact(&weights, 3)?;
    let image = history(n - 3, true).snapshot(3, &[0.; INDEX], true)?;
    let mut state = layer.restore(&image)?;
    assert!(layer.snapshot(&state)? == image);
    let x = vec![0.0125; 6 * INPUT];
    let mut y = vec![0.; x.len()];
    let mut tails = Vec::new();
    layer.compact_panel(&mut state, &x, &mut y, None, Some(&mut tails))?;
    let h = state.compact.as_ref().unwrap();
    assert!(h.pages[n / PAGE - 1].disk.is_some());
    let complete = layer.snapshot(&state)?;
    let mut cut = state.clone();
    cut.retain_window(n - 3, &tails, 2)?;
    let mut serial = layer.restore(&layer.snapshot(&cut)?)?;
    let mut expected = vec![0.; 4 * INPUT];
    layer.prefill(&mut serial, &x[2 * INPUT..], &mut expected)?;
    layer.prefill(&mut cut, &x[2 * INPUT..], &mut y[..4 * INPUT])?;
    assert_eq!(&expected, &y[..4 * INPUT]);
    assert!(layer.snapshot(&cut)? == complete);
    assert!(layer.snapshot(&state)? == complete);
    Ok(())
}
