use super::*;
use crate::checkpoint::{dense_bytes, dense_state};

#[test]
#[ignore = "requires CUDA"]
fn private_causal_windows_and_restored_pages() {
    exercise(0, false, None);
}

#[test]
#[ignore = "requires CUDA ordinal 1 and DRACONITIC_CUDA_GRAPHS=1"]
fn graph_replay_refreshes_pages_extents_and_liveness() {
    exercise(1, true, None);
}

#[test]
#[ignore = "requires two CUDA devices and DRACONITIC_CUDA_GRAPHS=1"]
fn split_graph_relay_matches_pageable_copy() {
    exercise(0, false, Some(1));
}

fn exercise(ordinal: usize, check_graphs: bool, second: Option<usize>) {
    let gpu = Device::new(ordinal, 64 << 20).unwrap();
    let peer = second.map(|i| Device::new(i, 64 << 20).unwrap());
    let mut seed = 91u64;
    let mut digit = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 56) as u8
    };
    // Distinct, unaligned FP4 windows and scales catch swapped arguments
    // in Q/K/V and gate/up. Include subnormal and zero block scales.
    let mut fp = vec![0u8; (512 * 128 / 16 + 6) * 9];
    for b in fp.chunks_exact_mut(9) {
        b[0] = digit() % 65;
        b[1..].fill_with(&mut digit);
    }
    let mut head = vec![0u8; 256 * 128 / 32 * 34];
    for row in head.chunks_exact_mut(136) {
        row.fill_with(&mut digit);
        for b in row[..104].chunks_exact_mut(26) {
            b[..2].copy_from_slice(&f16::from_f32(0.001).to_le_bytes());
        }
    }
    let mat = |rows, cols, offset: usize| Matrix {
        prefix: None,
        device: Some(&gpu),
        compact: Some((FP4, cols / 16 * 9, 0.015 + 0.0003 * offset as f32)),
        data: &fp[offset * 9..][..rows * cols / 16 * 9],
        cols,
    };
    let table = || Matrix {
        prefix: None,
        device: Some(&gpu),
        compact: Some((Q8, 136, 1.)),
        data: &head,
        cols: 128,
    };
    let cfg = serde_json::from_value(serde_json::json!({
        "model_type":"qwen3","hidden_size":128,"intermediate_size":256,"num_attention_heads":4,
        "num_key_value_heads":1,"num_hidden_layers":2,"vocab_size":256,"head_dim":128,
        "rms_norm_eps":1e-6,"rope_theta":10000.,"max_position_embeddings":128,
        "hidden_act":"silu","attention_bias":false,"tie_word_embeddings":true
    }))
    .unwrap();
    let mut m = Decoder {
        cfg,
        packed: true,
        talon: None,
        specialized: None,
        embedding: table(),
        head: table(),
        norm: vec![1.; 128],
        inv_freq: (0..64).map(|j| 10000f32.powf(-(j as f32) / 64.)).collect(),
        head_scales: Default::default(),
        stages: vec![],
        layers: (0..2)
            .map(|i| Layer {
                norm: vec![1.; 128],
                post: vec![1.; 128],
                q: mat(512, 128, 0),
                k: mat(128, 128, 1),
                v: mat(128, 128, 2),
                o: mat(128, 512, 3),
                q_norm: Some(vec![1.; 128]),
                k_norm: Some(vec![1.; 128]),
                gate: mat(256, 128, 4),
                up: mat(256, 128, 5),
                down: mat(128, 256, 6),
                mix: if i == 0 {
                    vec![[1., 0.03, -0.04, 1.]; 256]
                } else {
                    vec![]
                },
            })
            .collect(),
    };
    let ids: Vec<u32> = (1..=63).map(|i| i * 71 % 256).collect();
    let mut reference = m.empty();
    m.push(&mut reference, &ids, None).unwrap();
    if let Some(peer) = &peer {
        m.split(1, peer).unwrap();
    }
    let host = crate::placement::dense_working_set(&m, 0, true);
    let scarce = crate::engine::LoadPool::with_claims(&[], host - 1).unwrap();
    let uploaded = gpu.stats().weight_upload_bytes;
    let refusal = m.prepare_cuda(true, &scarce, 0).unwrap_err();
    assert!(refusal.to_string().contains("host memory"));
    assert!(m.stages.is_empty());
    assert_eq!(gpu.stats().dense_workspace_bytes, 0);
    assert_eq!(gpu.stats().weight_upload_bytes, uploaded);
    m.prepare_cuda(true, &Default::default(), 0).unwrap();
    if !check_graphs && peer.is_none() {
        // Compare every panel width and final-row liveness mode to serial
        // decode. Both layers must still write all K/V even for one output.
        let packed_bytes = 2 * (512 + 128 + 128 + 512 + 3 * 256) * 128 * 9 / 16;
        let workspace = 16 * 4 * (2 * 128 + 2 * 512 + 2 * 128 + 256 + 128) + 8 * 9;
        assert_eq!(gpu.stats().dense_workspace_bytes, workspace);
        let mut serial = m.empty();
        let mut expected = Vec::new();
        let mut scores = Vec::new();
        for n in 1..=16 {
            expected.extend(
                m.panel(&mut serial, &ids[n - 1..n], true)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits),
            );
            scores.extend(m.logits(&serial).unwrap().into_iter().map(f32::to_bits));
            if matches!(n, 5 | 8 | 9 | 16) {
                let x: Vec<_> = expected.iter().copied().map(f32::from_bits).collect();
                let before = gpu.stats();
                let panel = m.head.matvec(&x).unwrap();
                assert!(
                    panel
                        .into_iter()
                        .map(f32::to_bits)
                        .eq(scores.iter().copied())
                );
                assert_eq!(
                    gpu.stats().projected_weight_bytes - before.projected_weight_bytes,
                    head.len() as u64
                );
            }
            let expected_state = dense_bytes(&serial).unwrap();
            for all in [false, true] {
                let mut state = m.empty();
                let before = gpu.stats();
                let rows = m.panel(&mut state, &ids[..n], all).unwrap();
                let after = gpu.stats();
                let bits = rows.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                let skip = if all { 0 } else { (n - 1) * 128 };
                assert_eq!(bits, expected[skip..]);
                assert_eq!(dense_bytes(&state).unwrap(), expected_state);
                assert_eq!(after.launches - before.launches, 2 * 4);
                assert_eq!(
                    after.projected_weight_bytes - before.projected_weight_bytes,
                    packed_bytes
                );
            }
        }
    }
    let mut root = m.empty();
    m.push(&mut root, &ids, None).unwrap();
    assert!(root.hidden.iter().all(|v| v.is_finite()));
    let rms = (root
        .hidden
        .iter()
        .zip(&reference.hidden)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        / 128.)
        .sqrt();
    assert!(rms < 0.1, "reference hidden RMS {rms}");
    let bytes = dense_bytes(&root).unwrap();
    let old = gpu.stats().kv_bytes;
    if !check_graphs && peer.is_none() {
        let greedy = TopKPolicy::new(7, 0., 475).unwrap();
        let mut serial = root.clone();
        let mut tokens = vec![9];
        let mut snapshots = Vec::new();
        for i in 0..5 {
            m.push(&mut serial, &tokens[i..=i], None).unwrap();
            let expected = greedy
                .select_logits(&m.logits(&serial).unwrap(), serial.len as u64)
                .unwrap();
            assert_eq!(m.select(&serial, greedy).unwrap(), expected);
            tokens.push(expected);
            snapshots.push(dense_bytes(&serial).unwrap());
        }
        for keep in 1..=5 {
            let mut branch = root.clone();
            let mut window = tokens[..5].to_vec();
            if keep < 5 {
                window[keep] ^= 1;
            }
            let before = gpu.stats();
            let choices = m.verify(&mut branch, &window, greedy, |_| false).unwrap();
            let after = gpu.stats();
            assert_eq!(choices, tokens[1..=keep]);
            assert_eq!(dense_bytes(&branch).unwrap(), snapshots[keep - 1]);
            assert_eq!(after.launches - before.launches, 2 * 4 + 1);
            assert_eq!(after.ranking_launches - before.ranking_launches, 2);
            assert_eq!(
                after.result_download_bytes - before.result_download_bytes,
                5 * (128 * 4 + 8)
            );
        }
    }
    let policy = TopKPolicy::new(7, 0.7, 475).unwrap();
    let mut serial = root.clone();
    let mut choices = Vec::new();
    let mut states = Vec::new();
    let mut inputs = vec![9];
    for _ in 0..6 {
        m.push(&mut serial, &[*inputs.last().unwrap()], None)
            .unwrap();
        let id = m.select(&serial, policy).unwrap();
        choices.push(id);
        inputs.push(id);
        states.push(dense_bytes(&serial).unwrap());
    }
    drop(serial);
    assert_eq!(gpu.stats().kv_bytes, old);
    for keep in 1..=5 {
        let mut branch = root.clone();
        let mut window = inputs[..5].to_vec();
        if keep < 5 {
            window[keep] ^= 1;
        }
        let actual = m.verify(&mut branch, &window, policy, |_| false).unwrap();
        assert_eq!(actual, choices[..keep]);
        let snapshot = dense_bytes(&branch).unwrap();
        assert_eq!(snapshot, states[keep - 1]);
        assert_eq!(dense_bytes(&root).unwrap(), bytes);
        let mut restored = dense_state(&m, branch.len, &snapshot).unwrap();
        assert_eq!(dense_bytes(&restored).unwrap(), snapshot);
        m.push(&mut restored, &[choices[keep - 1]], None).unwrap();
        assert_eq!(dense_bytes(&restored).unwrap(), states[keep]);
    }
    let mut stop = root.clone();
    assert_eq!(
        m.verify(&mut stop, &inputs[..5], policy, |_| true).unwrap(),
        choices[..1]
    );
    assert_eq!(dense_bytes(&stop).unwrap(), states[0]);
    drop(stop);
    if check_graphs {
        // A private COW page may change address even at the same position.
        // Reuse every graph immediately at a second, different position and
        // across the 64-position tile boundary. Also exceed the slot count.
        let panels = |m: &Decoder<'_>| {
            let mut rows = Vec::new();
            for n in [1, 2, 3, 4, 5, 8, 16] {
                for all in [false, true] {
                    let mut state = root.clone();
                    for part in [&ids[..n], &ids[n..n * 2]] {
                        let out = m.panel(&mut state, part, all).unwrap();
                        assert_eq!(out.len(), if all { 128 * n } else { 128 });
                        rows.push((
                            out.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                            dense_bytes(&state).unwrap(),
                        ));
                    }
                }
            }
            rows
        };
        let before = gpu.stats();
        let captured = panels(&m);
        let after = gpu.stats();
        assert_eq!(after.dense_graph_fallbacks, 0, "{after:?}");
        assert!(after.dense_graph_captures > 8 && after.dense_graph_replays >= 14);
        assert_eq!(
            after.dense_graph_captures + after.dense_graph_replays,
            after.dense_stage_panels
        );
        assert_eq!(after.dense_graph_reserve_bytes, 32 << 20);

        // A failed capture must release its executable, leave the stream
        // usable, and run the untouched panel once through the ordinary path.
        m.stages[0].reject_capture_for_test();
        let mut failed = root.clone();
        m.panel(&mut failed, &ids[..7], true).unwrap();
        assert_eq!(gpu.stats().dense_graph_fallbacks, 1);
        let mut direct = root.clone();
        m.panel(&mut direct, &ids[..7], true).unwrap();
        assert_eq!(dense_bytes(&failed).unwrap(), dense_bytes(&direct).unwrap());
        let start = gpu.stats();
        let plain = panels(&m);
        let end = gpu.stats();
        assert_eq!(end.dense_graph_replays, after.dense_graph_replays);
        assert_eq!(
            end.launches - start.launches,
            after.launches - before.launches
        );
        assert_eq!(
            end.attention_launches - start.attention_launches,
            after.attention_launches - before.attention_launches
        );
        assert_eq!(
            end.projected_weight_bytes - start.projected_weight_bytes,
            after.projected_weight_bytes - before.projected_weight_bytes
        );
        for (i, (left, right)) in captured.iter().zip(&plain).enumerate() {
            assert!(left == right, "mismatched graph result at case {i}");
        }
        assert_eq!(dense_bytes(&root).unwrap(), bytes);
    }
    if let Some(peer) = &peer {
        let panels = |m: &Decoder<'_>| {
            let mut state = root.clone();
            let mut out = Vec::new();
            for (n, all) in [
                (16, false),
                (1, true),
                (2, false),
                (16, true),
                (5, true),
                (1, false),
            ] {
                out.extend(
                    m.panel(&mut state, &ids[..n], all)
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits),
                );
            }
            (out, dense_bytes(&state).unwrap())
        };
        let before = gpu.stats();
        let pinned = panels(&m);
        let sent = gpu.stats();
        let received = peer.stats();
        assert_eq!(sent.dense_relay_pinned_bytes, 2 * 16 * 128 * 4);
        assert_eq!(received.dense_relay_pinned_bytes, 0);
        assert_eq!(sent.dense_relay_fallbacks, 0);
        assert_eq!(sent.dense_relay_panels, sent.dense_stage_panels);
        assert_eq!(sent.dense_relay_panels, received.dense_stage_panels);
        assert_eq!(
            sent.dense_relay_bytes - before.dense_relay_bytes,
            41 * 128 * 4
        );
        assert_eq!(
            sent.result_download_bytes - before.result_download_bytes,
            41 * 128 * 4
        );
        assert!(sent.dense_graph_replays > 0 && received.dense_graph_replays > 0);
        m.stages[0].pageable_relay_for_test();
        let pageable = panels(&m);
        assert!(
            pinned == pageable,
            "FP32 relay changed panel outputs or checkpoint bytes"
        );
        assert_eq!(gpu.stats().dense_relay_fallbacks, 6);
        assert_eq!(gpu.stats().dense_relay_bytes, sent.dense_relay_bytes);
        assert_eq!(dense_bytes(&root).unwrap(), bytes);
    }
    drop(root);
    assert_eq!(gpu.stats().kv_bytes, 0);
    assert!(gpu.stats().kv_copy_bytes > 0);
}
