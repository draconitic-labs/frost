use super::*;
use DeltaProgram::{Native11, Native24};

#[test]
fn projected_taps_match_each_serial_ring_position() {
    let mut qkvz = vec![f32::NAN; GRID * (CHANNELS + VALUE)];
    for (i, row) in qkvz.chunks_exact_mut(CHANNELS + VALUE).enumerate() {
        row[..CHANNELS].fill(i as f32 + 1.);
    }
    for ring in 0..PAST {
        let mut frames = vec![0.; PAST * CHANNELS];
        for (i, row) in frames.chunks_exact_mut(CHANNELS).enumerate() {
            row.fill(-(i as f32) - 1.);
        }
        let mut expected = frames.clone();
        for i in 0..GRID {
            let at = (ring + i) % PAST;
            let window = taps(&frames, ring, &qkvz, i);
            for (age, tap) in window[..PAST].iter().enumerate() {
                let start = (at + age) % PAST * CHANNELS;
                assert!(*tap == &expected[start..start + CHANNELS]);
            }
            assert!(window[PAST].iter().all(|x| *x == i as f32 + 1.));
            expected[at * CHANNELS..(at + 1) * CHANNELS].copy_from_slice(window[PAST]);
        }
    }
}

fn fresh(program: DeltaProgram) -> DeltaState {
    DeltaState {
        layer: 7,
        position: 0,
        frames: vec![0.; PAST * CHANNELS],
        matrix: Accumulator::Zero,
        journal: None,
        native: Native::new(program),
    }
}

// Synthetic post-convolution operands. Shared keys, independent gates, true
// resets, signed zero, subnormals and an underflowing pair of nonzero gates.
fn rows(start: usize, count: usize) -> Vec<f32> {
    let mut input = vec![0.; count * ROW];
    for (i, row) in input.chunks_exact_mut(ROW).enumerate() {
        let t = start + i;
        for (j, v) in row[..CHANNELS].iter_mut().enumerate() {
            let bits = ((j + t * 4789) as u32).wrapping_mul(0x9e37_79b1);
            *v = ((bits >> 24) as f32 - 126.)
                / if j < KEY {
                    12000.
                } else if j < 2 * KEY {
                    1024.
                } else {
                    128.
                };
        }
        for h in 0..V_HEADS {
            row[CHANNELS + h] = match (h, t) {
                (0, 2 | 63 | 69 | 139) => -0.,
                (16, 64) => 0.,
                (1, 4) => f32::from_bits(1),
                (1, 12 | 13) => 1.0e-24,
                _ => 1. - ((h + t) % 19) as f32 / 128.,
            };
            row[CHANNELS + V_HEADS + h] = 0.21 + ((h + t) % 17) as f32 / 32.;
        }
    }
    input
}

fn advance(state: &mut DeltaState, n: usize, gpu: Option<&Device>) -> Vec<f32> {
    let input = rows(state.position as usize, n);
    let mut out = vec![0.; n * VALUE];
    state
        .native
        .as_mut()
        .unwrap()
        .solve(gpu, state.position, &input, &mut out)
        .unwrap();
    for row in input.chunks_exact(ROW) {
        let ring = state.position as usize % PAST;
        state.frames[ring * CHANNELS..(ring + 1) * CHANNELS].copy_from_slice(&row[..CHANNELS]);
        state.position += 1;
    }
    out
}

fn image(state: &DeltaState) -> Vec<u8> {
    let bytes = state.native.as_ref().unwrap().encode(state).unwrap();
    assert_eq!(state.native_snapshot_bytes(), Some(bytes.len()));
    bytes
}
fn same(a: &DeltaState, b: &DeltaState) {
    assert!(a.same_schedule(b));
    assert!(image(a) == image(b), "different state at {}", a.position);
}

fn initial_base(gpu: Option<&Device>) {
    let mut lazy = fresh(Native11);
    let mut dense = fresh(Native11);
    dense.native.as_mut().unwrap().base = Arc::new(Accumulator::Host(vec![0.; MATRIX]));
    same(&lazy, &restore(7, Native11, &image(&lazy)).unwrap());
    let actual = advance(&mut lazy, 5, gpu);
    let reference = advance(&mut dense, 5, gpu);
    assert!(
        actual
            .iter()
            .zip(reference)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(
        lazy.device_bytes() + lazy.allocated_bytes() + MATRIX * 4,
        dense.device_bytes() + dense.allocated_bytes()
    );
    let saved = image(&lazy);
    let mut old = image(&dense);
    assert_eq!(&saved[..8], b"DRCDLT03");
    assert_eq!(&old[..8], b"DRCDLT02");
    assert_eq!(old.len() - saved.len(), 4 * MATRIX);
    let mut returned = restore(7, Native11, &saved).unwrap();
    same(&lazy, &returned);
    same(&lazy, &restore(7, Native11, &old).unwrap());

    // Even a checksummed -0 is invalid in an old initial matrix.
    let resign = |image: &mut [u8]| {
        let (payload, digest) = image.split_at_mut(image.len() - DIGEST);
        digest.copy_from_slice(&Sha256::digest(payload));
    };
    let base = 40 + PAST * CHANNELS * 4;
    old[base + 3] = 0x80;
    resign(&mut old);
    assert!(restore(7, Native11, &old).is_err());

    let mut branch = lazy.fork().unwrap();
    for state in [&mut branch, &mut returned, &mut dense] {
        state.begin_decode();
        advance(state, 3, gpu);
    }
    same(&branch, &dense);
    same(&returned, &dense);
    assert!(image(&lazy) == saved);
    // Removing a materialized base must fail even at the correct new extent
    // with a fresh digest and no intervening decode merges.
    let mut forged = image(&branch);
    assert_eq!(&forged[..8], b"DRCDLT02");
    forged[..8].copy_from_slice(b"DRCDLT03");
    forged.drain(base..base + 4 * MATRIX);
    resign(&mut forged);
    assert!(restore(7, Native11, &forged).is_err());

    // First fold: (+0 * -0) + (-1 * +0) must give -0, not +0.
    let mut signed = fresh(Native24);
    let mut input = vec![0.; ROW];
    input[KEY..2 * KEY].fill(-1.);
    input[CHANNELS..CHANNELS + V_HEADS].fill(-0.);
    input[CHANNELS + V_HEADS..].fill(1.);
    signed
        .native
        .as_mut()
        .unwrap()
        .solve(gpu, 0, &input, &mut vec![0.; VALUE])
        .unwrap();
    signed.position = 1;
    signed.begin_decode();
    advance(&mut signed, 1, gpu);
    let matrix = &signed.native.as_ref().unwrap().base;
    assert_eq!(
        matrix.prefix_image(1).unwrap()[0].to_bits(),
        (-0f32).to_bits()
    );
}

#[test]
fn implicit_base_matches_dense_and_reads_previous_images() {
    initial_base(None);
}

fn prompt_growth(gpu: Option<&Device>) {
    let journal_bytes = |state: &DeltaState| {
        let records = &state.native.as_ref().unwrap().records;
        records.host_bytes() + records.device_bytes()
    };
    for program in [Native11, Native24] {
        let mut parent = fresh(program);
        let prefix = advance(&mut parent, 5, gpu);
        assert_eq!(journal_bytes(&parent), 8 * RECORD * 4);
        let saved = image(&parent);
        let mut branch = parent.fork().unwrap();
        let mut restored = restore(7, program, &saved).unwrap();
        let mut direct = fresh(program);
        let expected = advance(&mut direct, 9, None);
        for state in [&mut branch, &mut restored] {
            let mut actual = prefix.clone();
            actual.extend(advance(state, 3, gpu));
            assert_eq!(journal_bytes(state), 8 * RECORD * 4);
            actual.extend(advance(state, 1, gpu));
            assert_eq!(journal_bytes(state), GRID * RECORD * 4);
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            same(state, &direct);
        }
        assert!(image(&parent) == saved);
        parent.begin_decode();
        advance(&mut parent, 1, gpu);
        assert_eq!(
            journal_bytes(&parent),
            (program.threshold() + WINDOW - 1) * RECORD * 4
        );
    }
}

#[test]
fn short_prompt_grows_without_folding_after_fork_or_restore() {
    prompt_growth(None);
}

#[test]
fn automatic_panels_stop_at_serial_folds_including_after_restore() {
    assert_eq!(fresh(DeltaProgram::Legacy).automatic_inputs(5), 5);
    for program in [Native11, Native24] {
        let mut state = fresh(program);
        assert_eq!(state.automatic_inputs(usize::MAX), program.threshold());
        assert_eq!(state.automatic_inputs(5), 5);
        advance(&mut state, 5, None);
        // The short prompt tail folds before the next input, regardless of count.
        assert_eq!(state.automatic_inputs(5), 5);
        state.begin_decode();
        assert_eq!(state.automatic_inputs(5), 5);
        let restored = restore(7, program, &image(&state)).unwrap();
        assert_eq!(restored.automatic_inputs(5), 5);
        for _ in 0..program.threshold() - 1 {
            advance(&mut state, 1, None);
        }
        // Native11: 10 + 1; Native24: 23 + 1. The anchor uses the last slot.
        assert_eq!(state.automatic_inputs(5), 1);
        assert_eq!(state.automatic_inputs(0), 0);
        let mut serial = state.fork().unwrap();
        state = restore(7, program, &image(&state)).unwrap();
        assert_eq!(state.automatic_inputs(5), 1);
        let width = state.automatic_inputs(5);
        assert_eq!(
            advance(&mut state, width, None),
            advance(&mut serial, 1, None)
        );
        same(&state, &serial);
        assert_eq!(state.automatic_inputs(5), 5);
        let actual = advance(&mut state, 5, None);
        let expected: Vec<_> = (0..5).flat_map(|_| advance(&mut serial, 1, None)).collect();
        assert_eq!(actual, expected);
        same(&state, &serial);

        // Explicit irregular windows remain legal, including a restored overshoot.
        let mut irregular = fresh(program);
        irregular.begin_decode();
        while irregular.native.as_ref().unwrap().count < program.threshold() - 1 {
            advance(&mut irregular, 1, None);
        }
        advance(&mut irregular, 2, None);
        assert_eq!(
            irregular.native.as_ref().unwrap().count,
            program.threshold() + 1
        );
        assert_eq!(irregular.automatic_inputs(5), 5);
        let restored = restore(7, program, &image(&irregular)).unwrap();
        assert_eq!(restored.automatic_inputs(5), 5);
    }
}

#[test]
fn folding_inside_an_admitted_decode_window_would_change_a_bit() {
    let mut input = vec![0.; 12 * ROW];
    for row in input.chunks_exact_mut(ROW) {
        row[CHANNELS..CHANNELS + V_HEADS].fill(1.);
    }
    input[10 * ROW + KEY] = 1. - f32::EPSILON / 2.;
    input[10 * ROW + 2 * KEY] = 1. + f32::EPSILON;
    input[10 * ROW + CHANNELS + V_HEADS] = 1.;
    input[11 * ROW] = 7. / 128.;
    let mut native = Native::new(Native11).unwrap();
    native.prompt_end = Some(0);
    let mut output = vec![0.; 5 * VALUE];
    for start in [0, 5] {
        native
            .solve(
                None,
                start as u64,
                &input[start * ROW..(start + 5) * ROW],
                &mut output,
            )
            .unwrap();
    }
    let mut split = native.clone();
    native
        .solve(None, 10, &input[10 * ROW..], &mut output[..2 * VALUE])
        .unwrap();
    // The open journal evaluates (k*q)*v. A fold after row 11 gives (k*v)*q.
    assert_eq!(output[VALUE].to_bits(), 0x3d60_0001);
    for start in [10, 11] {
        split
            .solve(
                None,
                start as u64,
                &input[start * ROW..(start + 1) * ROW],
                &mut output[..VALUE],
            )
            .unwrap();
    }
    assert_eq!(output[0].to_bits(), 0x3d60_0000);
}

#[test]
fn triangular_solve_matches_dense_oracle_and_resumes_at_absolute_grid() {
    let mut state = fresh(Native11);
    let mut y = advance(&mut state, 64, None);
    y.extend(advance(&mut state, 62, None));
    let mut split = fresh(Native11);
    let mut pieces = advance(&mut split, 63, None);
    split = restore(7, Native11, &image(&split)).unwrap();
    for n in [1, 1, 32, 29] {
        pieces.extend(advance(&mut split, n, None));
    }
    assert!(
        pieces
            .iter()
            .zip(&y)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    same(&state, &split);
    // Independent FP64 dense recurrence, selected value lanes. Never constructs
    // a triangular coefficient or uses a journal decay product.
    let input = rows(0, 126);
    for h in [0, 1, 16] {
        let mut matrix = [0.0f64; WIDTH];
        let g = h % K_HEADS * WIDTH;
        let v = h * WIDTH + 9;
        for (t, row) in input.chunks_exact(ROW).enumerate() {
            let mut prediction = 0.;
            for i in 0..WIDTH {
                matrix[i] *= row[CHANNELS + h] as f64;
                prediction += matrix[i] * row[KEY + g + i] as f64;
            }
            let delta = (row[2 * KEY + v] as f64 - prediction) * row[CHANNELS + V_HEADS + h] as f64;
            let mut result = 0.;
            for i in 0..WIDTH {
                matrix[i] += delta * row[KEY + g + i] as f64;
                result += matrix[i] * row[g + i] as f64;
            }
            assert!(
                (result - y[t * VALUE + v] as f64).abs() < 2.0e-6,
                "head {h}, row {t}"
            );
        }
    }
}

#[test]
fn irregular_commit_and_stride_four_save_actual_merge_boundaries() {
    for (program, widths, expected) in [(Native11, vec![5, 5, 4], 14), (Native24, vec![4; 6], 24)] {
        let mut state = fresh(program);
        state.begin_decode();
        for n in widths {
            advance(&mut state, n, None);
        }
        let native = state.native.as_deref().unwrap();
        assert_eq!(native.count, expected);
        assert!(native.merges.is_empty());
        let saved = image(&state);
        let mut returned = restore(7, program, &saved).unwrap();
        same(&state, &returned);
        advance(&mut state, 1, None);
        advance(&mut returned, 1, None);
        same(&state, &returned);
        assert_eq!(state.native.as_ref().unwrap().merges, [expected as u8]);
        let saved = image(&state);
        same(&state, &restore(7, program, &saved).unwrap());
        assert!(
            restore(
                7,
                if program == Native11 {
                    Native24
                } else {
                    Native11
                },
                &saved
            )
            .is_err()
        );
        assert!(restore(8, program, &saved).is_err());
        assert!(restore(7, program, &saved[..saved.len() - 1]).is_err());
        for pos in [0, 24, 32, 36, 40, 41] {
            let mut bad = saved.clone();
            bad[pos] ^= 1;
            if pos != 41 {
                let end = bad.len() - DIGEST;
                let hash = Sha256::digest(&bad[..end]);
                bad[end..].copy_from_slice(&hash);
            }
            assert!(restore(7, program, &bad).is_err(), "offset {pos}");
        }
    }
}

fn rollback(gpu: Option<&Device>) {
    let mut parent = fresh(Native11);
    advance(&mut parent, 64, gpu);
    advance(&mut parent, 62, gpu);
    parent.begin_decode();
    for _ in 0..11 {
        advance(&mut parent, 1, gpu);
    }
    assert_eq!(parent.position, 137);
    let original = image(&parent);
    let mut candidate = parent.fork().unwrap();
    assert!(Arc::ptr_eq(
        &parent.native.as_ref().unwrap().base,
        &candidate.native.as_ref().unwrap().base
    ));
    advance(&mut candidate, 5, gpu);
    assert!(!Arc::ptr_eq(
        &parent.native.as_ref().unwrap().base,
        &candidate.native.as_ref().unwrap().base
    ));
    for keep in 0..=6 {
        let raw = rows(137, 5)
            .chunks_exact(ROW)
            .take(5 - PAST)
            .flat_map(|r| r[..CHANNELS].iter().copied())
            .collect();
        let window = DeltaWindow {
            parent: parent.fork().unwrap(),
            candidate: candidate.fork().unwrap(),
            raw,
        };
        if keep > 5 {
            assert!(window.accept(keep).is_err());
            continue;
        }
        let mut cut = window.accept(keep).unwrap();
        let mut expected = parent.fork().unwrap();
        if keep != 0 {
            advance(&mut expected, keep, gpu);
        }
        same(&cut, &expected);
        let mut restored = restore(7, Native11, &image(&cut)).unwrap();
        advance(&mut cut, 1, gpu);
        advance(&mut restored, 1, gpu);
        same(&cut, &restored);
        assert_eq!(cut.position, 138 + keep as u64);
    }
    assert!(original == image(&parent));
}

#[test]
fn all_private_cuts_across_merge_reset_and_ring_wrap() {
    rollback(None);
}

#[test]
fn cuts_crossing_a_threshold_preserve_the_actual_window_schedule() {
    for program in [Native11, Native24] {
        let n = program.threshold() - 1;
        let mut parent = fresh(program);
        parent.begin_decode();
        for _ in 0..n {
            advance(&mut parent, 1, None);
        }
        let mut proposed = parent.fork().unwrap();
        advance(&mut proposed, 5, None);
        let overwritten = rows(n, 5)
            .chunks_exact(ROW)
            .take(5 - PAST)
            .flat_map(|r| r[..CHANNELS].iter().copied())
            .collect::<Vec<_>>();
        for keep in 1..=5 {
            let mut accepted = proposed.fork().unwrap();
            accepted.retain_window(&parent, &overwritten, keep).unwrap();
            let mut direct = parent.fork().unwrap();
            // A nonempty window is one solve, even when it passes the
            // threshold. The next solve folds exactly the committed records.
            advance(&mut direct, keep, None);
            same(&accepted, &direct);
            let mut returned = restore(7, program, &image(&accepted)).unwrap();
            assert_eq!(
                advance(&mut returned, 1, None),
                advance(&mut direct, 1, None)
            );
            same(&returned, &direct);
            assert_eq!(returned.native.unwrap().merges, [(n + keep) as u8]);
        }
    }
}

fn cuda_base_tiles(gpu: &Device) {
    let mut cpu = fresh(Native24);
    let mut cuda = fresh(Native24);
    // (rows, matrix reads, reads avoided). The first fold materializes the
    // matrix without loading it. The second fold reads the old base once.
    for (n, reads, saved) in [
        (64, 0, 0),
        (64, 3, 60),
        (17, 2, 15),
        (16, 1, 15),
        (6, 1, 5),
        (3, 1, 2),
        (1, 1, 0),
    ] {
        let reference = advance(&mut cpu, n, None);
        let before = gpu.stats();
        let actual = advance(&mut cuda, n, Some(gpu));
        let after = gpu.stats();
        let bytes = MATRIX as u64 * 4;
        assert_eq!(
            after.native_base_read_bytes - before.native_base_read_bytes,
            reads * bytes
        );
        assert_eq!(
            after.native_base_saved_bytes - before.native_base_saved_bytes,
            saved * bytes
        );
        assert_eq!(
            after.result_download_bytes - before.result_download_bytes,
            (n * VALUE * 4) as u64
        );
        assert!(
            actual
                .iter()
                .zip(reference)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        same(&cpu, &cuda);
    }
}

fn cuda_nonfinite(gpu: &Device) {
    let mut state = fresh(Native11);
    let mut input = vec![0.; ROW];
    let mut output = vec![0.; VALUE];
    input[KEY] = 2.;
    input[2 * KEY + WIDTH - 1] = f32::MAX;
    input[CHANNELS + V_HEADS] = 1.;
    // Zero query gives a finite result. The subsequent private fold
    // overflows at just one cell, whose lane must invalidate the solve.
    state
        .native
        .as_mut()
        .unwrap()
        .solve(Some(gpu), 0, &input, &mut output)
        .unwrap();
    state.position = 1;
    state.begin_decode();
    let before = image(&state);
    let mut panel = rows(1, 5);
    let mut result = vec![0.; 5 * VALUE];
    let error = state
        .native
        .as_mut()
        .unwrap()
        .solve(Some(gpu), 1, &panel, &mut result)
        .unwrap_err();
    assert_eq!(error.to_string(), "nonfinite native DeltaNet solve");
    assert!(result[WIDTH - 1].is_nan());
    assert!(image(&state) == before);

    // A finite innovation can also overflow only the last output row.
    let mut last = fresh(Native11);
    panel.fill(0.);
    input[0] = 1.;
    panel[4 * ROW..].copy_from_slice(&input);
    let error = last
        .native
        .as_mut()
        .unwrap()
        .solve(Some(gpu), 0, &panel, &mut result)
        .unwrap_err();
    assert_eq!(error.to_string(), "nonfinite native DeltaNet solve");
    assert!(result[4 * VALUE + WIDTH - 1].is_infinite());
    assert_eq!(last.native.unwrap().count, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn ordered_panel_products_preserve_partial_journals_restores_and_rejected_folds() {
    let mut gpu = Device::new(0, 0).unwrap();
    gpu.enable_delta_tiles().unwrap();
    let mut cpu = fresh(Native11);
    let mut cuda = fresh(Native11);
    for n in [64, 64, 7, 48, 9, 16, 32, 16, 1, 8, 2, 1] {
        if cpu.position == 135 {
            cuda = restore(7, Native11, &image(&cuda)).unwrap();
        }
        if cpu.position == 256 {
            cpu.begin_decode();
            cuda.begin_decode();
        }
        let a = advance(&mut cpu, n, None);
        let b = advance(&mut cuda, n, Some(&gpu));
        assert!(a.iter().zip(b).all(|(v, w)| v.to_bits() == w.to_bits()));
        same(&cpu, &cuda);
    }
    assert_eq!(gpu.stats().native_panel_rows, 240);
    assert_eq!(gpu.stats().native_parallel_folds, 5);
    let mut state = fresh(Native11);
    let mut input = vec![0.; GRID * ROW];
    let mut output = vec![0.; GRID * VALUE];
    let last = &mut input[(GRID - 1) * ROW..];
    last[KEY] = 2.;
    last[2 * KEY + WIDTH - 1] = f32::MAX;
    last[CHANNELS + V_HEADS] = 1.;
    state
        .native
        .as_mut()
        .unwrap()
        .solve(Some(&gpu), 0, &input, &mut output)
        .unwrap();
    state.position = GRID as u64;
    let before = image(&state);
    let error = state
        .native
        .as_mut()
        .unwrap()
        .solve(Some(&gpu), state.position, &rows(GRID, GRID), &mut output)
        .unwrap_err();
    assert_eq!(error.to_string(), "nonfinite native DeltaNet solve");
    assert!(image(&state) == before);
    cuda_nonfinite(&gpu);
    rollback(Some(&gpu));
}

#[test]
#[ignore = "requires a CUDA device"]
fn single_stream_transfers_live_same_ordinal_branches_by_value() {
    let a = Device::create(0, 0, true).unwrap();
    let b = Device::new(0, 0).unwrap();
    assert!(a.stats().single_stream && !b.stats().single_stream);
    let mut live = fresh(Native11);
    advance(&mut live, GRID, Some(&a));
    advance(&mut live, 3, Some(&a));
    let mut branch = live.fork().unwrap();
    let expected = advance(&mut live, 4, Some(&a));
    let got = advance(&mut branch, 4, Some(&b));
    assert_eq!(
        b.stats().activation_upload_bytes,
        ((MATRIX + 3 * RECORD + 4 * ROW) * 4) as u64
    );
    assert_eq!(expected, got);
    same(&live, &branch);
    drop(b);
    let before = a.stats().activation_upload_bytes;
    let got = advance(&mut branch, 1, Some(&a));
    assert_eq!(
        a.stats().activation_upload_bytes - before,
        ((MATRIX + 7 * RECORD + ROW) * 4) as u64
    );
    assert_eq!(advance(&mut live, 1, Some(&a)), got);
    same(&live, &branch);
    rollback(Some(&a));
    cuda_nonfinite(&a);
}

#[test]
#[ignore = "requires a CUDA device"]
fn cuda_triangles_private_merges_and_restore_match_cpu_words() {
    let gpu = Device::new(0, 0).unwrap();
    cuda_base_tiles(&gpu);
    cuda_nonfinite(&gpu);
    initial_base(Some(&gpu));
    prompt_growth(Some(&gpu));
    let mut cpu = fresh(Native11);
    let mut cuda = fresh(Native11);
    for n in [63, 1, 1, 61, 5, 5, 4, 1, 8, 8, 1] {
        if cpu.position == 126 {
            cpu.begin_decode();
            cuda.begin_decode();
        }
        let a = advance(&mut cpu, n, None);
        let b = advance(&mut cuda, n, Some(&gpu));
        for (i, (x, y)) in a.into_iter().zip(b).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "position {}, lane {i}",
                cpu.position
            );
        }
        same(&cpu, &cuda);
        if cuda.position <= GRID as u64 {
            assert_eq!(cuda.device_bytes(), GRID * RECORD * 4);
        } else {
            assert!(cuda.device_bytes() >= MATRIX * 4);
        }
        assert!(
            cuda.device_bytes() + cuda.allocated_bytes()
                <= DeltaState::state_budget_for(cuda.position as usize, Native11)
        );
    }
    rollback(Some(&gpu));
    assert!(gpu.stats().recurrent_launches > 20);
}

#[test]
fn projected_window_keeps_exact_rows_and_rejects_wrong_program() {
    // Two constant IQ4_XS banks in the real layout. Reuse the first bank's
    // first 64 rows as the beta/alpha projection for this synthetic layer.
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let mut offset = 0;
    for (name, width, height) in [("in", INPUT, CHANNELS + VALUE), ("out", VALUE, INPUT)] {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(2u32.to_le_bytes());
        bytes.extend((width as u64).to_le_bytes());
        bytes.extend((height as u64).to_le_bytes());
        bytes.extend(23u32.to_le_bytes());
        bytes.extend((offset as u64).to_le_bytes());
        offset += width * height / 256 * 136;
    }
    let begin = bytes.len().next_multiple_of(32);
    bytes.resize(begin + offset, 0);
    for block in bytes[begin..].chunks_exact_mut(136) {
        block[0] = 2;
    }
    let weights = Weights::open(&bytes).unwrap();
    let mut layer = DeltaLayer {
        program: DeltaProgram::Legacy,
        id: 7,
        qkvz: weights.tensor("in").unwrap(),
        beta_alpha: weights.tensor("in").unwrap(),
        out: weights.tensor("out").unwrap(),
        activation: Activation {
            conv: std::array::from_fn(|_| vec![0.2; CHANNELS]),
            dt: vec![0.; V_HEADS],
            negative_a: vec![-0.5; V_HEADS],
            gain: vec![1.; WIDTH],
        },
    };
    let input: Vec<f32> = (1..=5)
        .flat_map(|i| std::iter::repeat_n(i as f32 / 4., INPUT))
        .collect();
    let mut output = vec![0.; input.len()];
    let mut legacy = layer.state_with_journal();
    layer
        .step(&mut legacy, &input[..INPUT], &mut output[..INPUT])
        .unwrap();
    let old = layer.snapshot(&legacy).unwrap();
    assert_eq!(&old[..8], b"DRCDLT01");
    let reopened = layer.restore(&old).unwrap();
    assert!(layer.snapshot_dense(&legacy).unwrap() == layer.snapshot_dense(&reopened).unwrap());
    layer.set_program(Native11);
    assert!(layer.restore(&old).is_err());
    assert!(layer.snapshot(&legacy).is_err());
    let mut parent = layer.state();
    parent.begin_decode();
    let window = layer.verify(&parent, &input, &mut output).unwrap();
    let cut = window.accept(2).unwrap();
    assert_eq!(parent.position(), 0);
    assert_eq!(cut.position(), 2);
    let mut expected = parent.fork().unwrap();
    let mut reference = vec![0.; 2 * INPUT];
    layer
        .prefill(&mut expected, &input[..2 * INPUT], &mut reference)
        .unwrap();
    assert!(reference.iter().any(|&x| x != 0.));
    assert_eq!(output[..2 * INPUT], reference);
    same(&cut, &expected);
    let saved = layer.snapshot_dense(&cut).unwrap();
    same(&cut, &layer.restore(&saved).unwrap());
    layer.set_program(DeltaProgram::Legacy);
    assert!(layer.restore(&saved).is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_delta_matches_projected_grids_and_preserves_failed_journals() -> Result<()> {
    // Match the installed input and output Q8_0 geometry, using independent
    // synthetic weights. Check both a cold load and all three ring offsets.
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(3u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let mut offset = 0;
    for (name, width, height) in [
        ("in", INPUT, CHANNELS + VALUE),
        ("ba", INPUT, 2 * V_HEADS),
        ("out", VALUE, INPUT),
    ] {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(2u32.to_le_bytes());
        bytes.extend((width as u64).to_le_bytes());
        bytes.extend((height as u64).to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend((offset as u64).to_le_bytes());
        offset += width * height / 32 * 34;
    }
    let begin = bytes.len().next_multiple_of(32);
    bytes.resize(begin + offset, 0);
    let mut seed = 0xc3348ed5u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for block in bytes[begin..].chunks_exact_mut(34) {
        let scale = 0x0c00 | (rand() as u16 & 0x83ff);
        block[..2].copy_from_slice(&scale.to_le_bytes());
        for q in &mut block[2..] {
            *q = (rand() >> 24) as u8
        }
    }
    let gpu = |resident| -> Result<Device> {
        let mut d = Device::create(0, 64 << 20, true)?;
        d.pin_native_experts(64 << 20);
        d.enable_q8_tiles()?;
        d.enable_delta_tiles()?;
        if resident {
            d.enable_mixer()?;
        }
        Ok(d)
    };
    let reference = gpu(false)?;
    let current = gpu(true)?;
    let mut layers = [&reference, &current].map(|d| {
        let weights = Weights::open(&bytes).unwrap().on_device(Some(d));
        DeltaLayer {
            program: Native11,
            id: 7,
            qkvz: weights.tensor("in").unwrap(),
            beta_alpha: weights.tensor("ba").unwrap(),
            out: weights.tensor("out").unwrap(),
            activation: Activation {
                conv: std::array::from_fn(|t| {
                    (0..CHANNELS)
                        .map(|i| ((i * 17 + t * 547) as f32).cos())
                        .collect()
                }),
                dt: vec![0.12; V_HEADS],
                negative_a: vec![-0.4; V_HEADS],
                gain: (0..WIDTH).map(|i| 0.9 + (i as f32 / 200.)).collect(),
            },
        }
    });
    let mut a = layers[0].state();
    let mut b = layers[1].state();
    for (i, n) in [64, 64, 64, 64, 64, 5, 59, 64, 64].into_iter().enumerate() {
        if i == 3 {
            b = restore(7, Native11, &image(&b))?;
        }
        if i == 7 {
            // An invalid tap never replaces the previous frozen base.
            let mut scratch = vec![0.; GRID * INPUT];
            let before = image(&b);
            layers[1].activation.conv[3][789] = f32::NAN;
            assert!(
                layers[1]
                    .prefill(&mut b, &vec![0.25; GRID * INPUT], &mut scratch)
                    .is_err()
            );
            assert!(image(&b) == before);
            layers[1].activation.conv[3][789] = layers[0].activation.conv[3][789];
        }
        let x: Vec<_> = (0..n * INPUT)
            .map(|_| (rand() as i32 as f32) * [1e-10, 9e-10, 2e-9, 1e-8][i % 4])
            .collect();
        let mut y = vec![0.; n * INPUT];
        let mut got = y.clone();
        layers[0].prefill(&mut a, &x, &mut y)?;
        layers[1].prefill(&mut b, &x, &mut got)?;
        for (j, (v, w)) in y.iter().zip(got).enumerate() {
            assert_eq!(v.to_bits(), w.to_bits(), "panel {i}, word {j}");
        }
        same(&a, &b);
    }
    a.begin_decode();
    b.begin_decode();
    for (n, keep) in [(1, 1), (5, 2), (4, 4), (3, 2), (5, 4), (2, 1)] {
        let x: Vec<_> = (0..n * INPUT)
            .map(|_| (rand() as i32 as f32) * 1e-10)
            .collect();
        let mut expected = vec![0.; n * INPUT];
        let mut got = expected.clone();
        a = layers[0].verify(&a, &x, &mut expected)?.accept(keep)?;
        b = layers[1].verify(&b, &x, &mut got)?.accept(keep)?;
        assert_eq!(expected, got);
        same(&a, &b);
    }
    let (a, b) = (reference.stats(), current.stats());
    assert_eq!(a.device_delta_rows, 0);
    assert_eq!(b.device_delta_rows, 6 * GRID as u64 + 20);
    assert!(b.activation_upload_bytes < a.activation_upload_bytes);
    assert!(b.result_download_bytes < a.result_download_bytes);
    Ok(())
}
