//! Compare a forced panel after the prompt with the same teacher inputs one by one.
use draconitic::engine::{Model, Placement, Program, Result};
use draconitic::sampling::{Processors, TopKPolicy};
use std::path::PathBuf;

#[test]
#[ignore = "requires a Qwen4 Q8 Engram pair and two CUDA devices"]
fn teacher_forcing_across_a_decode_fold() -> Result<()> {
    let body = PathBuf::from(std::env::var_os("DRACONITIC_TEST_QWEN4_CHAT").unwrap());
    let placement = Placement::Cuda {
        ordinal: 0,
        weight_bytes: 4096 << 20,
    };
    let policy = TopKPolicy::new(7, 0.7, 13)?;
    for (program, limit) in [(Program::Native, 11), (Program::Stride4, 24)] {
        let mut model = Model::open_program(&body, placement, None, Some((1, 28)), program)?;
        let ids = model.encode(&"red green blue yellow ".repeat(10))?;
        let mut serial = model.request(policy)?;
        model.push(&mut serial, &ids[..3])?;
        serial.begin_generation();
        model.push(&mut serial, &ids[3..2 + limit])?;
        assert_eq!(serial.verification_inputs(3), 1);
        // Exercise a pending anchor and a rejected second proposal. Sampling
        // reports after the fold must count only the accepted history.
        let ops = Processors {
            allowed_ids: Some(ids[1..5].to_vec()),
            frequency_penalty: 0.25,
            top_logprobs: Some(3),
            ..Default::default()
        };
        let mut checked = model.fork(&serial, policy)?;
        let mut direct = model.fork(&serial, policy)?;
        for state in [&mut direct, &mut checked] {
            model.sample_next(state, &Processors::default(), Some(&[ids[2 + limit]]))?;
        }
        let mut expected = Vec::new();
        for _ in 0..3 {
            expected.push(model.sample_next(&mut direct, &ops, None)?);
        }
        let first = model.verify_samples(&mut checked, &[expected[0].token], 3, &ops)?;
        assert_eq!(first, expected[..1]);
        let mut checked = model.restore(&model.snapshot(&checked)?)?;
        let guesses = [expected[1].token, expected[2].token ^ 1];
        assert_eq!(
            model.verify_samples(&mut checked, &guesses, 3, &ops)?,
            expected[1..]
        );
        assert_eq!(checked.tokens(), direct.tokens());
        assert_eq!(checked.ready(), direct.ready());
        assert!(model.scores(&mut checked)? == model.scores(&mut direct)?);
        drop((checked, direct));
        let mut panel = model.fork(&serial, policy)?;
        let mut deferred = model.fork(&serial, policy)?;
        let next = &ids[2 + limit..5 + limit];
        let mut all = vec![0.; next.len() * model.vocabulary()];
        model.push_scored(&mut panel, next, &mut all)?;
        model.push(&mut deferred, next)?;
        for (i, (&id, scores)) in next
            .iter()
            .zip(all.chunks_exact(model.vocabulary()))
            .enumerate()
        {
            model.push(&mut serial, &[id])?;
            let expected = model.scores(&mut serial)?;
            let differences = scores
                .iter()
                .zip(expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differences, 0, "{program:?} row {i}");
        }
        let mut restored = model.restore(&model.snapshot(&deferred)?)?;
        let pending = model.decide(&mut serial)?;
        assert!(!model.is_stop(pending));
        let id = model.advance(&mut serial)?;
        assert_eq!(serial.tokens().last(), Some(&pending));
        for other in [&mut panel, &mut restored] {
            assert_eq!(model.advance(other)?, id);
            assert_eq!(other.tokens(), serial.tokens());
            assert!(model.scores(other)? == model.scores(&mut serial)?);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Qwen4 Q8 Engram pair and Vulkan"]
fn direct_and_worker_claim_the_same_loaded_host_bytes() -> Result<()> {
    use draconitic::engine::{Claim, LoadPool, VulkanPlacement};
    let body = PathBuf::from(std::env::var_os("DRACONITIC_TEST_QWEN4_CHAT").unwrap());
    let placement = VulkanPlacement {
        ordinal: std::env::var("DRACONITIC_VULKAN_TEST_ORDINAL")?.parse()?,
        budget_bytes: 16 << 20,
        layers: 8..9,
    };
    let mut model = Model::open_placed(
        &body,
        Placement::Cpu,
        None,
        None,
        Program::Native,
        Some(placement),
    )?;
    let claims = [Claim {
        state: None,
        extent: 8,
        idle: false,
        host_extra: 123,
    }];
    let before = model.allocation(&claims, 456)?;
    let vk = model.vulkan_stats().unwrap().host_heap_bytes;
    assert!(vk > 0);
    model.enable_progressive_head(8)?;
    let head = model.progressive_head_stats().unwrap().allocated_bytes;
    assert!(head > 0);
    let usage = model.allocation(&claims, 456)?;
    let pool = LoadPool::with_claims(&[(&model, usage.clone())], usize::MAX)?;
    assert_eq!(
        usage.host,
        pool.host_reserved_bytes(),
        "Vulkan {vk}, head {head}"
    );
    assert_eq!(usage.host, before.host + head);
    let mut cap = model.capacity()?;
    cap.host = usage.host - 1;
    assert!(model.reserve(&cap, &usage).is_err());
    assert!(LoadPool::with_claims(&[(&model, usage)], cap.host).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a Qwen4 Q8 Engram pair and two CUDA devices"]
fn native_prompt_across_a_partial_grid_preserves_masks_and_pending_successor() -> Result<()> {
    let body = PathBuf::from(std::env::var_os("DRACONITIC_TEST_QWEN4_CHAT").unwrap());
    let placement = Placement::Cuda {
        ordinal: 0,
        weight_bytes: 4096 << 20,
    };
    let mut model = Model::open_program(&body, placement, None, Some((1, 28)), Program::Native)?;
    let policy = TopKPolicy::new(7, 0.7, 13)?;
    let ids = model.encode(&"red green blue yellow ".repeat(20))?;
    let mut wide = model.request(policy)?;
    model.push(&mut wide, &ids[..3])?;
    let mut narrow = model.fork(&wide, policy)?;
    let chunk = &ids[3..70];
    let before = model.device_stats().unwrap();
    model.push(&mut wide, chunk)?;
    let after = model.device_stats().unwrap();
    for rows in chunk.chunks(16) {
        model.push(&mut narrow, rows)?;
    }
    let direct = model.device_stats().unwrap();
    assert!(after.launches - before.launches < direct.launches - after.launches);
    assert_eq!(wide.route_stats(), narrow.route_stats());
    assert_eq!(wide.route_stats().unwrap().latest_rows, 3);
    for state in [&mut wide, &mut narrow] {
        state.begin_generation();
        model.decide(state)?;
    }
    let image = model.snapshot(&wide)?;
    assert!(image == model.snapshot(&narrow)?);
    let mut restored = model.restore(&image)?;
    assert_eq!(restored.ready(), narrow.ready());
    assert_eq!(model.advance(&mut restored)?, model.advance(&mut narrow)?);
    assert_eq!(restored.tokens(), narrow.tokens());
    assert!(
        model
            .scores(&mut restored)?
            .iter()
            .zip(model.scores(&mut narrow)?)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    Ok(())
}
