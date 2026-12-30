use super::*;

#[test]
fn sampled_controller_separates_cold_history_and_prices_expert_overlap() {
    let direct = Cost {
        rounds: 10,
        emitted: 10,
        elapsed_ms: 330.,
        expert_visits: 3200,
    };
    let mut s = Sampled::default();
    assert_eq!(
        s.choose(
            &Cost {
                rounds: 1,
                ..Cost::default()
            },
            4
        ),
        0
    );
    assert_eq!(s.choose(&direct, 4), 2);
    s.warm[1].record(2, 90.);
    assert_eq!(s.choose(&direct, 4), 3);
    s.warm[2].record(3, 80.);
    s.warm[2].expert_visits = 1000;
    assert_eq!(s.choose(&direct, 4), 3);
    s.slower[2] = 2;
    assert_eq!(s.choose(&direct, 4), 0);
    s.slower[2] = 0;
    s.warm[2].expert_visits = 880;
    assert_eq!(s.choose(&direct, 4), 4);
    assert_eq!(s.choose(&direct, 1), 0);
    s.warm[2].record(1, 140.);
    assert_eq!(s.choose(&direct, 4), 0);
}

use crate::engine::Placement;

#[test]
fn rates_charge_full_round_and_keep_plain_ties() {
    let mut stats = Stats::default();
    assert_eq!(depth(&stats.direct, &stats.draft), 0);
    stats.direct.record(1, 2.);
    for i in 0..DEPTH {
        assert_eq!(depth(&stats.direct, &stats.draft), i + 1);
        stats.draft[i].record(i + 2, ((i + 2) * 2) as f64);
    }
    assert_eq!(depth(&stats.direct, &stats.draft), 0);
    stats.draft[2].record(4, 3.);
    assert_eq!(depth(&stats.direct, &stats.draft), 3);
    assert_eq!(depth(&stats.direct, &stats.draft[..2]), 0);
    stats.draft[2].record(1, 100.);
    assert_eq!(depth(&stats.direct, &stats.draft), 0);
    assert_eq!(depth(&stats.direct, &stats.lookup), 1);
}

#[test]
fn repeated_span_is_limited_to_committed_ids_after_the_anchor() {
    let history = [1, 2, 3, 4, 5, 1, 2, 3, 6, 0, 8, 1, 2];
    assert_eq!(repeated(&history, 3, 4), &[6, 0, 8, 1]);
    assert_eq!(repeated(&history, 3, 1), &[6]);
    assert!(repeated(&history, 9, 4).is_empty());
    assert!(repeated(&[0, 1, 2], 3, 4).is_empty());
    assert!(repeated(&[0, 1, 2, 3], 4, 4).is_empty());
}

fn tiny(next: [usize; 8], compact: bool) -> Result<Model> {
    fixture(next, compact, "unknown")
}

fn fixture(next: [usize; 8], compact: bool, unknown: &str) -> Result<Model> {
    let dir = tempfile::tempdir()?;
    let path = crate::pack::fixture::write(dir.path(), next, compact, unknown)?;
    Model::open(path, Placement::Cpu)
}

const CYCLE: [usize; 8] = [1, 2, 3, 4, 5, 6, 0, 7];

#[test]
fn private_draft_forks_fit_the_same_host_promise_as_the_target() -> Result<()> {
    let target = tiny(CYCLE, true)?;
    let session = Conditional::new(&target, false, Some(tiny(CYCLE, false)?))?;
    let draft = session.draft.as_ref().unwrap();
    let claim = Claim {
        state: None,
        extent: 64,
        idle: false,
        host_extra: 0,
    };
    let one = target.allocation(&[claim], 0)?.host;
    let tail = Claim { extent: 8, ..claim }; // The tiny dense draft has an eight-token context.
    let all = one + draft.model.allocation(&[tail; 5], 0)?.host;
    Conditional::reserve_pair(&target, draft, 64, all)?;
    assert!(Conditional::reserve_pair(&target, draft, 64, all - 1).is_err());
    assert!(Conditional::reserve_pair(&target, draft, 64, one).is_err());
    Ok(())
}

#[test]
fn rejects_a_different_tokenizer_even_when_head_sizes_match() -> Result<()> {
    let target = tiny(CYCLE, true)?;
    let draft = fixture(CYCLE, false, "other")?;
    assert_eq!(target.vocabulary(), draft.vocabulary());
    assert!(Conditional::new(&target, false, Some(draft)).is_err());
    Ok(())
}

#[test]
fn independent_prefix_survives_every_cut_rebase_and_matching_stop() -> Result<()> {
    let mut target = tiny(CYCLE, true)?;
    for cut in 0..=DEPTH + 1 {
        let mut next = CYCLE;
        let stop = cut == DEPTH + 1;
        if stop {
            next[2] = 7;
            target = tiny(next, true)?;
        } else if cut < DEPTH {
            next[cut] = 6;
        }
        let mut session = Conditional::new(&target, false, Some(tiny(next, false)?))?;
        session.stats.direct.record(1, 1.);
        for cost in &mut session.stats.draft[..DEPTH - 1] {
            cost.record(1, 2.);
        }
        let mut r = target.request(TopKPolicy::new(1, 0., 77)?)?;
        target.push(&mut r, &[6; 15])?;
        assert_eq!(target.decide(&mut r)?, 0);
        let mut serial = target.fork(&r, r.policy())?;
        target.decide(&mut serial)?;
        let output = session.advance(&mut target, &mut r, DEPTH + 1)?;
        assert_eq!(output.len(), if stop { 3 } else { cut + 1 });
        for id in output {
            assert_eq!(id, target.advance(&mut serial)?);
        }
        assert!(target.snapshot(&r)? == target.snapshot(&serial)?);
        let (offset, retained) = session.draft.as_ref().unwrap().prefix.as_ref().unwrap();
        assert_eq!(retained.tokens(), &r.tokens()[*offset..]);
        assert_eq!(retained.ready(), None);
        assert_ne!(retained.policy().seed(), r.policy().seed());
        assert!(retained.tokens().len() <= 8);
        assert_eq!(session.stats.accepted, if stop { 2 } else { cut });
        assert_eq!(session.stats.draft_inputs, if stop { 6 } else { 8 });
        assert_eq!(session.stats.target_rows, if stop { 3 } else { 5 });
        assert_eq!(session.advance(&mut target, &mut r, 0)?, Vec::<u32>::new());
        if stop {
            assert_eq!(r.ready(), Some(7));
            assert!(session.advance(&mut target, &mut r, 3)?.is_empty());
        }
    }
    Ok(())
}

#[test]
fn sampled_lookup_and_draft_follow_only_target_draws() -> Result<()> {
    let mut target = tiny(CYCLE, true)?;
    let mut session = Conditional::new(&target, true, Some(tiny(CYCLE, false)?))?;
    let mut r = target.request(TopKPolicy::new(3, 1.5, 19)?)?;
    target.push(&mut r, &[3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6])?;
    target.decide(&mut r)?;
    let mut serial = target.fork(&r, r.policy())?;
    target.decide(&mut serial)?;
    let mut left = 22;
    while left != 0 {
        let output = session.advance(&mut target, &mut r, left)?;
        assert!(!output.is_empty() && output.len() <= left);
        left -= output.len();
        for id in output {
            assert_eq!(id, target.advance(&mut serial)?);
        }
        assert!(target.snapshot(&r)? == target.snapshot(&serial)?);
    }
    assert!(session.stats.direct.rounds > 0 && session.stats.proposed > 0);
    Ok(())
}

#[test]
fn reduced_draft_ids_never_restrict_the_target() -> Result<()> {
    let mut target = tiny(CYCLE, true)?;
    let mut session = Conditional::new(&target, false, Some(tiny(CYCLE, true)?))?;
    for invalid in [vec![], vec![1, 1], vec![8]] {
        assert!(session.reduce_head(&target, invalid).is_err());
    }
    session.reduce_head(&target, vec![4, 6, 3])?;
    session.stats.direct.record(1, 1.);
    let mut r = target.request(TopKPolicy::new(1, 0., 3)?)?;
    target.push(&mut r, &[6])?;
    assert_eq!(target.decide(&mut r)?, 0);
    let mut serial = target.fork(&r, r.policy())?;
    target.decide(&mut serial)?;
    let choices = session.advance(&mut target, &mut r, 4)?;
    assert_eq!(choices, vec![1]);
    assert_eq!(target.advance(&mut serial)?, 1);
    assert_eq!(target.snapshot(&r)?, target.snapshot(&serial)?);
    assert_eq!(session.stats.proposed, 1);
    assert_eq!(session.stats.accepted, 0);
    // A permuted shortlist with the next two IDs still buys both matches.
    session.reduce_head(&target, vec![5, 3, 2])?;
    let next = session.advance(&mut target, &mut r, 4)?;
    assert_eq!(next, vec![2, 3, 4]);
    for id in next {
        assert_eq!(target.advance(&mut serial)?, id);
    }
    assert_eq!(target.snapshot(&r)?, target.snapshot(&serial)?);
    Ok(())
}

#[test]
fn processed_windows_agree_at_every_cut_and_exclude_rejected_history() -> Result<()> {
    let mut model = tiny(CYCLE, true)?;
    let ops = Processors {
        allowed_ids: Some((0..7).collect()),
        top_p: 0.9,
        min_p: 0.05,
        presence_penalty: 0.25,
        frequency_penalty: 0.125,
        repetition_penalty: 1.1,
        top_logprobs: Some(4),
        logit_bias: [(2, 0.75)].into_iter().collect(),
    };
    for k in [3, 8] {
        let policy = TopKPolicy::new(k, 0.85, 19)?;
        let mut root = model.request(policy)?;
        model.push(&mut root, &[5; 15])?;
        let first = model.sample_next(&mut root, &ops, None)?;
        for cut in 1..=5 {
            let mut direct = model.fork(&root, policy)?;
            let mut branch = model.fork(&root, policy)?;
            assert_eq!(model.sample_next(&mut direct, &ops, None)?, first);
            assert_eq!(model.sample_next(&mut branch, &ops, None)?, first);
            let gold: Vec<_> = (0..cut)
                .map(|_| model.sample_next(&mut direct, &ops, None))
                .collect::<Result<_>>()?;
            let mut ids: Vec<_> = gold.iter().take(4).map(|s| s.token).collect();
            if cut < 5 {
                ids[cut - 1] = (ids[cut - 1] + 1) % 7;
            }
            ids.resize(4, 3);
            let samples = model.verify_samples(&mut branch, &ids, 5, &ops)?;
            assert_eq!(samples, gold);
            assert_eq!(model.snapshot(&direct)?, model.snapshot(&branch)?);
            assert_eq!(
                model.sample_next(&mut direct, &ops, None)?,
                model.sample_next(&mut branch, &ops, None)?
            );
        }
    }
    Ok(())
}

#[test]
fn foreign_requests_cannot_stop_or_train_the_draft_controller() -> Result<()> {
    let mut target = tiny(CYCLE, true)?;
    let mut other = fixture(CYCLE, true, "different")?;
    let mut session = Conditional::new(&target, false, Some(tiny(CYCLE, false)?))?;
    let policy = TopKPolicy::new(1, 0., 13)?;
    session.stats.direct.record(1, 1.);
    for input in [0, 7] {
        let mut foreign = other.request(policy)?;
        other.push(&mut foreign, &[input])?;
        other.decide(&mut foreign)?;
        let before = other.snapshot(&foreign)?;
        assert!(session.advance(&mut target, &mut foreign, 3).is_err());
        assert_eq!(session.stats.draft_inputs, 0);
        assert_eq!(session.stats.draft_resets, 0);
        assert!(before == other.snapshot(&foreign)?);
    }
    Ok(())
}

#[test]
fn native_match_uses_the_anchor_and_requires_an_existing_successor() {
    let h = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5];
    assert_eq!(suffix::<6>(&h, 6, 4), [7, 8, 9, 1]);
    assert_eq!(suffix::<6>(&h, 6, 2), [7, 8]);
    assert!(suffix::<6>(&h, 7, 4).is_empty());
    let accident = [0, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5];
    assert_eq!(repeated(&accident, 6, 2), [7, 8]);
    assert!(suffix::<6>(&accident, 6, 2).is_empty());
    assert!(suffix::<6>(&[2; 6], 2, 2).is_empty());
    assert_eq!(suffix::<6>(&[2; 7], 2, 2), [2]);
}

#[test]
fn a_channel_marker_can_only_be_the_final_pending_choice() -> Result<()> {
    let mut target = tiny(CYCLE, true)?;
    let mut r = target.request(TopKPolicy::new(1, 0., 0)?)?;
    target.push(&mut r, &[0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3])?;
    let anchor = target.decide(&mut r)?;
    assert_eq!(anchor, 4);
    let mut session = Conditional::chat_lookup(&target, [6, 7, 8, 9])?;
    session.stats.direct.record(1, 100.);
    let o = session.advance(&mut target, &mut r, 5)?;
    assert_eq!(o, [5, 6]);
    assert_eq!(r.ready(), Some(6));
    assert_eq!(r.tokens().last(), Some(&5));
    assert_eq!(session.stats.proposed, 1);
    let mut off = Conditional::chat_lookup(&target, [0, 1, 2, 3])?;
    off.stats.direct.record(1, 100.);
    let o = off.advance(&mut target, &mut r, 5)?;
    assert_eq!(o, [0]);
    assert_eq!(off.stats.proposed, 0);
    Ok(())
}
