use rust_llm_engine::*;

fn config() -> EngineConfig {
    EngineConfig {
        context_limit: 32,
        token_budget: 3,
        running_limit: 2,
        waiting_limit: 3,
        output_capacity: 4,
        page_size: 2,
        page_count: 8,
    }
}
fn engine(c: EngineConfig) -> EngineCore {
    EngineCore::new(c, SimBackend::new(0)).unwrap()
}
fn spec(prompt: &[u32], max_new_tokens: usize) -> RequestSpec {
    RequestSpec {
        prompt: prompt.to_vec(),
        max_new_tokens,
    }
}
fn settle(e: &mut EngineCore) -> BatchCompletion {
    let done = e.completion().unwrap();
    assert_eq!(e.complete(done.clone()), Ok(true));
    done
}
fn dispatch(e: &mut EngineCore) -> BatchPlan {
    let id = e.dispatch().unwrap().unwrap();
    let plan = e.in_flight().unwrap().clone();
    assert_eq!(plan.id, id);
    plan
}
fn tokens(h: &RequestHandle) -> Vec<u32> {
    std::iter::from_fn(|| h.pop_token()).collect()
}

#[test]
fn abc_mixed_batch_and_cancel_while_pinned() {
    let mut e = engine(config());
    let a = e.submit(spec(&[1], 4), vec![11, 12, 13, 14]).unwrap();
    let b = e.submit(spec(&[2], 2), vec![21, 22]).unwrap();
    let c = e.submit(spec(&[3, 4, 5], 2), vec![31, 32]).unwrap();

    let first = dispatch(&mut e);
    assert_eq!(
        first.items.iter().map(|i| i.request).collect::<Vec<_>>(),
        [a.id, b.id]
    );
    assert_eq!(e.dispatch(), Ok(None));
    assert_eq!(a.pop_token(), None);
    settle(&mut e);
    dispatch(&mut e);
    settle(&mut e);
    assert_eq!(b.terminal(), Some(Terminal::Length));
    let third = dispatch(&mut e);
    assert_eq!(third.items.len(), 2);
    assert_eq!(
        (third.items[0].request, third.items[0].phase),
        (a.id, Phase::Decode)
    );
    assert_eq!(third.items[0].inputs, [12]);
    assert_eq!(
        (third.items[1].request, third.items[1].phase),
        (c.id, Phase::Prefill)
    );
    assert_eq!(third.items[1].positions, 0..2);
    assert!(!third.items[1].sample);
    settle(&mut e);
    let fourth = dispatch(&mut e);
    let tail = &fourth.items[1];
    assert_eq!(tail.positions, 2..3);
    assert_eq!(tail.blocks.len(), 2);
    assert_eq!(tail.slots, [(tail.blocks[1], 0)]);
    assert!(tail.sample);
    c.cancel();
    e.apply_cancellations();
    assert_eq!(c.terminal(), Some(Terminal::Cancelled));
    assert_eq!(e.free_pages(), 4); // Two pages each for A and C.
    let done = settle(&mut e);
    assert_eq!(e.complete(done), Ok(false));
    assert_eq!(tokens(&a), [11, 12, 13, 14]);
    assert_eq!(tokens(&b), [21, 22]);
    assert!(tokens(&c).is_empty());
    assert_eq!(a.terminal(), Some(Terminal::Length));
    assert_eq!((e.free_pages(), e.committed_pages()), (8, 0));
    assert_eq!(e.dispatch(), Ok(None));
}

#[test]
fn replay_cli_is_repeatable() {
    let run = || {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_replay"))
            .arg("abc")
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };
    let text = run();
    assert_eq!(text, run());
    assert!(text.ends_with("free_pages=8 committed_pages=0\n"));
}

#[test]
fn validation_and_queue_bounds() {
    let mut cfg = config();
    cfg.running_limit = 4;
    assert!(matches!(
        EngineCore::new(cfg, SimBackend::new(0)),
        Err(Error::InvalidConfig)
    ));
    let mut cfg = config();
    cfg.waiting_limit = 1;
    let mut e = engine(cfg);
    for invalid in [
        spec(&[], 1),
        spec(&[1], 0),
        spec(&[1], usize::MAX),
        spec(&[1], 32),
    ] {
        assert_eq!(
            e.submit(invalid, vec![]).unwrap_err(),
            Error::InvalidRequest
        );
    }
    assert_eq!(
        e.submit(spec(&[1], 16), vec![]).unwrap_err(),
        Error::OverCapacity
    );
    let exact = e.submit(spec(&[1], 15), vec![]).unwrap();
    assert_eq!(
        e.submit(spec(&[1], 1), vec![]).unwrap_err(),
        Error::Overloaded
    );
    dispatch(&mut e);
    assert_eq!(e.committed_pages(), 8);
    let waiting = e.submit(spec(&[1], 1), vec![]).unwrap();
    waiting.cancel();
    settle(&mut e);
    assert_eq!(exact.terminal(), Some(Terminal::Eos));
    assert_eq!(waiting.terminal(), Some(Terminal::Cancelled));
}

#[test]
fn capacity_commitment_blocks_admission_even_with_free_physical_pages() {
    let mut cfg = config();
    cfg.page_count = 3;
    let mut e = engine(cfg);
    let a = e.submit(spec(&[8], 4), vec![7, 0]).unwrap();
    let b = e.submit(spec(&[9], 1), vec![5]).unwrap();
    assert_eq!(dispatch(&mut e).items.len(), 1);
    assert_eq!(e.free_pages(), 2);
    settle(&mut e);
    assert_eq!(dispatch(&mut e).items[0].request, a.id);
    settle(&mut e);
    assert_eq!(dispatch(&mut e).items[0].request, b.id);
    settle(&mut e);
    assert_eq!(e.free_pages(), 3);
}

#[test]
fn failed_multi_request_reservation_is_atomic_and_retryable() {
    let mut e = engine(config());
    e.submit(spec(&[1], 1), vec![1]).unwrap();
    e.submit(spec(&[2], 1), vec![2]).unwrap();
    e.fail_reservation_after(1);
    assert_eq!(e.dispatch(), Err(Error::ReservationFailed));
    assert_eq!(e.free_pages(), 8);
    assert!(e.in_flight().is_none());
    let plan = dispatch(&mut e);
    assert_ne!(plan.items[0].blocks, plan.items[1].blocks);
    settle(&mut e);
    assert_eq!((e.free_pages(), e.committed_pages()), (8, 0));
}

#[test]
fn rejected_dispatch_preserves_confirmed_pages_and_sample_script() {
    let mut cfg = config();
    cfg.token_budget = 2;
    let mut e = engine(cfg);
    let a = e.submit(spec(&[4, 5, 6, 7, 8], 2), vec![41, 42]).unwrap();
    let first = dispatch(&mut e);
    settle(&mut e);
    assert_eq!(a.pop_token(), None);
    e.reject_next_dispatch();
    assert_eq!(e.dispatch(), Err(Error::DispatchRejected));
    assert_eq!(e.free_pages(), 7);
    let retry = dispatch(&mut e);
    assert_eq!(retry.items[0].positions, 2..4);
    assert_eq!(retry.items[0].blocks[0], first.items[0].blocks[0]);
    settle(&mut e);
    e.reject_next_dispatch();
    assert_eq!(e.dispatch(), Err(Error::DispatchRejected));
    let last = dispatch(&mut e);
    assert_eq!(last.items[0].positions, 4..5);
    settle(&mut e);
    assert_eq!(dispatch(&mut e).items[0].inputs, [41]);
    settle(&mut e);
    assert_eq!(tokens(&a), [41, 42]);
}

#[test]
fn stale_completion_during_next_batch_has_no_effect() {
    let mut e = engine(config());
    let a = e.submit(spec(&[1], 2), vec![4, 5]).unwrap();
    dispatch(&mut e);
    let old = settle(&mut e);
    let next = dispatch(&mut e);
    assert_eq!(e.complete(old), Ok(false));
    assert_eq!(e.in_flight(), Some(&next));
    settle(&mut e);
    assert_eq!(tokens(&a), [4, 5]);
}

#[test]
fn uncertain_batch_keeps_all_pins_until_sync_then_resumes() {
    let mut e = engine(config());
    let a = e.submit(spec(&[1], 2), vec![1]).unwrap();
    let b = e.submit(spec(&[2], 2), vec![2]).unwrap();
    let plan = dispatch(&mut e);
    let done = e.completion().unwrap();
    e.report_unknown(plan.id);
    a.cancel();
    assert_eq!(e.dispatch(), Err(Error::SynchronizationRequired));
    assert_eq!(e.free_pages(), 6);
    assert_eq!(e.complete(done), Err(Error::SynchronizationRequired));
    let c = e.submit(spec(&[3], 1), vec![3]).unwrap();
    e.synchronize();
    assert_eq!(a.terminal(), Some(Terminal::Cancelled));
    assert_eq!(b.terminal(), Some(Terminal::BackendFailure));
    assert_eq!((e.free_pages(), e.committed_pages()), (8, 0));
    dispatch(&mut e);
    settle(&mut e);
    assert_eq!(tokens(&c), [3]);
}

#[test]
fn malformed_result_never_partially_commits() {
    let mut e = engine(config());
    let a = e.submit(spec(&[1], 1), vec![5]).unwrap();
    dispatch(&mut e);
    let mut bad = e.completion().unwrap();
    bad.samples.clear();
    assert_eq!(e.complete(bad), Err(Error::InvalidCompletion));
    assert_eq!(a.pop_token(), None);
    e.synchronize();
    assert_eq!(a.terminal(), Some(Terminal::BackendFailure));
    assert_eq!(e.free_pages(), 8);
}

#[test]
fn slow_consumer_isolated_and_terminal_status_out_of_band() {
    let mut cfg = config();
    cfg.output_capacity = 1;
    let mut e = engine(cfg);
    let slow = e.submit(spec(&[1], 2), vec![4, 5]).unwrap();
    let fast = e.submit(spec(&[2], 2), vec![6, 7]).unwrap();
    dispatch(&mut e);
    settle(&mut e);
    assert_eq!(fast.pop_token(), Some(6));
    dispatch(&mut e);
    settle(&mut e);
    assert_eq!(fast.pop_token(), Some(7));
    assert_eq!(fast.terminal(), Some(Terminal::Length));
    assert_eq!(slow.terminal(), Some(Terminal::SlowConsumer));
    assert_eq!(tokens(&slow), [4]);
    assert_eq!(e.free_pages(), 8);
}
