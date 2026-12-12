use rust_llm_engine::*;

fn config() -> EngineConfig {
    EngineConfig {
        context_limit: 32,
        token_budget: 6,
        running_limit: 2,
        waiting_limit: 8,
        output_capacity: 8,
        page_size: 2,
        page_count: 7,
    }
}
fn submit(e: &mut EngineCore, prompt: &[u32], script: &[u32]) -> RequestHandle {
    e.submit(
        RequestSpec {
            prompt: prompt.to_vec(),
            max_new_tokens: script.len(),
        },
        script.to_vec(),
    )
    .unwrap()
}
fn settle(e: &mut EngineCore) {
    e.complete(e.completion().unwrap()).unwrap();
    let m = e.metrics();
    assert_eq!(m.free_pages + m.cache_only_pages + m.active_pages, 7);
}
#[test]
fn shared_prefix_survives_inflight_cancellation_then_evicts_under_pressure() {
    let mut e = EngineCore::new(config(), SimBackend::new(0))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    let a = submit(&mut e, &[1, 2, 3, 4], &[11, 12, 13, 14]);
    let b = submit(&mut e, &[7, 8], &[21]);
    let c = submit(&mut e, &[1, 2, 3, 4], &[11, 12]);
    e.dispatch().unwrap();
    settle(&mut e);
    assert_eq!(b.terminal(), Some(Terminal::Length));
    e.dispatch().unwrap();
    let plan = e.in_flight().unwrap();
    assert_eq!(plan.items[0].request, a.id);
    assert_eq!(plan.items[1].request, c.id);
    assert_eq!(plan.items[1].positions, 2..4);
    assert_eq!(plan.items[0].blocks[0], plan.items[1].blocks[0]);
    assert_ne!(plan.items[0].blocks[1], plan.items[1].blocks[1]);
    let held = e.free_pages();
    c.cancel();
    e.apply_cancellations();
    assert_eq!(e.free_pages(), held);
    settle(&mut e);
    assert_eq!(e.free_pages(), held + 1);
    assert_eq!(c.terminal(), Some(Terminal::Cancelled));
    assert_eq!(c.pop_token(), None);
    while a.terminal().is_none() {
        e.dispatch().unwrap();
        settle(&mut e);
    }
    assert_eq!(
        std::iter::from_fn(|| a.pop_token()).collect::<Vec<_>>(),
        [11, 12, 13, 14]
    );
    let d = submit(&mut e, &[30; 12], &[31]);
    while d.terminal().is_none() {
        e.dispatch().unwrap();
        settle(&mut e);
    }
    assert!(e.metrics().evictions > 0);
    assert_eq!(e.metrics().prefix_hit_tokens, 2);
    assert_eq!(e.metrics().active_pages, 0);
    assert_eq!(e.committed_pages(), 0);
}

#[test]
fn simultaneous_misses_keep_one_canonical_entry_and_rollback_preserves_hit() {
    let mut e = EngineCore::new(config(), SimBackend::new(0))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    for _ in 0..2 {
        submit(&mut e, &[4, 5, 6], &[7]);
    }
    e.dispatch().unwrap();
    settle(&mut e);
    assert_eq!(e.metrics().cache_only_pages, 1);
    let warm = submit(&mut e, &[4, 5, 8], &[7]);
    e.fail_reservation_after(0);
    assert_eq!(e.dispatch(), Err(Error::ReservationFailed));
    assert_eq!(e.metrics().active_pages, 1);
    e.dispatch().unwrap();
    assert_eq!(e.in_flight().unwrap().items[0].positions, 2..3);
    settle(&mut e);
    assert_eq!(warm.pop_token(), Some(7));
    assert_eq!(e.metrics().cache_only_pages, 1);
    assert_eq!(e.metrics().computed_prefill_tokens, 7);
}

#[test]
fn uncertain_batch_cannot_publish_pages() {
    let mut e = EngineCore::new(config(), SimBackend::new(0))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    let a = submit(&mut e, &[1, 2, 3], &[4]);
    let id = e.dispatch().unwrap().unwrap();
    e.report_unknown(id);
    e.synchronize();
    assert_eq!(a.terminal(), Some(Terminal::BackendFailure));
    assert_eq!(e.free_pages(), 7);
    submit(&mut e, &[1, 2, 3], &[4]);
    e.dispatch().unwrap();
    assert_eq!(e.in_flight().unwrap().items[0].positions, 0..3);
}
