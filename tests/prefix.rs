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

#[test]
fn failed_prefill_holds_pages_until_safe_and_never_publishes() {
    struct FailedPrefill(std::cell::Cell<bool>);
    impl ModelBackend for FailedPrefill {
        fn supports_prefix_reuse(&self) -> bool {
            true
        }
        fn eos(&self) -> u32 {
            0
        }
        fn submit(&mut self, plan: &BatchPlan) -> Result<(), Error> {
            assert!(!plan.items[0].sample);
            Err(Error::DeviceFailure("failed intermediate buffer".into()))
        }
        fn completion(&self) -> Option<BatchCompletion> {
            None
        }
        fn forget(&mut self, _: RequestId) {}
        fn release(&mut self) {}
        fn synchronize_device(&self) -> Result<(), Error> {
            if self.0.replace(true) {
                Ok(())
            } else {
                Err(Error::DeviceFailure("still pending".into()))
            }
        }
    }
    let mut e = EngineCore::new(config(), FailedPrefill(false.into()))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    let request = e
        .enqueue(RequestSpec {
            prompt: vec![1; 7],
            max_new_tokens: 1,
        })
        .unwrap();
    assert!(matches!(e.dispatch(), Err(Error::DeviceFailure(_))));
    assert!(e.try_synchronize().is_err());
    assert_eq!(e.dispatch(), Err(Error::SynchronizationRequired));
    assert_eq!(e.metrics().active_pages, 3);
    assert_eq!(request.next_event(), None);
    e.try_synchronize().unwrap();
    e.try_synchronize().unwrap();
    assert_eq!(
        request.next_event(),
        Some(OutputEvent::End(Terminal::BackendFailure))
    );
    assert_eq!(e.metrics().cache_only_pages, 0);
    assert_eq!(e.metrics().computed_prefill_tokens, 0);
    assert_eq!((e.free_pages(), e.committed_pages()), (7, 0));
}

#[test]
fn simultaneous_misses_publish_both_divergent_branches() {
    let mut cfg = config();
    cfg.token_budget = 10;
    let mut e = EngineCore::new(cfg, SimBackend::new(0))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    let a = [1, 2, 3, 4, 5];
    let b = [1, 2, 6, 7, 8];
    for prompt in [&a, &b] {
        submit(&mut e, prompt, &[9]);
    }
    e.dispatch().unwrap();
    let first = &e.in_flight().unwrap().items;
    assert_ne!(first[0].blocks[0], first[1].blocks[0]);
    settle(&mut e);
    assert_eq!(e.metrics().cache_only_pages, 3);
    for prompt in [&b, &b, &a] {
        submit(&mut e, prompt, &[10]);
        e.dispatch().unwrap();
        assert_eq!(e.in_flight().unwrap().items[0].positions, 4..5);
        settle(&mut e);
        assert_eq!(e.metrics().cache_only_pages, 3);
    }
}

#[test]
fn cache_only_parent_can_be_evicted_under_a_live_private_copy() {
    let mut cfg = config();
    cfg.token_budget = 10;
    let mut e = EngineCore::new(cfg, SimBackend::new(0))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    submit(&mut e, &[1, 2, 3, 4, 5], &[9]);
    let b = submit(&mut e, &[1, 2, 6, 7, 8], &[10, 11, 12]);
    e.dispatch().unwrap();
    let private = e.in_flight().unwrap().items[1].blocks.clone();
    settle(&mut e);
    assert_eq!(e.metrics().cache_only_pages, 2);
    let d = submit(&mut e, &[20, 21, 22, 23], &[13, 14]);
    e.dispatch().unwrap();
    settle(&mut e);
    // B and D need their final pages simultaneously. The canonical [1,2]
    // parent has no request reference, but its [6,7] child is still in use.
    e.dispatch().unwrap();
    assert_eq!(e.metrics().active_pages, 7);
    assert_eq!(
        &e.in_flight().unwrap().items[0].blocks[..3],
        private.as_slice()
    );
    d.cancel();
    e.apply_cancellations();
    assert_eq!(e.free_pages(), 0);
    settle(&mut e);
    assert_eq!(b.terminal(), Some(Terminal::Length));
    assert_eq!(d.terminal(), Some(Terminal::Cancelled));
    assert_eq!((e.metrics().active_pages, e.committed_pages()), (0, 0));
    assert_eq!(
        std::iter::from_fn(|| b.pop_token()).collect::<Vec<_>>(),
        [10, 11, 12]
    );
}
