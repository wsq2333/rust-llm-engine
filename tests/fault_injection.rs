//! Logical gates make cancellation races reproducible without a GPU.
use rust_llm_engine::*;
use std::{sync::mpsc, time::Duration};

struct Held {
    started: mpsc::Sender<()>,
    release_gate: mpsc::Receiver<()>,
    result: Option<BatchCompletion>,
}
impl ModelBackend for Held {
    fn supports_prefix_reuse(&self) -> bool {
        true
    }
    fn eos(&self) -> u32 {
        0
    }
    fn submit(&mut self, plan: &BatchPlan) -> Result<(), Error> {
        self.started.send(()).unwrap();
        self.release_gate
            .recv_timeout(Duration::from_secs(3))
            .expect("submission gate");
        self.result = Some(BatchCompletion {
            batch: plan.id,
            samples: plan
                .items
                .iter()
                .filter(|i| i.sample)
                .map(|i| (i.request, 42))
                .collect(),
        });
        Ok(())
    }
    fn completion(&self) -> Option<BatchCompletion> {
        self.result.clone()
    }
    fn release(&mut self) {
        self.result = None;
    }
    fn forget(&mut self, _: RequestId) {}
    fn synchronize_device(&self) -> Result<(), Error> {
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Timing {
    Waiting,
    Submitted,
    BeforePublish,
}

#[test]
fn cancellation_boundaries_preserve_the_peer_and_exclude_cancelled_pages() {
    for timing in [Timing::Waiting, Timing::Submitted, Timing::BeforePublish] {
        let (started, seen) = mpsc::channel();
        let (release, release_gate) = mpsc::channel();
        let backend = Held {
            started,
            release_gate,
            result: None,
        };
        let cfg = EngineConfig {
            context_limit: 16,
            page_size: 2,
            page_count: 6,
            token_budget: 8,
            running_limit: 2,
            waiting_limit: 2,
            output_capacity: 1,
        };
        let mut e = EngineCore::new(cfg, backend)
            .unwrap()
            .with_prefix_cache()
            .unwrap();
        let submit = |id| RequestSpec {
            prompt: vec![id; 4],
            max_new_tokens: 1,
        };
        let victim = e.enqueue(submit(1)).unwrap();
        let peer = e.enqueue(submit(2)).unwrap();
        if matches!(timing, Timing::Waiting) {
            victim.cancel();
        }
        let h = victim.clone();
        let controller = std::thread::spawn(move || {
            seen.recv_timeout(Duration::from_secs(3)).unwrap();
            if matches!(timing, Timing::Submitted) {
                h.cancel();
            }
            release.send(()).unwrap();
        });
        e.dispatch().unwrap();
        controller.join().unwrap();
        let result = e.completion().unwrap();
        if matches!(timing, Timing::BeforePublish) {
            victim.cancel();
        }
        e.complete(result.clone()).unwrap();
        assert!(!e.complete(result).unwrap());
        assert_eq!(
            victim.next_event(),
            Some(OutputEvent::End(Terminal::Cancelled))
        );
        assert_eq!(peer.pop_token(), Some(42));
        assert_eq!(peer.terminal(), Some(Terminal::Length));
        let m = e.metrics();
        assert_eq!(
            (
                m.cancellations,
                m.cache_only_pages,
                m.committed_pages,
                m.active_pages
            ),
            (1, 2, 0, 0)
        );
    }
}

#[test]
fn wrong_sample_recipient_invalidates_the_entire_batch() {
    let cfg = EngineConfig {
        context_limit: 16,
        page_size: 2,
        page_count: 6,
        token_budget: 8,
        running_limit: 2,
        waiting_limit: 2,
        output_capacity: 1,
    };
    let mut e = EngineCore::new(cfg, SimBackend::new(0))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    let handles = [1, 2].map(|id| {
        e.submit(
            RequestSpec {
                prompt: vec![id; 4],
                max_new_tokens: 1,
            },
            vec![8],
        )
        .unwrap()
    });
    e.dispatch().unwrap();
    let mut c = e.completion().unwrap();
    c.samples.remove(&handles[0].id);
    c.samples.insert(RequestId(99), 9);
    assert_eq!(e.complete(c), Err(Error::InvalidCompletion));
    assert_eq!(e.metrics().active_pages, 4);
    assert_eq!(e.dispatch(), Err(Error::SynchronizationRequired));
    e.synchronize();
    for h in handles {
        assert_eq!(
            h.next_event(),
            Some(OutputEvent::End(Terminal::BackendFailure))
        );
    }
    assert_eq!(e.free_pages(), 6);
    assert_eq!(e.metrics().computed_prefill_tokens, 0);
}
