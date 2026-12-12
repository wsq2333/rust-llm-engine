#![cfg(all(feature = "metal", target_os = "macos"))]

use anyhow::{Result, anyhow};
use candle_core::Device;
use rust_llm_engine::{paged::PagedBackend, *};
use std::{env, path::PathBuf};

#[test]
#[ignore = "requires Metal and MODEL_DIR"]
fn mixed_paged_matches_reference() -> Result<()> {
    let dir = PathBuf::from(env::var("MODEL_DIR")?);
    let device = Device::new_metal(0)?;
    let model = PagedBackend::load(&dir, device.clone(), 2, 32)?;
    let cfg = EngineConfig {
        context_limit: 64,
        token_budget: 4,
        running_limit: 2,
        waiting_limit: 8,
        output_capacity: 16,
        page_size: 2,
        page_count: 32,
    };
    let mut core = EngineCore::new(cfg, model)?;
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/smollm2-135m.json"))?;
    let mut requests = Vec::new();
    for i in [2usize, 1, 3, 0] {
        let r = core.enqueue(RequestSpec {
            prompt: serde_json::from_value(cases[i]["inputs"].clone())?,
            max_new_tokens: 8,
        })?;
        requests.push((
            r,
            serde_json::from_value::<Vec<u32>>(cases[i]["outputs"].clone())?,
        ));
    }
    let mut batch = 0;
    let mut mixed = false;
    let mut segmented = false;
    while requests.iter().any(|(r, _)| r.terminal().is_none()) {
        batch += 1;
        let capture = env::var_os("METAL_TRACE_PATH").filter(|_| batch == 2);
        if let Some(path) = &capture {
            device.as_metal_device()?.capture(PathBuf::from(path))?;
        }
        core.dispatch()?;
        if capture.is_some() {
            metal::CaptureManager::shared().stop_capture();
        }
        let plan = core.in_flight().unwrap();
        if batch == 2 {
            assert_eq!(plan.items.len(), 2);
            println!(
                "mixed GPU batch {:?}",
                plan.items
                    .iter()
                    .map(|i| (i.request, i.phase, i.positions.clone(), &i.blocks))
                    .collect::<Vec<_>>()
            );
        }
        mixed |= plan.items.iter().any(|i| i.phase == Phase::Decode)
            && plan.items.iter().any(|i| i.phase == Phase::Prefill);
        segmented |= plan
            .items
            .iter()
            .any(|i| i.blocks.windows(2).any(|w| w[1].0 != w[0].0 + 1));
        core.complete(
            core.completion()
                .ok_or_else(|| anyhow!("missing completion"))?,
        )?;
    }
    assert!(mixed && segmented);
    for (r, expected) in requests {
        assert_eq!(
            std::iter::from_fn(|| r.pop_token()).collect::<Vec<_>>(),
            expected
        );
    }
    assert_eq!((core.free_pages(), core.committed_pages()), (32, 0));
    Ok(())
}

#[test]
#[ignore = "requires Metal and MODEL_DIR"]
fn shared_gpu_pages_survive_cancellation_and_eviction() -> Result<()> {
    let dir = PathBuf::from(env::var("MODEL_DIR")?);
    let model = PagedBackend::load(&dir, Device::new_metal(0)?, 2, 9)?;
    let cfg = EngineConfig {
        context_limit: 32,
        token_budget: 8,
        running_limit: 2,
        waiting_limit: 4,
        output_capacity: 8,
        page_size: 2,
        page_count: 9,
    };
    let mut core = EngineCore::new(cfg, model)?.with_prefix_cache()?;
    let seed = core.enqueue(RequestSpec {
        prompt: vec![30; 16],
        max_new_tokens: 1,
    })?;
    while seed.terminal().is_none() {
        core.dispatch()?;
        core.complete(core.completion().unwrap())?;
    }
    assert_eq!(core.metrics().cache_only_pages, 8);
    let prompt = vec![504, 3575, 282, 4649, 314];
    let a = core.enqueue(RequestSpec {
        prompt: prompt.clone(),
        max_new_tokens: 4,
    })?;
    let b = core.enqueue(RequestSpec {
        prompt: vec![6403, 1980],
        max_new_tokens: 1,
    })?;
    let c = core.enqueue(RequestSpec {
        prompt,
        max_new_tokens: 2,
    })?;
    core.dispatch()?;
    core.complete(core.completion().unwrap())?;
    assert!(b.terminal().is_some());
    let old_evictions = core.metrics().evictions;
    core.dispatch()?;
    let batch = core.in_flight().unwrap();
    assert_eq!(batch.items[1].request, c.id);
    assert_eq!(batch.items[1].positions, 4..5);
    assert_eq!(batch.items[0].blocks[..2], batch.items[1].blocks[..2]);
    assert!(old_evictions < core.metrics().evictions);
    let held = core.free_pages();
    c.cancel();
    core.apply_cancellations();
    assert_eq!(core.free_pages(), held);
    core.complete(core.completion().unwrap())?;
    assert_eq!(core.free_pages(), held + 1);
    while a.terminal().is_none() {
        core.dispatch()?;
        core.complete(core.completion().unwrap())?;
    }
    assert_eq!(
        std::iter::from_fn(|| a.pop_token()).collect::<Vec<_>>(),
        [260, 3575, 282, 260]
    );
    assert_eq!(c.pop_token(), None);
    assert_eq!(c.terminal(), Some(Terminal::Cancelled));
    assert_eq!(core.metrics().active_pages, 0);
    assert_eq!(core.committed_pages(), 0);
    Ok(())
}

#[test]
#[ignore = "requires Metal and MODEL_DIR"]
fn disconnect_while_metal_is_waiting() -> Result<()> {
    use std::time::{Duration, Instant};
    let dir = PathBuf::from(env::var("MODEL_DIR")?);
    let device = Device::new_metal(0)?;
    let model = PagedBackend::load(&dir, device.clone(), 2, 6)?;
    let cfg = EngineConfig {
        context_limit: 12,
        token_budget: 8,
        running_limit: 2,
        waiting_limit: 2,
        output_capacity: 4,
        page_size: 2,
        page_count: 6,
    };
    let mut core = EngineCore::new(cfg, model)?.with_prefix_cache()?;
    let peer = core.enqueue(RequestSpec {
        prompt: vec![504, 3575, 282, 4649, 314],
        max_new_tokens: 2,
    })?;
    let victim = core.enqueue(RequestSpec {
        prompt: vec![20, 21, 22],
        max_new_tokens: 1,
    })?;

    // This event is encoded in the first command buffer of the actual batch.
    // Value 1 proves that it was submitted. Only the cancelling thread signals 2.
    let metal = device.as_metal_device()?;
    let event = metal.new_shared_event();
    let buffer = metal.command_buffer()?;
    buffer.encode_signal_event(&event, 1);
    buffer.encode_wait_for_event(&event, 2);
    let cancel = victim.clone();
    struct ReleaseGate(metal::SharedEvent);
    impl Drop for ReleaseGate {
        fn drop(&mut self) {
            self.0.set_signaled_value(2);
        }
    }
    let controller = std::thread::spawn(move || {
        let gate = ReleaseGate(event);
        let event = &gate.0;
        let deadline = Instant::now() + Duration::from_secs(5);
        while event.signaled_value() < 1 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_micros(100));
        }
        let submitted = event.signaled_value() == 1;
        if submitted {
            cancel.cancel();
        }
        submitted
    });
    let dispatched = core.dispatch();
    assert!(controller.join().unwrap(), "GPU did not reach the gate");
    dispatched?;
    core.complete(core.completion().unwrap())?;
    assert_eq!(
        victim.next_event(),
        Some(OutputEvent::End(Terminal::Cancelled))
    );
    assert_eq!(core.metrics().active_pages, 3);
    while peer.terminal().is_none() {
        core.dispatch()?;
        core.complete(core.completion().unwrap())?;
    }
    assert_eq!(
        std::iter::from_fn(|| peer.pop_token()).collect::<Vec<_>>(),
        [260, 3575]
    );
    assert_eq!(
        (core.metrics().active_pages, core.committed_pages()),
        (0, 0)
    );

    // A request spanning the whole pool exercises reuse of the cancelled pages.
    let next = core.enqueue(RequestSpec {
        prompt: vec![32; 11],
        max_new_tokens: 1,
    })?;
    while next.terminal().is_none() {
        core.dispatch()?;
        core.complete(core.completion().unwrap())?;
    }
    assert_eq!(next.terminal(), Some(Terminal::Length));
    assert_eq!(
        (core.metrics().active_pages, core.committed_pages()),
        (0, 0)
    );
    Ok(())
}
