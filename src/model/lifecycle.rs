//! Check the backend's private cache as well as the engine's logical ownership.
use super::*;
use crate::{EngineCore, RequestSpec, Terminal};

pub(super) fn assert_drained(engine: &EngineCore<ContiguousBackend>) {
    let stats = engine.metrics();
    assert_eq!(stats.accepted, stats.terminated);
    assert_eq!(
        (stats.running, stats.waiting, stats.active_pages),
        (0, 0, 0)
    );
    assert_eq!((stats.committed_pages, stats.batch_pins), (0, 0));
    assert!(!stats.in_flight);
    assert!(engine.backend().cache.is_none());
    assert!(engine.backend().last_logits.is_none());
    assert!(engine.completion().is_none());
}

fn smoke(device: Device) -> Result<()> {
    let dir = std::env::var("MODEL_DIR")?;
    let backend = ContiguousBackend::load(Path::new(&dir), device.clone())?;
    let mut engine = EngineCore::new(backend.config(), backend)?;
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/smollm2-135m.json"))?;

    // Cancel after submission but before publication, then reuse the same
    // engine for an unrelated prompt. This does not simulate a GPU reset.
    let cancelled = engine.enqueue(RequestSpec {
        prompt: serde_json::from_value(cases[1]["inputs"].clone())?,
        max_new_tokens: 8,
    })?;
    engine.dispatch()?;
    let result = engine.completion().unwrap();
    cancelled.cancel();
    assert!(engine.complete(result)?);
    assert_eq!(cancelled.terminal(), Some(Terminal::Cancelled));
    assert_eq!(cancelled.pop_token(), None);
    assert_drained(&engine);

    let request = engine.enqueue(RequestSpec {
        prompt: serde_json::from_value(cases[0]["inputs"].clone())?,
        max_new_tokens: 8,
    })?;
    let expected: Vec<u32> = serde_json::from_value(cases[0]["outputs"].clone())?;
    assert_eq!(expected.len(), 8);
    for token in expected {
        engine.dispatch()?;
        let backend = engine.backend();
        assert_eq!(backend.cache.as_ref().unwrap().0, request.id);
        assert!(
            backend
                .last_logits
                .as_ref()
                .unwrap()
                .device()
                .same_device(&device)
        );
        assert!(engine.complete(engine.completion().unwrap())?);
        assert_eq!(request.pop_token(), Some(token));
    }
    assert_eq!(request.terminal(), Some(Terminal::Length));
    assert_drained(&engine);
    Ok(())
}

#[test]
#[ignore = "requires pinned assets in MODEL_DIR"]
fn cpu_lifecycle() -> Result<()> {
    smoke(Device::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and pinned assets in MODEL_DIR"]
fn cuda_lifecycle() -> Result<()> {
    smoke(crate::device::DeviceSpec::Cuda(0).resolve()?)?;
    println!("M6_LIFECYCLE cuda:0");
    Ok(())
}
