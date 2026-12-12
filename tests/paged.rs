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
