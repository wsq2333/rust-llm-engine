#![cfg(feature = "model")]
use anyhow::{Result, anyhow, ensure};
use candle_core::Device;
use rust_llm_engine::{
    EngineCore, Error, RequestSpec, Terminal,
    model::{ContiguousBackend, tokenizer},
};
use std::{env, path::PathBuf, time::Instant};

/// Uses the local pinned snapshot. Set MODEL_DIR and run with --ignored.
#[test]
#[ignore = "requires the pinned model assets"]
fn contiguous_matches_reference() -> Result<()> {
    let dir = PathBuf::from(env::var("MODEL_DIR")?);
    let tokenizer = tokenizer(&dir)?;
    let device = if cfg!(feature = "metal") {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };
    let model = ContiguousBackend::load(&dir, device)?;
    let mut cfg = model.config();
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/smollm2-135m.json"))?;
    let cases = cases.as_array().unwrap();
    // The longest fixture exercises exact context fit.
    let longest = cases
        .iter()
        .map(|c| c["inputs"].as_array().unwrap().len())
        .max()
        .unwrap();
    cfg.context_limit = longest + 8;
    let mut engine = EngineCore::new(cfg, model)?;
    assert_eq!(
        engine
            .enqueue(RequestSpec {
                prompt: vec![1; longest + 1],
                max_new_tokens: 8
            })
            .unwrap_err(),
        Error::InvalidRequest
    );
    for case in cases.iter().take(1).chain(cases) {
        let prompt = case["prompt"].as_str().unwrap();
        let inputs = tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec();
        let expected_inputs: Vec<u32> = serde_json::from_value(case["inputs"].clone())?;
        let expected: Vec<u32> = serde_json::from_value(case["outputs"].clone())?;
        assert_eq!(inputs, expected_inputs);
        let start = Instant::now();
        let h = engine.enqueue(RequestSpec {
            prompt: inputs,
            max_new_tokens: 8,
        })?;
        let mut samples = Vec::new();
        let mut first = None;
        while h.terminal().is_none() {
            engine.dispatch()?;
            engine.complete(
                engine
                    .completion()
                    .ok_or_else(|| anyhow!("missing completion"))?,
            )?;
            while let Some(t) = h.pop_token() {
                first.get_or_insert_with(Instant::now);
                samples.push(t);
            }
        }
        assert_eq!(samples, expected, "{prompt}");
        let reason = if samples.last() == Some(&0) {
            Terminal::Eos
        } else {
            Terminal::Length
        };
        assert_eq!(h.terminal(), Some(reason));
        ensure!(engine.committed_pages() == 0, "leaked commitment");
        let first = first.unwrap();
        println!(
            "{prompt:?} output={samples:?} ttft_ms={:.2} decode_tok_s={:.2}",
            (first - start).as_secs_f64() * 1e3,
            (samples.len() - 1) as f64 / first.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
