#![cfg(feature = "model")]
use anyhow::{Result, anyhow, ensure};
#[path = "support/evidence.rs"]
mod evidence;
use rust_llm_engine::{
    EngineCore, Error, RequestSpec, Terminal,
    device::DeviceSpec,
    model::{ContiguousBackend, SNAPSHOT, tokenizer},
};
use std::{env, path::PathBuf, time::Instant};

#[cfg(not(feature = "metal"))]
#[test]
#[ignore = "requires the pinned model assets"]
fn contiguous_cpu_matches_reference() -> Result<()> {
    check_reference(DeviceSpec::Cpu)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires Metal and the pinned model assets"]
fn contiguous_metal_matches_reference() -> Result<()> {
    check_reference(DeviceSpec::Metal(0))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and the pinned model assets"]
fn contiguous_cuda_matches_reference() -> Result<()> {
    check_reference(DeviceSpec::Cuda(0))
}

fn check_reference(spec: DeviceSpec) -> Result<()> {
    let dir = PathBuf::from(env::var("MODEL_DIR")?);
    let tokenizer = tokenizer(&dir)?;
    let model = ContiguousBackend::load(&dir, spec.resolve()?)?;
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
    let mut matched = 0;
    // Exercise a repeated prompt without inflating the corpus count.
    for (index, case) in cases.iter().take(1).chain(cases).enumerate() {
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
                assert_eq!(
                    Some(&t),
                    expected.get(samples.len()),
                    "{spec} case {index} position {}",
                    expected_inputs.len() + samples.len() - 1
                );
                samples.push(t);
            }
        }
        assert_eq!(samples, expected, "{spec} case {index}");
        let reason = if samples.last() == Some(&0) {
            Terminal::Eos
        } else {
            Terminal::Length
        };
        assert_eq!(h.terminal(), Some(reason));
        let m = engine.metrics();
        ensure!(
            m.accepted == m.terminated
                && !m.in_flight
                && m.active_pages == 0
                && m.batch_pins == 0
                && m.committed_pages == 0,
            "incomplete request cleanup"
        );
        if index > 0 {
            matched += samples.len();
        }
        let first = first.unwrap();
        println!(
            "case={index} output={samples:?} ttft_ms={:.2} decode_tok_s={:.2}",
            (first - start).as_secs_f64() * 1e3,
            (samples.len() - 1) as f64 / first.elapsed().as_secs_f64()
        );
    }
    assert_eq!((cases.len(), matched), (4, 30));
    evidence::emit(
        "prompts",
        &spec.to_string(),
        SNAPSHOT,
        cases.len(),
        matched,
        0,
    );
    Ok(())
}
