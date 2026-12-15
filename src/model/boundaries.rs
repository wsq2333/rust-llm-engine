use super::*;
use crate::{EngineCore, RequestSpec, Terminal, device::DeviceSpec};
use serde::Deserialize;

#[path = "../../tests/support/evidence.rs"]
mod evidence;

#[derive(Deserialize)]
struct Reference {
    pattern: Vec<u32>,
    atol: f32,
    rtol: f32,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    length: usize,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    ids: [u32; 5],
    scores: [f32; 5],
}

#[test]
#[ignore = "requires the pinned CPU snapshot in MODEL_DIR"]
fn cpu_boundary_logits() -> Result<()> {
    check_boundaries(DeviceSpec::Cpu)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and pinned assets in MODEL_DIR"]
fn cuda_boundary_logits() -> Result<()> {
    check_boundaries(DeviceSpec::Cuda(0))
}

fn check_boundaries(spec: DeviceSpec) -> Result<()> {
    let reference: Reference =
        serde_json::from_str(include_str!("../../tests/fixtures/boundaries.json"))?;
    assert_eq!((reference.atol, reference.rtol), (7.0 / 32768.0, 1e-5));
    let lengths: Vec<_> = reference.cases.iter().map(|c| c.length).collect();
    assert_eq!(lengths, [1, 7, 8, 9, 63, 64, 65, 512, 1024, 2047]);
    let device = spec.resolve()?;
    let backend = ContiguousBackend::load(Path::new(&std::env::var("MODEL_DIR")?), device.clone())?;
    let mut config = backend.config();
    config.context_limit = 2048;
    let mut engine = EngineCore::new(config, backend)?;
    assert_eq!(
        engine
            .enqueue(RequestSpec {
                prompt: vec![1; 2047],
                max_new_tokens: 2
            })
            .unwrap_err(),
        Error::InvalidRequest
    );
    lifecycle::assert_drained(&engine);
    let mut tokens = 0;
    let mut scores = 0;
    for case in reference.cases {
        let request = engine.enqueue(RequestSpec {
            prompt: reference
                .pattern
                .iter()
                .copied()
                .cycle()
                .take(case.length)
                .collect(),
            max_new_tokens: (2048 - case.length).min(3),
        })?;
        for (i, step) in case.steps.iter().enumerate() {
            engine.dispatch()?;
            let tensor = engine.backend().last_logits.as_ref().unwrap();
            assert!(tensor.device().same_device(&device));
            assert_eq!(tensor.dtype(), DType::F32);
            let logits = tensor.flatten_all()?.to_vec1::<f32>()?;
            let actual = step.ids.map(|id| logits[id as usize]);
            let plan = engine.in_flight().unwrap();
            let token = engine.completion().unwrap().samples[&request.id];
            let close = actual.iter().zip(step.scores).all(|(a, b)| {
                a.is_finite() && (a - b).abs() <= reference.atol + reference.rtol * b.abs()
            });
            if token != step.ids[0] || !close {
                let errors: Vec<_> = actual
                    .iter()
                    .zip(step.scores)
                    .map(|(a, b)| (a - b).abs())
                    .collect();
                anyhow::bail!(
                    "{spec} length {} position {} batch {:?} rows {:?} expected {:?} scores {:?} margin {} actual token {} scores {:?} absolute errors {:?}",
                    case.length,
                    case.length + i - 1,
                    plan.id,
                    plan.items[0].positions,
                    step.ids,
                    step.scores,
                    step.scores[0] - step.scores[1],
                    token,
                    actual,
                    errors
                );
            }
            assert!(engine.complete(engine.completion().unwrap())?);
            assert_eq!(request.pop_token(), Some(step.ids[0]));
            tokens += 1;
            scores += actual.len();
        }
        let end = if case.steps.last().unwrap().ids[0] == 0 {
            Terminal::Eos
        } else {
            Terminal::Length
        };
        assert_eq!(request.terminal(), Some(end));
        lifecycle::assert_drained(&engine);
        engine.drain_trace();
    }
    assert_eq!((tokens, scores), (28, 140));
    evidence::emit(
        "boundaries",
        &spec.to_string(),
        SNAPSHOT,
        lengths.len(),
        tokens,
        scores,
    );
    Ok(())
}
