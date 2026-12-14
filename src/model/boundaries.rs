use super::*;
use crate::{EngineCore, RequestSpec, Terminal};
use serde::Deserialize;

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
    let reference: Reference =
        serde_json::from_str(include_str!("../../tests/fixtures/boundaries.json"))?;
    let backend = ContiguousBackend::load(Path::new(&std::env::var("MODEL_DIR")?), Device::Cpu)?;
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
            let logits = engine
                .backend()
                .last_logits
                .as_ref()
                .unwrap()
                .flatten_all()?
                .to_vec1::<f32>()?;
            let actual = step.ids.map(|id| logits[id as usize]);
            let plan = engine.in_flight().unwrap();
            let token = engine.completion().unwrap().samples[&request.id];
            let close = actual.iter().zip(step.scores).all(|(a, b)| {
                a.is_finite() && (a - b).abs() <= reference.atol + reference.rtol * b.abs()
            });
            assert!(
                token == step.ids[0] && close,
                "length {} position {} batch {:?} rows {:?} expected {:?} scores {:?} margin {} actual token {} scores {:?}",
                case.length,
                case.length + i - 1,
                plan.id,
                plan.items[0].positions,
                step.ids,
                step.scores,
                step.scores[0] - step.scores[1],
                token,
                actual
            );
            engine.complete(engine.completion().unwrap())?;
            assert_eq!(request.pop_token(), Some(step.ids[0]));
        }
        let end = if case.steps.last().unwrap().ids[0] == 0 {
            Terminal::Eos
        } else {
            Terminal::Length
        };
        assert_eq!(request.terminal(), Some(end));
        assert_eq!(engine.committed_pages(), 0);
        engine.drain_trace();
    }
    Ok(())
}
