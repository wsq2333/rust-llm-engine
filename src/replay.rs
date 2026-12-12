//! Reproduce the four-iteration acceptance scenario through the public engine API.
use crate::*;

pub fn abc() -> Result<String, Error> {
    let config = EngineConfig {
        context_limit: 16,
        token_budget: 3,
        running_limit: 2,
        waiting_limit: 3,
        output_capacity: 4,
        page_size: 2,
        page_count: 8,
    };
    let mut engine = EngineCore::new(config, SimBackend::new(0))?;
    for (prompt, limit, script) in [
        (vec![1], 4, vec![11, 12, 13, 14]),
        (vec![2], 2, vec![21, 22]),
    ] {
        engine.submit(
            RequestSpec {
                prompt,
                max_new_tokens: limit,
            },
            script,
        )?;
    }
    let c = engine.submit(
        RequestSpec {
            prompt: vec![3, 4, 5],
            max_new_tokens: 2,
        },
        vec![31, 32],
    )?;
    let mut lines = vec!["A=RequestId(1) B=RequestId(2) C=RequestId(3)".to_owned()];
    for round in 1..=4 {
        let record = |engine: &mut EngineCore, lines: &mut Vec<String>| {
            for event in engine.drain_trace() {
                lines.push(format!("iteration {round} {event:?}"));
            }
        };
        engine.dispatch()?;
        if round == 4 {
            c.cancel();
            engine.apply_cancellations();
            record(&mut engine, &mut lines);
            lines.push(format!(
                "iteration 4 after cancel: free_pages={}",
                engine.free_pages()
            ));
        }
        let result = engine.completion().ok_or(Error::InvalidCompletion)?;
        engine.complete(result)?;
        record(&mut engine, &mut lines);
    }
    lines.push(format!(
        "free_pages={} committed_pages={}",
        engine.free_pages(),
        engine.committed_pages()
    ));
    Ok(lines.join("\n"))
}
