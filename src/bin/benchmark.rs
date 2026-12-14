//! Measurement-only entry points. The mock HTTP endpoint binds loopback.
use anyhow::{Result, anyhow, ensure};
use rust_llm_engine::*;
use serde_json::json;
use std::{
    env,
    sync::Arc,
    time::{Duration, Instant},
};
use tokenizers::{
    Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::WhitespaceSplit,
};

/// Use a fixed, declared service delay so client isolation can be tested even
/// without weights. The mock never claims to measure model throughput.
#[derive(Default)]
struct Mock {
    result: Option<BatchCompletion>,
    large: std::collections::BTreeSet<RequestId>,
}

impl ModelBackend for Mock {
    fn supports_prefix_reuse(&self) -> bool {
        true
    }
    fn eos(&self) -> u32 {
        0
    }
    fn submit(&mut self, p: &BatchPlan) -> Result<(), Error> {
        std::thread::sleep(Duration::from_millis(1));
        let mut samples = std::collections::BTreeMap::new();
        for item in &p.items {
            if item.positions.start == 0 && item.inputs.first() == Some(&2) {
                self.large.insert(item.request);
            }
            if item.sample {
                samples.insert(
                    item.request,
                    if self.large.contains(&item.request) {
                        3
                    } else {
                        1
                    },
                );
            }
        }
        self.result = Some(BatchCompletion {
            batch: p.id,
            samples,
        });
        Ok(())
    }
    fn completion(&self) -> Option<BatchCompletion> {
        self.result.clone()
    }
    fn release(&mut self) {
        self.result = None
    }
    fn forget(&mut self, id: RequestId) {
        self.large.remove(&id);
    }
    fn synchronize_device(&self) -> Result<(), Error> {
        Ok(())
    }
}

fn tokenizer() -> Result<Tokenizer> {
    let vocab = [
        ("[EOS]".to_string(), 0),
        ("ok".to_string(), 1),
        ("stall".to_string(), 2),
        ("x".repeat(65536), 3),
    ]
    .into_iter()
    .chain((0..4096u32).map(|n| (format!("t{n}"), n + 4)))
    .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("[EOS]".into())
        .build()
        .map_err(|e| anyhow!("{e}"))?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    Ok(tokenizer)
}

fn config(running_limit: usize) -> EngineConfig {
    EngineConfig {
        context_limit: 2048,
        token_budget: 64,
        running_limit,
        waiting_limit: 32,
        output_capacity: 16,
        page_size: 8,
        page_count: 256,
    }
}

fn mock(limit: usize, cache: bool, observe: bool) -> Result<()> {
    let mut core = EngineCore::new(config(limit), Mock::default())?;
    if cache {
        core = core.with_prefix_cache()?;
    }
    if observe {
        core = core.with_observations();
    }
    let tok = Arc::new(tokenizer()?);
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
            http::serve(listener, core, tok, 32).await
        })
}

fn embedded<B: ModelBackend>(
    mut e: EngineCore<B>,
    input: Vec<u32>,
    cap: usize,
    iterations: usize,
    backend: &str,
    mut submit: impl FnMut(&mut EngineCore<B>, RequestSpec) -> Result<RequestHandle, Error>,
) -> Result<()> {
    ensure!(
        iterations > 0 && iterations <= 100000,
        "expected 1..100000 iterations"
    );
    let mut tokens = 0usize;
    let mut first_ns = Vec::new();
    let mut elapsed_ns = Vec::new();
    for iteration in 0..=iterations {
        let spec = RequestSpec {
            prompt: input.clone(),
            max_new_tokens: cap,
        };
        let started = Instant::now();
        let h = submit(&mut e, spec)?;
        let mut first = None;
        let mut count = 0;
        while h.terminal().is_none() {
            ensure!(e.dispatch()?.is_some(), "stalled backend");
            e.complete(e.completion().ok_or_else(|| anyhow!("missing result"))?)?;
            while h.pop_token().is_some() {
                first.get_or_insert_with(|| started.elapsed());
                count += 1;
            }
            e.drain_trace();
        }
        ensure!(
            matches!(h.terminal(), Some(Terminal::Length | Terminal::Eos)),
            "unexpected terminal"
        );
        if iteration > 0 {
            tokens += count;
            first_ns.push(first.unwrap().as_nanos());
            elapsed_ns.push(started.elapsed().as_nanos());
        }
    }
    println!(
        "{}",
        json!({"backend":backend,"warmups":1,"prompt_tokens":input.len(),"output_cap":cap,
        "iterations":iterations,"measured_tokens":tokens,"first_ns":first_ns,"elapsed_ns":elapsed_ns,
        "metrics_including_warmup":e.metrics()})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [mode, limit, cache, observe] if mode == "mock" => {
            mock(limit.parse()?, cache.parse()?, observe.parse()?)
        }
        [mode, n, cap, iters] if mode == "sim" || mode == "cpu" => {
            let n: usize = n.parse()?;
            ensure!((1..2048).contains(&n), "invalid input length");
            let input = vec![504; n];
            let cap = cap.parse()?;
            let iters = iters.parse()?;
            if mode == "sim" {
                // Reuse the scripted simulator and include submission in timing.
                ensure!(cap <= 2048, "invalid output length");
                let core = EngineCore::new(config(1), SimBackend::new(0))?.with_observations();
                return embedded(core, input, cap, iters, "sim", |e, s| {
                    e.submit(s, vec![1; cap])
                });
            }
            #[cfg(feature = "model")]
            {
                let dir = std::path::PathBuf::from(env::var("MODEL_DIR")?);
                let b = model::ContiguousBackend::load(&dir, candle_core::Device::Cpu)?;
                let core = EngineCore::new(b.config(), b)?.with_observations();
                embedded(
                    core,
                    input,
                    cap,
                    iters,
                    "contiguous-cpu",
                    EngineCore::enqueue,
                )
            }
            #[cfg(not(feature = "model"))]
            anyhow::bail!("CPU mode requires the model feature")
        }
        _ => anyhow::bail!(
            "benchmark mock RUNNING CACHE OBSERVE | benchmark sim|cpu INPUT_TOKENS OUTPUT_CAP ITERATIONS"
        ),
    }
}
