use anyhow::{Result, anyhow, ensure};
use rust_llm_engine::{
    EngineCore, RequestSpec,
    device::DeviceSpec,
    model::{ContiguousBackend, tokenizer},
};
use std::{
    env,
    io::{self, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (spec, args) = match args.as_slice() {
        [flag, value, rest @ ..] if flag == "--device" => (value.parse::<DeviceSpec>()?, rest),
        args => (DeviceSpec::default_for_build()?, args),
    };
    ensure!(
        args.len() == 3,
        "usage: generate [--device cpu|cuda:N|metal:N] SNAPSHOT_DIR PROMPT MAX_NEW_TOKENS"
    );
    let device = spec.resolve()?;
    let dir = Path::new(&args[0]);
    let tokenizer = tokenizer(dir)?;
    let ids = tokenizer
        .encode(args[1].as_str(), false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let backend = ContiguousBackend::load(dir, device)?;
    eprintln!("model=SmolLM2-135M device={spec} dtype=f32 backend=contiguous");
    let mut core = EngineCore::new(backend.config(), backend)?;
    let started = Instant::now();
    let req = core.enqueue(RequestSpec {
        prompt: ids,
        max_new_tokens: args[2].parse()?,
    })?;
    let mut decoder = tokenizer.decode_stream(true);
    let mut count = 0;
    let mut first = None;
    while req.terminal().is_none() {
        if let Err(error) = core.dispatch() {
            // A failed submission may still own device work. Never retry the
            // prompt or publish a sample from an uncertain batch.
            core.try_synchronize()?;
            return Err(error.into());
        }
        core.complete(
            core.completion()
                .ok_or_else(|| anyhow!("missing completion"))?,
        )?;
        while let Some(id) = req.pop_token() {
            first.get_or_insert_with(Instant::now);
            count += 1;
            if let Some(text) = decoder.step(id).map_err(|e| anyhow!("{e}"))? {
                print!("{text}");
                io::stdout().flush()?;
            }
        }
        core.drain_trace();
    }
    println!();
    if let Some(first) = first {
        eprintln!(
            "terminal={:?} tokens={count} ttft_ms={:.2} decode_tokens_per_second={:.2}",
            req.terminal(),
            (first - started).as_secs_f64() * 1000.,
            (count - 1) as f64 / first.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
