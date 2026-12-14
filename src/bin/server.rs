//! Single-process Metal server.
use anyhow::{Result, ensure};
use candle_core::Device;
use rust_llm_engine::{EngineConfig, EngineCore, http, model::tokenizer, paged::PagedBackend};
use std::{env, path::PathBuf, sync::Arc};

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        (1..=2).contains(&args.len()),
        "usage: server SNAPSHOT_DIR [LISTEN_ADDR]"
    );
    let dir = PathBuf::from(&args[0]);
    let tok = Arc::new(tokenizer(&dir)?);
    let config = EngineConfig {
        context_limit: 2048,
        token_budget: 64,
        running_limit: 8,
        waiting_limit: 32,
        output_capacity: 16,
        page_size: 8,
        page_count: 256,
    };
    let device = Device::new_metal(0)?;
    let backend = PagedBackend::load(&dir, device, config.page_size, config.page_count)?;
    let budget = config.waiting_limit;
    let core = EngineCore::new(config, backend)?.with_prefix_cache()?;
    let listener =
        tokio::net::TcpListener::bind(args.get(1).map_or("127.0.0.1:8080", String::as_str)).await?;
    http::serve(listener, core, tok, budget).await
}
