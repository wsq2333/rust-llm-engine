//! Local single-process HTTP adapter. The engine owns one dedicated driver thread.
use anyhow::{Context, Result, anyhow, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use candle_core::Device;
use rust_llm_engine::{model::tokenizer, paged::PagedBackend, *};
#[path = "server/intake.rs"]
mod intake;
use intake::{Command, Intake, Metrics};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    convert::Infallible,
    env,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread,
};
use tokenizers::Tokenizer;
use tokio::sync::{oneshot, watch};

#[derive(Deserialize)]
struct Generate {
    prompt: String,
    max_new_tokens: usize,
}

// Dropping the response body, or a reply whose client left before admission,
// cancels the same request handle consumed by EngineCore.
struct StreamRequest(RequestHandle);
impl Drop for StreamRequest {
    fn drop(&mut self) {
        self.0.cancel();
    }
}
#[derive(Clone)]
struct App {
    intake: Intake,
    tokenizer: Arc<Tokenizer>,
    progress: watch::Receiver<EngineMetrics>,
}

impl App {
    fn new(
        commands: mpsc::SyncSender<Command>,
        tokenizer: Arc<Tokenizer>,
        progress: watch::Receiver<EngineMetrics>,
    ) -> Result<Self> {
        let tok = tokenizer.clone();
        let intake = Intake::start(commands, move |prompt| {
            tok.encode(prompt, false)
                .map(|encoded| encoded.get_ids().to_vec())
                .map_err(|_| StatusCode::BAD_REQUEST)
        })?;
        Ok(Self {
            intake,
            tokenizer,
            progress,
        })
    }
}

#[derive(Serialize)]
struct ServerMetrics {
    #[serde(flatten)]
    engine: EngineMetrics,
    #[serde(flatten)]
    intake: intake::Timings,
}

fn accept<B: ModelBackend>(core: &mut EngineCore<B>, metrics: &Metrics, cmd: Command) {
    metrics.received(cmd.ready);
    if cmd.reply.is_closed() {
        return;
    }
    let result = core
        .enqueue(cmd.spec)
        .map(StreamRequest)
        .map_err(|e| match e {
            Error::Overloaded => StatusCode::TOO_MANY_REQUESTS,
            Error::InvalidRequest | Error::OverCapacity => StatusCode::BAD_REQUEST,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        });
    let _ = cmd.reply.send(result);
}

fn driver<B: ModelBackend>(
    mut core: EngineCore<B>,
    metrics: Metrics,
    rx: mpsc::Receiver<Command>,
    progress: watch::Sender<EngineMetrics>,
    command_budget: usize,
) -> Result<()> {
    loop {
        for cmd in rx.try_iter().take(command_budget) {
            accept(&mut core, &metrics, cmd);
        }
        match core.dispatch() {
            Ok(Some(_)) => {
                core.complete(core.completion().context("backend omitted a completion")?)?;
            }
            Ok(None) => {
                progress.send_replace(core.metrics());
                core.drain_trace();
                match rx.recv() {
                    Ok(cmd) => accept(&mut core, &metrics, cmd),
                    Err(_) => return Ok(()),
                }
                continue;
            }
            Err(Error::DeviceFailure(message)) => {
                eprintln!("GPU batch failed: {message}");
                core.try_synchronize()?;
            }
            Err(e) => return Err(e.into()),
        }
        core.drain_trace();
        progress.send_replace(core.metrics());
    }
}
async fn generate(
    State(app): State<App>,
    Json(input): Json<Generate>,
) -> Result<Response, StatusCode> {
    let (reply, rx) = oneshot::channel();
    app.intake.submit(input, reply)?;
    let request = rx.await.map_err(|_| StatusCode::SERVICE_UNAVAILABLE)??;
    let mut progress = app.progress;
    let stream = async_stream::stream! {
        let mut decoder=app.tokenizer.decode_stream(true);
        loop{
            // Hold the cancellation guard in the body until the stream ends or disconnects.
            match request.0.next_event(){
                Some(OutputEvent::Token(id))=>{
                    match decoder.step(id) {
                        Ok(text)=>yield Ok::<_,Infallible>(Event::default().event("token").data(json!({"id":id,"text":text.unwrap_or_default()}).to_string())),
                        Err(_)=>{yield Ok(end_event(Terminal::BackendFailure));break;}
                    }
                }
                Some(OutputEvent::End(reason))=>{yield Ok(end_event(reason));break;}
                None if progress.changed().await.is_err()=>{yield Ok(end_event(Terminal::BackendFailure));break;}
                None=>(),
            }
        }
        drop(request);
    };
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}
fn end_event(reason: Terminal) -> Event {
    Event::default()
        .event("end")
        .data(json!({"reason":format!("{reason:?}")}).to_string())
}
fn router(app: App) -> Router {
    Router::new()
        .route("/generate", post(generate))
        .route(
            "/metrics",
            get(async |State(app): State<App>| {
                Json(ServerMetrics {
                    engine: *app.progress.borrow(),
                    intake: app.intake.metrics.snapshot(),
                })
            }),
        )
        .layer(DefaultBodyLimit::max(65536))
        .with_state(app)
}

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
    let (commands, rx) = mpsc::sync_channel(budget);
    let (progress, metrics) = watch::channel(core.metrics());
    let listener =
        tokio::net::TcpListener::bind(args.get(1).map_or("127.0.0.1:8080", String::as_str)).await?;
    let app = App::new(commands, tok, metrics)?;
    eprintln!("listening on {}", listener.local_addr()?);
    let timings = app.intake.metrics.clone();
    let worker = thread::spawn(move || driver(core, timings, rx, progress, budget));
    let mut stopped = app.progress.clone();
    axum::serve(listener, router(app))
        .with_graceful_shutdown(async move { while stopped.changed().await.is_ok() {} })
        .await?;
    worker
        .join()
        .map_err(|_| anyhow!("engine driver panicked"))?
}

#[cfg(test)]
#[path = "server/socket_tests.rs"]
mod socket_tests;
