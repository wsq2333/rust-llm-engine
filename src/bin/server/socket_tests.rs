use super::*;
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    time::Duration,
};
use tokenizers::models::wordlevel::WordLevel;

/// Large decoded pieces fill a loopback socket with a short simulated sequence.
#[derive(Default)]
struct PieceBackend(Option<BatchCompletion>);
impl ModelBackend for PieceBackend {
    fn eos(&self) -> u32 {
        0
    }
    fn submit(&mut self, plan: &BatchPlan) -> Result<(), Error> {
        let samples: BTreeMap<_, _> = plan
            .items
            .iter()
            .filter(|i| i.sample)
            .map(|i| (i.request, if i.request == RequestId(1) { 2 } else { 1 }))
            .collect();
        self.0 = Some(BatchCompletion {
            batch: plan.id,
            samples,
        });
        Ok(())
    }
    fn completion(&self) -> Option<BatchCompletion> {
        self.0.clone()
    }
    fn forget(&mut self, _: RequestId) {}
    fn release(&mut self) {
        self.0 = None;
    }
    fn synchronize_device(&self) -> Result<(), Error> {
        Ok(())
    }
}
fn open(addr: SocketAddr, limit: usize) -> std::io::Result<BufReader<TcpStream>> {
    let mut tcp = TcpStream::connect(addr)?;
    tcp.set_read_timeout(Some(Duration::from_secs(5)))?;
    let body = json!({"prompt":"ok","max_new_tokens":limit}).to_string();
    write!(
        tcp,
        "POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut reader = BufReader::new(tcp);
    let mut header = String::new();
    reader.read_line(&mut header)?;
    assert!(header.contains("200 OK"), "{header}");
    loop {
        header.clear();
        reader.read_line(&mut header)?;
        if header == "\r\n" {
            break;
        }
        assert!(!header.is_empty());
    }
    Ok(reader)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_socket_does_not_stop_other_streams() -> Result<()> {
    let vocab = [
        ("[EOS]".to_owned(), 0),
        ("ok".to_owned(), 1),
        ("x".repeat(512 * 1024), 2),
    ]
    .into_iter()
    .collect();
    let tok = Arc::new(Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("[EOS]".into())
            .build()
            .map_err(|e| anyhow!("{e}"))?,
    ));
    let cfg = EngineConfig {
        context_limit: 1024,
        token_budget: 2,
        running_limit: 2,
        waiting_limit: 4,
        output_capacity: 4,
        page_size: 16,
        page_count: 128,
    };
    let core = EngineCore::new(cfg, PieceBackend::default())?;
    let (send, rx) = mpsc::sync_channel(4);
    let (progress, mut obs) = watch::channel(core.metrics());
    let app = App {
        commands: send,
        progress: obs.clone(),
        tokenizer: tok.clone(),
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let http = tokio::spawn(async move { axum::serve(listener, router(app)).await });
    let worker = thread::spawn(move || driver(core, tok, rx, progress, 4));
    let slow = tokio::task::spawn_blocking(move || open(addr, 1023)).await??;
    tokio::time::timeout(
        Duration::from_secs(5),
        obs.wait_for(|m| m.slow_consumers == 1),
    )
    .await??;
    let healthy = tokio::task::spawn_blocking(move || -> Result<String> {
        let mut reader = open(addr, 1)?;
        let mut response = String::new();
        reader.read_to_string(&mut response)?;
        Ok(response)
    })
    .await??;
    assert!(
        healthy.contains("event: token")
            && healthy.contains("\"id\":1")
            && healthy.contains("\"reason\":\"Length\"")
    );
    drop(slow);
    http.abort();
    let _ = http.await;
    worker.join().unwrap()?;
    Ok(())
}
