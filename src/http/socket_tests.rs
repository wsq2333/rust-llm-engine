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
    let app = App::new(send, tok, obs.clone())?;
    let metrics = app.intake.metrics.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let http = tokio::spawn(async move { axum::serve(listener, router(app)).await });
    let worker = thread::spawn(move || driver(core, metrics, rx, progress, 4));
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

#[tokio::test]
async fn held_encoders_do_not_block_decode_or_expand_the_queue() -> Result<()> {
    let cfg = EngineConfig {
        context_limit: 8,
        token_budget: 2,
        running_limit: 1,
        waiting_limit: 2,
        output_capacity: 4,
        page_size: 2,
        page_count: 4,
    };
    let mut core = EngineCore::new(cfg, SimBackend::new(0))?;
    let active = core.submit(
        RequestSpec {
            prompt: vec![1],
            max_new_tokens: 3,
        },
        vec![4, 5, 6],
    )?;
    core.dispatch()?;
    core.complete(core.completion().unwrap())?;
    assert_eq!(active.pop_token(), Some(4));

    let (tx, rx) = mpsc::sync_channel(2);
    let (started, held) = mpsc::channel();
    let intake = Intake::start(tx, move |_| {
        let (release, gate) = mpsc::channel();
        started.send(release).unwrap();
        gate.recv_timeout(Duration::from_secs(5))
            .expect("test failed to release encoder");
        Err(StatusCode::BAD_REQUEST)
    })?;
    let submit = || {
        let (reply, answer) = oneshot::channel();
        intake.submit(
            Generate {
                prompt: "test".into(),
                max_new_tokens: 1,
            },
            reply,
        )?;
        Ok::<_, StatusCode>(answer)
    };
    let first = submit().unwrap();
    let second = submit().unwrap();
    let gates = [
        held.recv_timeout(Duration::from_secs(2))?,
        held.recv_timeout(Duration::from_secs(2))?,
    ];
    drop(first); // An abandoned encode must keep its slot until it exits.
    let queued: Vec<_> = (0..32).map(|_| submit().unwrap()).collect();
    assert!(matches!(submit(), Err(StatusCode::TOO_MANY_REQUESTS)));
    drop(queued);

    let (progress, mut obs) = watch::channel(core.metrics());
    let metrics = intake.metrics.clone();
    let worker = thread::spawn(move || driver(core, metrics, rx, progress, 2));
    tokio::time::timeout(Duration::from_secs(2), obs.wait_for(|m| m.batches == 3)).await??;
    assert_eq!(active.terminal(), Some(Terminal::Length));
    assert_eq!((active.pop_token(), active.pop_token()), (Some(5), Some(6)));
    for gate in gates {
        gate.send(())?;
    }
    assert!(matches!(second.await?, Err(StatusCode::BAD_REQUEST)));
    let metrics = intake.metrics.clone();
    drop(intake);
    worker.join().unwrap()?;
    let snapshot = serde_json::to_value(metrics.snapshot())?;
    assert_eq!(snapshot["encodes"], 2);
    assert_eq!(snapshot["driver_commands"], 0);
    Ok(())
}

#[test]
fn an_unrecoverable_backend_closes_the_driver() {
    struct Broken;
    impl ModelBackend for Broken {
        fn eos(&self) -> u32 {
            0
        }
        fn submit(&mut self, _: &BatchPlan) -> Result<(), Error> {
            Err(Error::DeviceFailure("submit".into()))
        }
        fn synchronize_device(&self) -> Result<(), Error> {
            Err(Error::DeviceFailure("unresolved".into()))
        }
        fn completion(&self) -> Option<BatchCompletion> {
            None
        }
        fn forget(&mut self, _: RequestId) {
            panic!("premature cleanup")
        }
        fn release(&mut self) {
            panic!("released unresolved work")
        }
    }
    let cfg = EngineConfig {
        context_limit: 8,
        token_budget: 2,
        running_limit: 1,
        waiting_limit: 2,
        output_capacity: 4,
        page_size: 2,
        page_count: 4,
    };
    let mut core = EngineCore::new(cfg, Broken).unwrap();
    let request = core
        .enqueue(RequestSpec {
            prompt: vec![1],
            max_new_tokens: 1,
        })
        .unwrap();
    let (_tx, rx) = mpsc::sync_channel(1);
    let (progress, obs) = watch::channel(core.metrics());
    let err = driver(core, Metrics::default(), rx, progress, 1).unwrap_err();
    assert!(err.to_string().contains("unresolved"));
    assert!(obs.has_changed().is_err());
    assert_eq!(request.pop_token(), None);
}

#[tokio::test]
async fn intake_preserves_error_classes() {
    let (tx, rx) = mpsc::sync_channel(1);
    let intake = Intake::start(tx.clone(), |text| {
        if text.is_empty() {
            Err(StatusCode::BAD_REQUEST)
        } else {
            Ok(vec![1])
        }
    })
    .unwrap();
    let send = |prompt: &str| {
        let (reply, answer) = oneshot::channel();
        intake
            .submit(
                Generate {
                    prompt: prompt.into(),
                    max_new_tokens: 1,
                },
                reply,
            )
            .unwrap();
        answer
    };
    let status = |answer: oneshot::Receiver<_>| async move {
        tokio::time::timeout(Duration::from_secs(3), answer)
            .await
            .unwrap()
            .unwrap()
    };
    assert!(matches!(
        status(send("")).await,
        Err(StatusCode::BAD_REQUEST)
    ));
    let (reply, first) = oneshot::channel();
    tx.try_send(Command {
        spec: RequestSpec {
            prompt: vec![1],
            max_new_tokens: 1,
        },
        ready: std::time::Instant::now(),
        reply,
    })
    .unwrap();
    assert!(matches!(
        status(send("b")).await,
        Err(StatusCode::TOO_MANY_REQUESTS)
    ));
    drop(first);
    drop(rx);
    assert!(matches!(
        status(send("c")).await,
        Err(StatusCode::SERVICE_UNAVAILABLE)
    ));
}
