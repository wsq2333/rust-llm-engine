//! CPU-bound prompt encoding. The driver only receives token IDs.
use super::{Generate, RequestSpec, StatusCode, StreamRequest};
use serde::Serialize;
use std::{
    sync::{Arc, Mutex, mpsc},
    thread,
    time::Instant,
};
use tokio::sync::oneshot;

type Reply = oneshot::Sender<Result<StreamRequest, StatusCode>>;

struct Job {
    input: Generate,
    queued: Instant,
    reply: Reply,
}

pub(super) struct Command {
    pub spec: RequestSpec,
    pub ready: Instant,
    pub reply: Reply,
}

#[derive(Default, Serialize, Clone, Copy)]
pub(super) struct Timings {
    encodes: u64,
    tokenizer_queue_micros: u64,
    tokenize_micros: u64,
    driver_commands: u64,
    driver_queue_micros: u64,
}

#[derive(Default, Clone)]
pub(super) struct Metrics(Arc<Mutex<Timings>>);

impl Metrics {
    pub fn received(&self, ready: Instant) {
        let mut times = self.0.lock().unwrap();
        times.driver_commands += 1;
        times.driver_queue_micros += ready.elapsed().as_micros() as u64;
    }

    pub fn snapshot(&self) -> Timings {
        *self.0.lock().unwrap()
    }
}

#[derive(Clone)]
pub(super) struct Intake {
    jobs: mpsc::SyncSender<Job>,
    pub metrics: Metrics,
}

impl Intake {
    pub fn start(
        commands: mpsc::SyncSender<Command>,
        encode: impl Fn(String) -> Result<Vec<u32>, StatusCode> + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let (jobs, rx) = mpsc::sync_channel::<Job>(32);
        let rx = Arc::new(Mutex::new(rx));
        let metrics = Metrics::default();
        let encode = Arc::new(encode);
        for i in 0..2 {
            let rx = rx.clone();
            let commands = commands.clone();
            let encode = encode.clone();
            let metrics = metrics.clone();
            thread::Builder::new()
                .name(format!("tokenizer-{i}"))
                .spawn(move || {
                    loop {
                        // Only dequeue under the lock. Each worker owns its job until
                        // encoding finishes, even if the HTTP handler disconnects.
                        let job = rx.lock().unwrap().recv();
                        let Ok(Job {
                            input,
                            queued,
                            reply,
                        }) = job
                        else {
                            break;
                        };
                        if reply.is_closed() {
                            continue;
                        }
                        let start = Instant::now();
                        let ids = encode(input.prompt);
                        let elapsed = start.elapsed();
                        {
                            let mut times = metrics.0.lock().unwrap();
                            times.encodes += 1;
                            times.tokenizer_queue_micros +=
                                start.duration_since(queued).as_micros() as u64;
                            times.tokenize_micros += elapsed.as_micros() as u64;
                        }
                        let prompt = match ids {
                            Ok(ids) => ids,
                            Err(status) => {
                                let _ = reply.send(Err(status));
                                continue;
                            }
                        };
                        if reply.is_closed() {
                            continue;
                        }
                        let cmd = Command {
                            spec: RequestSpec {
                                prompt,
                                max_new_tokens: input.max_new_tokens,
                            },
                            ready: Instant::now(),
                            reply,
                        };
                        if let Err(error) = commands.try_send(cmd) {
                            let (cmd, status) = rejection(error);
                            let _ = cmd.reply.send(Err(status));
                        }
                    }
                })?;
        }
        Ok(Self { jobs, metrics })
    }

    pub fn submit(&self, input: Generate, reply: Reply) -> Result<(), StatusCode> {
        self.jobs
            .try_send(Job {
                input,
                queued: Instant::now(),
                reply,
            })
            .map_err(|e| rejection(e).1)
    }
}

fn rejection<T>(error: mpsc::TrySendError<T>) -> (T, StatusCode) {
    match error {
        mpsc::TrySendError::Full(item) => (item, StatusCode::TOO_MANY_REQUESTS),
        mpsc::TrySendError::Disconnected(item) => (item, StatusCode::SERVICE_UNAVAILABLE),
    }
}
