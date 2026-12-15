//! A manually stepped single-process inference simulator.
mod backend;
#[cfg(feature = "model")]
pub mod device;
mod engine;
mod metrics;
pub use metrics::BatchTotals;
#[cfg(feature = "http")]
pub mod http;
#[cfg(feature = "model")]
pub mod model;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod paged;
mod pool;
mod prefix;
pub mod replay;
mod scheduler;

pub use backend::{BatchCompletion, ModelBackend, SimBackend};
pub use engine::EngineCore;

use std::{
    collections::VecDeque,
    ops::Range,
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RequestId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchId(pub u64);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BlockId(pub usize);

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub context_limit: usize,
    pub token_budget: usize,
    pub running_limit: usize,
    pub waiting_limit: usize,
    pub output_capacity: usize,
    pub page_size: usize,
    pub page_count: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    InvalidRequest,
    OverCapacity,
    Overloaded,
    ReservationFailed,
    DispatchRejected,
    DeviceFailure(String),
    SynchronizationRequired,
    InvalidCompletion,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Terminal {
    Eos,
    Length,
    Cancelled,
    SlowConsumer,
    BackendFailure,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Debug)]
pub struct RequestSpec {
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
}

#[derive(Default, Debug)]
struct Output {
    tokens: VecDeque<u32>,
    cancel: bool,
    terminal: Option<Terminal>,
}

#[derive(Clone, Debug)]
pub struct RequestHandle {
    pub id: RequestId,
    output: Arc<Mutex<Output>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputEvent {
    Token(u32),
    End(Terminal),
}
impl RequestHandle {
    /// Return the next buffered token before reporting a terminal reason.
    pub fn next_event(&self) -> Option<OutputEvent> {
        let mut out = self.output.lock().unwrap();
        if let Some(token) = out.tokens.pop_front() {
            Some(OutputEvent::Token(token))
        } else {
            out.terminal.map(OutputEvent::End)
        }
    }
    pub fn cancel(&self) {
        self.output.lock().unwrap().cancel = true;
    }
    pub fn pop_token(&self) -> Option<u32> {
        self.output.lock().unwrap().tokens.pop_front()
    }
    pub fn terminal(&self) -> Option<Terminal> {
        self.output.lock().unwrap().terminal
    }
}

struct Request {
    spec: RequestSpec,
    handle: RequestHandle,
    confirmed: usize,
    generated: Vec<u32>,
    blocks: Vec<BlockId>,
    commitment: usize,
    submitted: std::time::Instant,
    started: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkItem {
    pub request: RequestId,
    pub phase: Phase,
    /// The start of this range is also the confirmed readable history length.
    pub positions: Range<usize>,
    pub inputs: Vec<u32>,
    pub blocks: Vec<BlockId>,
    pub slots: Vec<(BlockId, usize)>,
    pub sample: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchPlan {
    pub id: BatchId,
    pub items: Vec<WorkItem>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum TraceEvent {
    Submit(RequestId),
    Admit(RequestId, usize),
    PrefixHit(RequestId, usize),
    Evict(BlockId),
    Acquire(RequestId, BlockId),
    Dispatch(BatchPlan),
    Complete(BatchId),
    Token(RequestId, u32),
    End(RequestId, Terminal),
    Free(BlockId),
    Rollback,
    Unknown(BatchId),
    Synchronized(BatchId),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

/// Cumulative successful work and a snapshot of unique physical page usage.
#[derive(Clone, Copy, Default, Debug)]
#[cfg_attr(feature = "http", derive(serde::Serialize))]
pub struct EngineMetrics {
    pub accepted: u64,
    pub terminated: u64,
    pub output_tokens: u64,
    pub backend_failures: u64,
    pub waiting: usize,
    pub running: usize,
    pub in_flight: bool,
    pub batch_pins: usize,
    pub cached_pages: usize,
    pub observations: Option<BatchTotals>,
    pub admitted: u64,
    pub queue_micros: u64,
    pub batches: u64,
    pub last_batch_size: usize,
    pub prefix_hit_tokens: u64,
    pub computed_prefill_tokens: u64,
    pub evictions: u64,
    pub cancellations: u64,
    pub slow_consumers: u64,
    pub free_pages: usize,
    pub cache_only_pages: usize,
    pub active_pages: usize,
    pub committed_pages: usize,
}
