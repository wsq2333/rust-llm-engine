//! A manually stepped single-process inference simulator.
mod backend;
mod engine;
#[cfg(feature = "model")]
pub mod model;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod paged;
mod pool;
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
impl RequestHandle {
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
