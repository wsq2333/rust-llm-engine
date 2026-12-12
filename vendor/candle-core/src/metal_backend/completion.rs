// Added by rust-llm-engine for Candle 0.9.1.
use metal::{CommandBuffer, MTLCommandBufferStatus as Status};
use std::collections::VecDeque;

pub trait SubmittedBuffer {
    fn status(&self) -> Status;
    fn wait(&self);
}

impl SubmittedBuffer for CommandBuffer {
    fn status(&self) -> Status {
        self.as_ref().status()
    }

    fn wait(&self) {
        self.wait_until_completed();
    }
}

// Retire finished buffers during encoding, but report even early errors at the
// next synchronization. A transient status must never authorize page reuse.
pub struct Completions<B> {
    pending: VecDeque<B>,
    failed: bool,
}

impl<B: SubmittedBuffer> Completions<B> {
    pub fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            failed: false,
        }
    }

    pub fn before_submit(&mut self) -> Result<(), &'static str> {
        const LIMIT: usize = 32;
        while let Some(buffer) = self.pending.front() {
            if self.pending.len() < LIMIT
                && !matches!(buffer.status(), Status::Completed | Status::Error)
            {
                break;
            }
            self.retire()?;
        }
        Ok(())
    }

    pub fn submitted(&mut self, buffer: B) {
        self.pending.push_back(buffer);
    }

    fn retire(&mut self) -> Result<(), &'static str> {
        let buffer = self.pending.front().unwrap();
        if !matches!(buffer.status(), Status::Completed | Status::Error) {
            buffer.wait();
        }
        match buffer.status() {
            Status::Completed => {}
            Status::Error => self.failed = true,
            _ => return Err("Metal command buffer has no final status after waiting"),
        }
        self.pending.pop_front();
        Ok(())
    }

    pub fn synchronize(&mut self) -> Result<(), &'static str> {
        while !self.pending.is_empty() {
            self.retire()?;
        }
        if std::mem::take(&mut self.failed) {
            return Err("Metal command buffer execution failed");
        }
        Ok(())
    }
}
