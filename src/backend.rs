use crate::{BatchId, BatchPlan, Error, RequestId};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchCompletion {
    pub batch: BatchId,
    pub samples: BTreeMap<RequestId, u32>,
}

/// Scripts supply literal output tokens. After a script ends, sampling returns EOS.
pub struct SimBackend {
    pub eos: u32,
    scripts: BTreeMap<RequestId, VecDeque<u32>>,
    held: Option<BatchCompletion>,
    reject: bool,
}
impl SimBackend {
    pub fn new(eos: u32) -> Self {
        Self {
            eos,
            scripts: BTreeMap::new(),
            held: None,
            reject: false,
        }
    }
    pub fn completion(&self) -> Option<BatchCompletion> {
        self.held.clone()
    }
    pub fn reject_next_dispatch(&mut self) {
        self.reject = true;
    }
    pub(crate) fn script(&mut self, id: RequestId, tokens: Vec<u32>) {
        self.scripts.insert(id, tokens.into());
    }
}

pub trait ModelBackend {
    fn supports_prefix_reuse(&self) -> bool {
        false
    }
    fn eos(&self) -> u32;
    fn validate_request(&self, _spec: &crate::RequestSpec) -> Result<(), Error> {
        Ok(())
    }
    fn validate_config(&self, _config: &crate::EngineConfig) -> Result<(), Error> {
        Ok(())
    }
    fn forget(&mut self, id: RequestId);
    /// DispatchRejected guarantees that execution never started. A device error
    /// holds the plan and all of its pages until synchronize_device succeeds.
    fn submit(&mut self, plan: &BatchPlan) -> Result<(), Error>;
    fn completion(&self) -> Option<BatchCompletion>;
    fn release(&mut self);
    fn synchronize_device(&self) -> Result<(), Error>;
}

impl ModelBackend for SimBackend {
    fn supports_prefix_reuse(&self) -> bool {
        true
    }
    fn eos(&self) -> u32 {
        self.eos
    }
    fn synchronize_device(&self) -> Result<(), Error> {
        Ok(())
    }
    fn forget(&mut self, id: RequestId) {
        self.scripts.remove(&id);
    }
    fn submit(&mut self, plan: &BatchPlan) -> Result<(), Error> {
        if std::mem::take(&mut self.reject) {
            return Err(Error::DispatchRejected);
        }
        debug_assert!(self.held.is_none());
        let mut samples = BTreeMap::new();
        for item in plan.items.iter().filter(|i| i.sample) {
            let token = self
                .scripts
                .get_mut(&item.request)
                .and_then(VecDeque::pop_front)
                .unwrap_or(self.eos);
            samples.insert(item.request, token);
        }
        self.held = Some(BatchCompletion {
            batch: plan.id,
            samples,
        });
        Ok(())
    }
    fn completion(&self) -> Option<BatchCompletion> {
        self.held.clone()
    }
    fn release(&mut self) {
        self.held = None;
    }
}
