use crate::prefix::PrefixCache;
use crate::{pool::BlockPool, scheduler, *};
use std::collections::{BTreeMap, BTreeSet};

/// Event-driven owner of request and KV state. The driver calls a step only when
/// input or backend events arrive. Handles may be consumed from other threads.
pub struct EngineCore<B = SimBackend> {
    config: EngineConfig,
    pool: BlockPool,
    backend: B,
    cache: Option<PrefixCache>,
    metrics: EngineMetrics,
    requests: BTreeMap<RequestId, Request>,
    waiting: VecDeque<RequestId>,
    next_request: u64,
    next_batch: u64,
    committed: usize,
    flight: Option<BatchPlan>,
    uncertain: bool,
    reservation_fault: Option<usize>,
    trace: Vec<TraceEvent>,
}

impl EngineCore<SimBackend> {
    pub fn submit(&mut self, spec: RequestSpec, script: Vec<u32>) -> Result<RequestHandle, Error> {
        let handle = self.enqueue(spec)?;
        self.backend.script(handle.id, script);
        Ok(handle)
    }
    pub fn reject_next_dispatch(&mut self) {
        self.backend.reject_next_dispatch();
    }
    pub fn synchronize(&mut self) {
        self.try_synchronize().expect("simulator synchronization");
    }
}

impl<B: ModelBackend> EngineCore<B> {
    pub fn new(config: EngineConfig, backend: B) -> Result<Self, Error> {
        if [
            config.context_limit,
            config.token_budget,
            config.running_limit,
            config.waiting_limit,
            config.output_capacity,
            config.page_size,
            config.page_count,
        ]
        .contains(&0)
            || config.running_limit > config.token_budget
        {
            return Err(Error::InvalidConfig);
        }
        backend.validate_config(&config)?;
        Ok(Self {
            pool: BlockPool::new(config.page_count),
            config,
            cache: None,
            metrics: EngineMetrics::default(),
            backend,
            requests: BTreeMap::new(),
            waiting: VecDeque::new(),
            next_request: 1,
            next_batch: 1,
            committed: 0,
            flight: None,
            uncertain: false,
            reservation_fault: None,
            trace: Vec::new(),
        })
    }

    /// Enable complete-page reuse for this engine's fixed model and tokenizer.
    pub fn with_prefix_cache(mut self) -> Result<Self, Error> {
        if !self.backend.supports_prefix_reuse()
            || !self.requests.is_empty()
            || self.cache.is_some()
        {
            return Err(Error::InvalidConfig);
        }
        self.cache = Some(PrefixCache::default());
        Ok(self)
    }
    #[cfg(all(test, feature = "model"))]
    pub(crate) fn backend(&self) -> &B {
        &self.backend
    }

    /// Enable bounded per-batch host timing for benchmarks.
    pub fn with_observations(mut self) -> Self {
        self.metrics.observations = Some(BatchTotals::default());
        self
    }
    pub fn metrics(&self) -> EngineMetrics {
        let cache_only_pages = self.pool.cache_only_count();
        EngineMetrics {
            waiting: self.waiting.len(),
            running: self.requests.len() - self.waiting.len(),
            in_flight: self.flight.is_some(),
            batch_pins: self.pool.pins(),
            cached_pages: self.pool.cached(),
            free_pages: self.free_pages(),
            cache_only_pages,
            active_pages: self.config.page_count - self.free_pages() - cache_only_pages,
            committed_pages: self.committed,
            ..self.metrics
        }
    }
    pub fn enqueue(&mut self, spec: RequestSpec) -> Result<RequestHandle, Error> {
        let length = spec
            .prompt
            .len()
            .checked_add(spec.max_new_tokens)
            .ok_or(Error::InvalidRequest)?;
        if spec.prompt.is_empty() || spec.max_new_tokens == 0 || length > self.config.context_limit
        {
            return Err(Error::InvalidRequest);
        }
        if length.div_ceil(self.config.page_size) > self.config.page_count {
            return Err(Error::OverCapacity);
        }
        self.backend.validate_request(&spec)?;
        self.apply_cancellations();
        if self.waiting.len() >= self.config.waiting_limit {
            return Err(Error::Overloaded);
        }
        let id = RequestId(self.next_request);
        self.next_request = self
            .next_request
            .checked_add(1)
            .expect("request ID exhausted");
        let handle = RequestHandle {
            id,
            output: Arc::default(),
        };
        self.requests.insert(
            id,
            Request {
                spec,
                handle: handle.clone(),
                confirmed: 0,
                generated: Vec::new(),
                blocks: Vec::new(),
                commitment: 0,
                submitted: std::time::Instant::now(),
                started: false,
            },
        );
        self.metrics.accepted += 1;
        self.waiting.push_back(id);
        self.trace.push(TraceEvent::Submit(id));
        Ok(handle)
    }
    pub fn free_pages(&self) -> usize {
        self.pool.free_count()
    }
    pub fn committed_pages(&self) -> usize {
        self.committed
    }
    pub fn in_flight(&self) -> Option<&BatchPlan> {
        self.flight.as_ref()
    }
    pub fn drain_trace(&mut self) -> Vec<TraceEvent> {
        std::mem::take(&mut self.trace)
    }
    pub fn completion(&self) -> Option<BatchCompletion> {
        self.backend.completion()
    }
    /// Fail before allocation N+1 in the next reservation attempt (zero fails immediately).
    pub fn fail_reservation_after(&mut self, allocations: usize) {
        self.reservation_fault = Some(allocations);
    }

    pub fn apply_cancellations(&mut self) {
        let cancelled: Vec<_> = self
            .requests
            .iter()
            .filter(|(_, r)| r.handle.output.lock().unwrap().cancel)
            .map(|(&id, _)| id)
            .collect();
        for id in cancelled {
            self.finish(id, Terminal::Cancelled);
        }
    }
    fn finish(&mut self, id: RequestId, reason: Terminal) {
        self.metrics.terminated += 1;
        match reason {
            Terminal::BackendFailure => self.metrics.backend_failures += 1,
            Terminal::Cancelled => self.metrics.cancellations += 1,
            Terminal::SlowConsumer => self.metrics.slow_consumers += 1,
            _ => (),
        }
        let r = self.requests.remove(&id).expect("live request");
        self.waiting.retain(|queued| *queued != id);
        self.committed -= r.commitment;
        if !self
            .flight
            .as_ref()
            .is_some_and(|batch| batch.items.iter().any(|item| item.request == id))
        {
            self.backend.forget(id);
        }
        r.handle.output.lock().unwrap().terminal = Some(reason);
        self.trace.push(TraceEvent::End(id, reason));
        for block in r.blocks {
            if self.pool.release_request(block) {
                self.trace.push(TraceEvent::Free(block));
            }
        }
    }
    fn admit(&mut self) {
        while self.requests.len() - self.waiting.len() < self.config.running_limit {
            let Some(&id) = self.waiting.front() else {
                break;
            };
            let r = self.requests.get_mut(&id).unwrap();
            let pages =
                (r.spec.prompt.len() + r.spec.max_new_tokens).div_ceil(self.config.page_size);
            if pages > self.config.page_count - self.committed {
                break;
            }
            self.waiting.pop_front();
            self.committed += pages;
            r.commitment = pages;
            self.metrics.admitted += 1;
            self.metrics.queue_micros += r.submitted.elapsed().as_micros() as u64;
            if let Some(cache) = &mut self.cache {
                r.blocks = cache.acquire(&r.spec.prompt, self.config.page_size, &mut self.pool);
                r.confirmed = r.blocks.len() * self.config.page_size;
                self.metrics.prefix_hit_tokens += r.confirmed as u64;
                if r.confirmed > 0 {
                    self.trace.push(TraceEvent::PrefixHit(id, r.confirmed));
                }
            }
            self.trace.push(TraceEvent::Admit(id, pages));
        }
    }
    fn reserve(
        &mut self,
        items: &mut [WorkItem],
        acquired: &mut Vec<(RequestId, BlockId)>,
    ) -> Result<(), Error> {
        let fault = self.reservation_fault.take();
        let size = self.config.page_size;
        for item in items {
            let r = self.requests.get_mut(&item.request).unwrap();
            while r.blocks.len() < item.positions.end.div_ceil(size) {
                if fault == Some(acquired.len()) {
                    return Err(Error::ReservationFailed);
                }
                if self.pool.free_count() == 0
                    && let Some(cache) = self.cache.as_mut()
                {
                    for block in cache.evict(&mut self.pool) {
                        self.metrics.evictions += 1;
                        self.trace.push(TraceEvent::Evict(block));
                    }
                }
                let block = self.pool.acquire().ok_or(Error::ReservationFailed)?;
                r.blocks.push(block);
                acquired.push((item.request, block));
                self.trace.push(TraceEvent::Acquire(item.request, block));
            }
            item.blocks.clone_from(&r.blocks);
            item.slots = item
                .positions
                .clone()
                .map(|i| (r.blocks[i / size], i % size))
                .collect();
        }
        Ok(())
    }

    /// Schedule one batch. None means idle or waiting for the held batch.
    pub fn dispatch(&mut self) -> Result<Option<BatchId>, Error> {
        self.apply_cancellations();
        if self.uncertain {
            return Err(Error::SynchronizationRequired);
        }
        if self.flight.is_some() {
            return Ok(None);
        }
        self.admit();
        let start = self
            .metrics
            .observations
            .as_ref()
            .map(|_| std::time::Instant::now());
        let items = scheduler::select(&self.requests, self.config.token_budget);
        if items.is_empty() {
            return Ok(None);
        }
        let id = BatchId(self.next_batch);
        let mut plan = BatchPlan { id, items };
        let mut acquired = Vec::new();
        let result = self.reserve(&mut plan.items, &mut acquired).and_then(|()| {
            let Some(selected) = start else {
                return self.backend.submit(&plan);
            };
            let submitted = std::time::Instant::now();
            let result = self.backend.submit(&plan);
            let returned = std::time::Instant::now();
            if result.is_ok() {
                let mut prefill_wait_us = 0;
                for item in &plan.items {
                    let req = self.requests.get_mut(&item.request).unwrap();
                    if !req.started {
                        prefill_wait_us =
                            prefill_wait_us.max((submitted - req.submitted).as_micros() as u64);
                        req.started = true;
                    }
                }
                let active_pages =
                    self.config.page_count - self.pool.free_count() - self.pool.cache_only_count();
                self.metrics.observations.as_mut().unwrap().record(
                    &plan,
                    metrics::BatchObservation {
                        selected,
                        submitted,
                        returned,
                        active_pages,
                        prefill_wait_us,
                    },
                );
            }
            result
        });
        if let Err(error) = &result
            && !matches!(error, Error::DeviceFailure(_))
        {
            for (request, block) in acquired.into_iter().rev() {
                let last = self.requests.get_mut(&request).unwrap().blocks.pop();
                assert_eq!(last, Some(block));
                self.pool.release_request(block);
                self.trace.push(TraceEvent::Free(block));
            }
            self.trace.push(TraceEvent::Rollback);
            return result.map(|()| None);
        }
        // The core is the sole pool owner throughout reservation and dispatch.
        for block in distinct_blocks(&plan) {
            self.pool.pin(block);
        }
        self.next_batch = self.next_batch.checked_add(1).expect("batch ID exhausted");
        self.trace.push(TraceEvent::Dispatch(plan.clone()));
        self.flight = Some(plan);
        if let Err(error) = result {
            self.report_unknown(id);
            return Err(error);
        }
        Ok(Some(id))
    }
    fn unpin(&mut self, plan: &BatchPlan) {
        for item in &plan.items {
            if !self.requests.contains_key(&item.request) {
                self.backend.forget(item.request);
            }
        }
        for block in distinct_blocks(plan) {
            if self.pool.unpin(block) {
                self.trace.push(TraceEvent::Free(block));
            }
        }
        self.backend.release();
    }

    /// Returns false for an already settled or unrelated batch.
    pub fn complete(&mut self, completion: BatchCompletion) -> Result<bool, Error> {
        let Some(plan) = &self.flight else {
            return Ok(false);
        };
        if completion.batch != plan.id {
            return Ok(false);
        }
        if self.uncertain {
            return Err(Error::SynchronizationRequired);
        }
        if completion.samples.len() != plan.items.iter().filter(|i| i.sample).count()
            || plan
                .items
                .iter()
                .any(|i| i.sample != completion.samples.contains_key(&i.request))
        {
            self.report_unknown(completion.batch);
            return Err(Error::InvalidCompletion);
        }
        self.apply_cancellations();
        let plan = self.flight.take().unwrap();
        self.metrics.batches += 1;
        self.metrics.last_batch_size = plan.items.len();
        self.trace.push(TraceEvent::Complete(plan.id));
        self.unpin(&plan);
        for item in &plan.items {
            if item.phase == Phase::Prefill {
                self.metrics.computed_prefill_tokens += item.positions.len() as u64;
            }
            let Some(r) = self.requests.get_mut(&item.request) else {
                continue;
            };
            r.confirmed = item.positions.end;
            if item.phase == Phase::Prefill
                && item.positions.start / self.config.page_size
                    < r.confirmed / self.config.page_size
                && let Some(cache) = &mut self.cache
            {
                cache.publish(
                    &r.spec.prompt[..r.confirmed],
                    &r.blocks,
                    self.config.page_size,
                    &mut self.pool,
                );
            }
            if let Some(&token) = completion.samples.get(&item.request) {
                let mut output = r.handle.output.lock().unwrap();
                let reason = if output.cancel {
                    Some(Terminal::Cancelled)
                } else if output.tokens.len() == self.config.output_capacity {
                    Some(Terminal::SlowConsumer)
                } else {
                    self.metrics.output_tokens += 1;
                    output.tokens.push_back(token);
                    r.generated.push(token);
                    self.trace.push(TraceEvent::Token(item.request, token));
                    if token == self.backend.eos() {
                        Some(Terminal::Eos)
                    } else if r.generated.len() == r.spec.max_new_tokens {
                        Some(Terminal::Length)
                    } else {
                        None
                    }
                };
                drop(output);
                if let Some(reason) = reason {
                    self.finish(item.request, reason);
                }
            }
        }
        Ok(true)
    }
    pub fn report_unknown(&mut self, id: BatchId) {
        if !self.uncertain && self.flight.as_ref().is_some_and(|plan| plan.id == id) {
            self.uncertain = true;
            self.trace.push(TraceEvent::Unknown(id));
        }
    }
    /// Release held pages only after the backend confirms the device has stopped.
    pub fn try_synchronize(&mut self) -> Result<(), Error> {
        if !self.uncertain {
            return Ok(());
        }
        self.apply_cancellations();
        self.backend.synchronize_device()?;
        let plan = self.flight.take().unwrap();
        self.trace.push(TraceEvent::Synchronized(plan.id));
        self.unpin(&plan);
        for item in &plan.items {
            if self.requests.contains_key(&item.request) {
                self.finish(item.request, Terminal::BackendFailure);
            }
        }
        self.uncertain = false;
        Ok(())
    }
}

fn distinct_blocks(plan: &BatchPlan) -> BTreeSet<BlockId> {
    plan.items
        .iter()
        .flat_map(|i| i.blocks.iter().copied())
        .collect()
}

#[cfg(test)]
mod randomized;
