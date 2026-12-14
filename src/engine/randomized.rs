//! Replay concrete commands, never random choices. Keep the oracle independent
//! of the scheduler's ordering and physical allocation policy.
use super::*;
use serde::{Deserialize, Serialize};
use std::{env, fs, panic, path::PathBuf};

#[derive(Serialize, Deserialize, Debug)]
enum Action {
    Submit(Vec<u32>, usize),
    Cancel(u64),
    Consume(u64),
    Dispatch,
    Complete,
    Stale,
    Reject,
    FailAfter(usize),
    Unknown,
    Sync,
}

#[derive(Serialize, Deserialize)]
struct ReplayCase {
    seed: u64,
    page_size: usize,
    pages: usize,
    running: usize,
    budget: usize,
    actions: Vec<Action>,
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 32) as usize) % bound
    }
}

impl ReplayCase {
    fn generate(seed: u64, steps: usize) -> Self {
        let mut rng = Rng(seed);
        let page_size = 1 << rng.below(4);
        let pages = 4 + rng.below(13);
        let running = 1 + rng.below(4);
        let budget = running + rng.below(13);
        let mut actions = Vec::with_capacity(steps);
        let mut submitted = 0;
        for _ in 0..steps {
            use Action::*;
            actions.push(match rng.below(24) {
                0..=4 => {
                    submitted += 1;
                    let len = 1 + rng.below((page_size * pages / 2).min(24));
                    let prefix = 1 + rng.below(3) as u32;
                    let mut prompt = vec![prefix; len];
                    for id in prompt.iter_mut().skip(page_size) {
                        *id = 1 + rng.below(4) as u32;
                    }
                    Submit(prompt, 1 + rng.below((page_size * pages - len).min(6)))
                }
                5..=7 => Cancel(1 + rng.below(submitted.max(1)) as u64),
                8 => Consume(1 + rng.below(submitted.max(1)) as u64),
                9..=12 => Dispatch,
                13..=17 => Complete,
                18 => Stale,
                19 => Reject,
                20 => FailAfter(rng.below(3)),
                21 => Unknown,
                _ => Sync,
            });
        }
        Self {
            seed,
            page_size,
            pages,
            running,
            budget,
            actions,
        }
    }
}

#[derive(Default)]
struct Oracle {
    // A mapping becomes readable only after a successful completion or a
    // confirmed hit. Cache keys encode the entire preceding prompt.
    confirmed: BTreeMap<RequestId, usize>,
    contents: BTreeMap<BlockId, Vec<u32>>,
    handles: BTreeMap<RequestId, RequestHandle>,
    ended: BTreeSet<RequestId>,
    last: Option<BatchCompletion>,
}

impl Oracle {
    fn step(&mut self, e: &mut EngineCore, action: &Action) {
        use Action::*;
        let size = e.config.page_size;
        let before = e.flight.clone();
        let mut success = false;
        match action {
            Submit(prompt, n) => {
                let spec = RequestSpec {
                    prompt: prompt.clone(),
                    max_new_tokens: *n,
                };
                match e.submit(spec, (1..=*n as u32).collect()) {
                    Ok(h) => {
                        self.confirmed.insert(h.id, 0);
                        self.handles.insert(h.id, h);
                    }
                    Err(Error::Overloaded) => assert_eq!(e.waiting.len(), e.config.waiting_limit),
                    Err(err) => panic!("{err:?}"),
                }
            }
            Cancel(id) | Consume(id) => {
                // Prefer live IDs over old ones so long traces keep exercising cancellations.
                if !e.requests.is_empty() {
                    let r = e
                        .requests
                        .values()
                        .nth((*id as usize - 1) % e.requests.len())
                        .unwrap();
                    if matches!(action, Cancel(_)) {
                        r.handle.cancel();
                        e.apply_cancellations();
                    } else {
                        r.handle.pop_token();
                    }
                }
            }
            Dispatch => match e.dispatch() {
                Ok(None) => assert!(before.is_some() || e.requests.is_empty()),
                Ok(Some(_)) => assert!(before.is_none()),
                Err(Error::SynchronizationRequired) => assert!(e.uncertain),
                Err(Error::ReservationFailed | Error::DispatchRejected) => {
                    assert!(e.flight.is_none())
                }
                Err(err) => panic!("{err:?}"),
            },
            Complete => {
                if let Some(c) = e.completion() {
                    if e.uncertain {
                        assert_eq!(e.complete(c), Err(Error::SynchronizationRequired));
                    } else {
                        assert!(e.complete(c.clone()).unwrap());
                        success = true;
                        self.last = Some(c);
                    }
                }
            }
            Stale => {
                if let Some(c) = &self.last {
                    assert!(!e.complete(c.clone()).unwrap());
                    assert_eq!(e.flight, before);
                }
            }
            Reject => e.reject_next_dispatch(),
            FailAfter(n) => e.fail_reservation_after(*n),
            Unknown => {
                if let Some(p) = &before {
                    e.report_unknown(p.id);
                }
            }
            Sync => e.synchronize(),
        }
        if success {
            for item in &before.as_ref().unwrap().items {
                if !self.confirmed.contains_key(&item.request) {
                    continue;
                }
                assert_eq!(self.confirmed[&item.request], item.positions.start);
                self.confirmed.insert(item.request, item.positions.end);
                if item.phase == Phase::Prefill {
                    let mut prefix = Vec::new();
                    if item.positions.start >= size {
                        prefix =
                            self.contents[&item.blocks[item.positions.start / size - 1]].clone();
                    }
                    // Extend from the previous partial tail, if any.
                    let offset = item.positions.start % size;
                    if offset > 0 {
                        prefix = self.contents[&item.blocks[item.positions.start / size]].clone();
                    }
                    for (token, (block, _)) in item.inputs.iter().zip(&item.slots) {
                        prefix.push(*token);
                        self.contents.insert(*block, prefix.clone());
                    }
                }
            }
        }
        let mut sent = BTreeSet::new();
        for event in e.drain_trace() {
            match event {
                TraceEvent::PrefixHit(id, len) => {
                    assert_eq!(self.confirmed.insert(id, len), Some(0));
                }
                TraceEvent::Acquire(_, block) => {
                    self.contents.remove(&block);
                }
                TraceEvent::Token(id, token) => {
                    assert!(success && sent.insert(id) && !self.ended.contains(&id));
                    assert_eq!(self.last.as_ref().unwrap().samples[&id], token);
                }
                TraceEvent::End(id, reason) => {
                    assert!(self.ended.insert(id));
                    assert_eq!(self.handles[&id].terminal(), Some(reason));
                    self.confirmed.remove(&id).unwrap();
                }
                _ => (),
            }
        }
        let cache = e.cache.as_ref().unwrap().paths(size);
        for (id, path) in &cache {
            assert_eq!(self.contents.get(id), Some(path));
        }
        let mut refs = vec![0; e.config.page_count];
        let mut committed = 0;
        assert_eq!(self.confirmed.len(), e.requests.len());
        assert_eq!(self.ended.len() + e.requests.len(), self.handles.len());
        assert!(e.requests.len() - e.waiting.len() <= e.config.running_limit);
        for (id, r) in &e.requests {
            assert_eq!(r.confirmed, self.confirmed[id]);
            assert_eq!(r.commitment == 0, e.waiting.contains(id));
            if r.commitment > 0 {
                assert_eq!(
                    r.commitment,
                    (r.spec.prompt.len() + r.spec.max_new_tokens).div_ceil(size)
                );
            }
            committed += r.commitment;
            assert!(r.blocks.len() <= r.commitment);
            let end = e
                .flight
                .as_ref()
                .and_then(|p| p.items.iter().find(|i| i.request == *id))
                .map_or(r.confirmed, |i| i.positions.end);
            assert_eq!(r.blocks.len(), end.div_ceil(size));
            assert!(r.generated.iter().copied().eq(1..=r.generated.len() as u32));
            if !r.generated.is_empty() {
                assert_eq!(r.confirmed, r.spec.prompt.len() + r.generated.len() - 1);
            }
            for (index, block) in r.blocks.iter().enumerate() {
                refs[block.0] += 1;
                let limit = (index + 1) * size;
                if limit <= r.confirmed.min(r.spec.prompt.len()) {
                    assert_eq!(self.contents[block], r.spec.prompt[..limit]);
                }
            }
        }
        assert_eq!(committed, e.committed);
        assert!(committed <= refs.len());
        let mut pins = BTreeSet::new();
        let mut writes = BTreeSet::new();
        if let Some(plan) = &e.flight {
            assert!(
                plan.items.iter().map(|i| i.inputs.len()).sum::<usize>() <= e.config.token_budget
            );
            for item in &plan.items {
                pins.extend(item.blocks.iter().copied());
                for (pos, &slot) in item.positions.clone().zip(&item.slots) {
                    assert_eq!(slot, (item.blocks[pos / size], pos % size));
                    assert!(
                        writes.insert(slot) && !cache.contains_key(&slot.0) && refs[slot.0.0] <= 1
                    );
                }
            }
        }
        e.pool
            .check_owners(&refs, &cache.keys().copied().collect(), &pins);
        let m = e.metrics();
        assert_eq!(
            m.free_pages + m.cache_only_pages + m.active_pages,
            refs.len()
        );
    }
}

fn run(case: &ReplayCase) {
    let config = EngineConfig {
        context_limit: case.pages * case.page_size,
        token_budget: case.budget,
        running_limit: case.running,
        waiting_limit: 6,
        output_capacity: 3,
        page_size: case.page_size,
        page_count: case.pages,
    };
    let mut e = EngineCore::new(config, SimBackend::new(0))
        .unwrap()
        .with_prefix_cache()
        .unwrap();
    let mut model = Oracle::default();
    for action in &case.actions {
        model.step(&mut e, action);
    }
    // Stop injecting failures. At most one pending reservation and rejection
    // can delay progress. Every subsequent plan consumes at least one position.
    let remaining: usize = e
        .requests
        .values()
        .map(|r| r.spec.prompt.len() + r.spec.max_new_tokens - r.confirmed)
        .sum();
    for _ in 0..remaining + 5 {
        if e.requests.is_empty() && e.flight.is_none() {
            break;
        }
        for r in e.requests.values() {
            while r.handle.pop_token().is_some() {}
        }
        if e.uncertain {
            model.step(&mut e, &Action::Sync);
        }
        model.step(&mut e, &Action::Dispatch);
        model.step(&mut e, &Action::Complete);
    }
    assert!(e.requests.is_empty() && e.flight.is_none());
    assert_eq!((e.metrics().active_pages, e.committed), (0, 0));
    // Force even cached pages to be reclaimable. A final sampled token
    // needs no KV, so page_size=1 needs a direct pool check as well.
    while e.pool.free_count() < case.pages {
        assert!(!e.cache.as_mut().unwrap().evict(&mut e.pool).is_empty());
    }
    let blocks: BTreeSet<_> = (0..case.pages).map(|_| e.pool.acquire().unwrap()).collect();
    assert_eq!(blocks.len(), case.pages);
    for id in blocks {
        assert!(e.pool.release_request(id));
    }
}

#[test]
fn seeded_replay() {
    if let Some(path) = env::var_os("M5_REPLAY") {
        return run(&serde_json::from_slice(&fs::read(path).unwrap()).unwrap());
    }
    let extended = env::var_os("M5_EXTENDED").is_some();
    let (seeds, steps) = if extended { (1000, 1000) } else { (100, 200) };
    for seed in 0..seeds {
        let case = ReplayCase::generate(seed, steps);
        if let Err(error) = panic::catch_unwind(|| run(&case)) {
            let dir = PathBuf::from("target/m5/failures");
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join(format!("seed-{seed}.json"));
            fs::write(&path, serde_json::to_vec(&case).unwrap()).unwrap();
            eprintln!(
                "Replay with M5_REPLAY={} cargo test --lib seeded_replay",
                path.display()
            );
            panic::resume_unwind(error);
        }
    }
}
