//! Fixed-size diagnostics. Timing begins after admission and covers host wall
//! time only. Backend time includes any blocking synchronization or readback.
use crate::{BatchPlan, Phase};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "http", derive(serde::Serialize))]
pub struct BatchTotals {
    pub submissions: u64,
    pub sequences: u64,
    pub prefill_positions: u64,
    pub decode_positions: u64,
    pub schedule_ns: u64,
    pub backend_ns: u64,
    pub peak_active_pages: usize,
    pub max_prefill_wait_us: u64,
}

pub(crate) struct BatchObservation {
    pub selected: Instant,
    pub submitted: Instant,
    pub returned: Instant,
    pub active_pages: usize,
    pub prefill_wait_us: u64,
}

impl BatchTotals {
    pub(crate) fn record(&mut self, plan: &BatchPlan, timing: BatchObservation) {
        self.submissions += 1;
        self.sequences += plan.items.len() as u64;
        for item in &plan.items {
            let count = item.positions.len() as u64;
            match item.phase {
                Phase::Prefill => self.prefill_positions += count,
                Phase::Decode => self.decode_positions += count,
            }
        }
        self.schedule_ns += (timing.submitted - timing.selected).as_nanos() as u64;
        self.backend_ns += (timing.returned - timing.submitted).as_nanos() as u64;
        self.peak_active_pages = self.peak_active_pages.max(timing.active_pages);
        self.max_prefill_wait_us = self.max_prefill_wait_us.max(timing.prefill_wait_us);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    use std::time::Duration;
    #[test]
    fn fixed_clock_and_terminal_accounting() {
        let cfg = EngineConfig {
            context_limit: 8,
            token_budget: 4,
            running_limit: 2,
            waiting_limit: 2,
            output_capacity: 2,
            page_size: 2,
            page_count: 8,
        };
        let mut engine = EngineCore::new(cfg, SimBackend::new(0))
            .unwrap()
            .with_observations();
        let submit = |n| RequestSpec {
            prompt: vec![1; n],
            max_new_tokens: 2,
        };
        engine.submit(submit(2), vec![1, 0]).unwrap();
        engine.dispatch().unwrap();
        engine.complete(engine.completion().unwrap()).unwrap();
        let peer = engine.submit(submit(3), vec![2, 3]).unwrap();
        engine.dispatch().unwrap();
        let selected = Instant::now();
        let mut totals = BatchTotals::default();
        totals.record(
            engine.in_flight().unwrap(),
            BatchObservation {
                selected,
                submitted: selected + Duration::from_nanos(40),
                returned: selected + Duration::from_nanos(91),
                active_pages: 4,
                prefill_wait_us: 5,
            },
        );
        assert_eq!((totals.schedule_ns, totals.backend_ns), (40, 51));
        assert_eq!((totals.prefill_positions, totals.decode_positions), (3, 1));
        peer.cancel();
        engine.complete(engine.completion().unwrap()).unwrap();
        let m = engine.metrics();
        assert_eq!(
            (m.accepted, m.terminated, m.output_tokens, m.cancellations),
            (2, 2, 2, 1)
        );
        assert_eq!((m.running, m.waiting, m.batch_pins), (0, 0, 0));
        let total = m.observations.unwrap();
        assert_eq!(
            (total.submissions, total.sequences, total.peak_active_pages),
            (2, 3, 4)
        );
    }
}
