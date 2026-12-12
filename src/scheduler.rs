use crate::{Phase, Request, RequestId, WorkItem};
use std::collections::BTreeMap;

// Request IDs increase in arrival order. Waiting requests have zero commitment.
pub(crate) fn select(requests: &BTreeMap<RequestId, Request>, mut budget: usize) -> Vec<WorkItem> {
    let mut items = Vec::new();
    for phase in [Phase::Decode, Phase::Prefill] {
        for (&id, request) in requests {
            if budget == 0 {
                return items;
            }
            if request.commitment == 0 {
                continue;
            }
            let start = request.confirmed;
            let prompt = &request.spec.prompt;
            let decoding = start >= prompt.len();
            if decoding != (phase == Phase::Decode) {
                continue;
            }
            let (inputs, sample) = if decoding {
                (
                    vec![
                        *request
                            .generated
                            .last()
                            .expect("decode needs a sampled token"),
                    ],
                    true,
                )
            } else {
                let end = start + budget.min(prompt.len() - start);
                (prompt[start..end].to_vec(), end == prompt.len())
            };
            let end = start + inputs.len();
            budget -= inputs.len();
            items.push(WorkItem {
                request: id,
                phase,
                positions: start..end,
                inputs,
                blocks: Vec::new(),
                slots: Vec::new(),
                sample,
            });
        }
    }
    items
}
