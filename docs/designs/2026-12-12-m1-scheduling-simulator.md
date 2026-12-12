# M1 design for a deterministic scheduling simulator

**Status** M1 implemented and verified · **Approval** 2026-12-12 for tasks 1–6 · **Design baseline** main at 3093438 · **Reading time** About five minutes. [Project design](2026-12-12-single-gpu-engine.en.md)

## Deliverable

The [single-process design](2026-12-12-single-process-mode.md) defines the data structures and invariants used by these tasks.

A Rust library and a local replay CLI demonstrate continuous batching, chunked prefill, and safe KV page reuse in one CPU process. A caller submits prompt token IDs and a generation limit, receives scripted output tokens, and can cancel a request between dispatch and completion. Scripted tokens make output and EOS reproducible without loading a model. Model execution begins in M2, GPU paging in M3, and cross-request prefix sharing in M4.

## Component contracts

- **EngineCore** is the sole writer of request progress. A request moves from waiting through prefill and decode to one terminal outcome. Cancellation can end a request in any live state. The core tracks computed input positions separately from emitted tokens. The last prefill position produces the first output token. A subsequent decode consumes the previous output and produces the next one.
- **Scheduler** reads confirmed progress and produces ordered work items with a request ID, absolute input range, and sampling flag. Schedule one position per active decode, then fill the remaining token budget with FIFO prefill chunks. Admission caps running requests at or below the iteration token budget. A full decode batch can delay prefill, which the replay should expose.
- **BlockPool** accounts for logical admission capacity separately from physical pages. Charge each admitted request ceil((prompt length + generation limit) / page size) pages. Reject requests larger than the whole pool and queue requests that can fit later. Allocate pages on demand. Each work item carries the block table for its history and the write slots for new positions. Pin every page the batch can read or write until completion.
- **ModelBackend** accepts an immutable batch plan and returns a completion tagged with its batch ID. The simulated backend holds a submitted batch until explicitly advanced. Only one batch can be in flight. The CLI and tests drive the same library entry points using ordered events and no wall-clock sleeps.

## Commit and failure rules

Reserve pages for the whole plan before dispatch. If reservation or dispatch fails before the backend accepts the batch, release provisional pages and preserve confirmed progress so the step can be retried. Once accepted, completion commits each live request’s progress and any sampled token exactly once. A stale or duplicate completion has no effect.

Apply pending cancellations before delivering output at a completion boundary. Release the cancelled request’s page references once, suppress later tokens for it, and retain batch pins until execution is known to have ended. If the simulator reports unknown completion, freeze dispatch and page reuse until explicit synchronization confirms execution has stopped. Fail affected live requests on this error path and release their resources. This avoids retrying ambiguous writes.

## Implementation tasks in dependency order

| Task | Deliverable | Acceptance check |
| --- | --- | --- |
| 1. Library and request contract | One Cargo package with a library and a replay binary. Define distinct request, batch, and block IDs, engine limits, submission/cancellation commands, and token/terminal events. | Reject invalid limits, empty token input, zero generation limit, and requests beyond the configured context. A full waiting queue reports overload. |
| 2. Page accounting | Implement admission commitments, request block tables, reversible batch reservations, and independent request and batch references. | Exercise an exact fit, a page boundary, and failure after a partial reservation. Free pages plus distinct held pages always equal pool size. No page with a live reference can be reissued. |
| 3. Iteration scheduling | Implement decode-first selection and FIFO chunking. Convert selected positions into an immutable plan using the pool. | A prompt longer than the budget spans rounds. Intermediate chunks never sample. One batch can contain decode and prefill, and every batch fits its budget. |
| 4. Backend simulator | Accept a plan, hold it, and return a scripted sample for each sampling position on explicit completion. Support dispatch rejection, duplicate completion, and unknown completion for fault injection. | A held batch produces no output. The driver can select the order of cancellation and completion, and reproduce it exactly. |
| 5. Engine loop | Integrate admission, scheduling, dispatch, completion, and cancellation. End streams on EOS, generation limit, cancellation, or failure. On a full per-request output buffer, cancel that request and retain its terminal reason on its handle. | One in-flight batch, one terminal outcome per request, and no output after cancellation. A slow consumer cannot block another request. Idle execution waits for input. |
| 6. Replay and regression suite | Expose a built-in A/B/C scenario through the CLI. Trace iteration, batch and request IDs, positions, samples, page acquisitions/releases, and terminal reasons. | Run the scenario twice and compare traces. Exercise the failure rules through the library. All commitments and pages return to the pool after requests terminate and the last batch completes. |

## Worked acceptance scenario

Use two running slots, three input positions per iteration, two positions per page, and eight physical pages. Submit A, B, C in order. Give them prompt lengths 1, 1, 3 and generation limits 4, 2, 2 respectively. Script non-EOS outputs so the length limits control when A and B finish.

| Iteration | Planned work | Observable result |
| --- | --- | --- |
| 1 | Prefill A and B | Both emit their first token. C waits for a running slot. |
| 2 | Decode A and B | B emits its second token and finishes. |
| 3 | Decode A and prefill C positions 0 and 1 | C joins immediately. The partial prefill consumes the remaining budget and emits no token. |
| 4 | Decode A and prefill C position 2 | Hold the batch and cancel C. C’s pages remain pinned. On completion, A emits its final token, C emits none, and all eight pages are free. |

## Verification

The [library and CLI regression suite](../../tests/simulator.rs) passed the four-iteration scenario, repeatable CLI output, capacity and queue limits, rollback and retry, stale or malformed completion, synchronization after unknown completion, and slow-consumer isolation. The CLI finished with all eight pages free and zero outstanding commitments. The [README](../../README.md#run-the-simulator) gives the replay and test commands.
