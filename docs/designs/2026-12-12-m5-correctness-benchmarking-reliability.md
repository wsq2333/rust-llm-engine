# M5 · Correctness, benchmarking and reliability

**Status** Linux scope implemented 2026-12-14, M5.8 skipped · **Date** 2026-12-12 · **Baseline** `main` at [1bdb28a](https://github.com/wsq2333/rust-llm-engine/commit/1bdb28a) · **Estimated reading time** 8 minutes

**Context** [Single-process invariants](2026-12-12-single-process-mode.md#invariants-and-how-to-check-them) · [Performance goals](2026-12-12-single-gpu-engine.en.md#performance-evaluation) · [Previous reliability fixes](2026-12-12-inference-reliability.md) · [Platform results](../../README.md#verification-by-platform)

## Decision

On 2026-12-14 the user approved M5.1–M5.7 and M5.9 and explicitly skipped M5.8. Metal execution, comparisons and soak remain deferred. The [Linux baseline](../benchmarks/m5-baseline.md) records the implemented scope, measurements and limitations. The original acceptance criteria below are retained for future device validation.

Keep the current single-process engine and establish whether it produces the same output across execution paths, how latency and throughput change under load, and whether it can drain safely after sustained pressure and failures. Make Linux the default verification path. Reserve Apple runs for actual Metal behavior.

M4 matched 30 generated IDs on four short prompts. Linux passed 18 standard tests with weights. Four additional checks required temporary harnesses. The Apple suite passed 26 tests. These sets overlap. Two local burst measurements are useful regression evidence but cannot establish tail latency under sustained load.

Preserve the single Cargo package, model revision, greedy FP32 sampling, one in-flight batch, decode-first scheduler, existing CLI and HTTP contracts. No new production backend, distributed workers, scheduler tuning, automatic device restart or model change is proposed. Keep diagnostics opt-in. Reverting the harnesses and observers requires no data migration.

## Design

```mermaid
flowchart LR
    W[Seeded workload] --> R[Replay and fault driver]
    W --> L[Benchmark client]
    R --> E[EngineCore]
    L -->|Embedded| E
    L -->|HTTP and SSE| H[HTTP adapter]
    H --> E
    E --> S[Simulator]
    E --> C[Contiguous CPU or Metal]
    E --> P[Paged Metal]
    E -. bounded observations .-> V[Invariant checks and reports]
    L -. client timings .-> V
    F[Transformers fixtures] --> V
```

Use the real [dispatch and completion path](../../src/engine.rs) in every mode. The driver owns engine state. Observers receive records and cannot schedule work or retain pages. A [Rust harness](../../src/bin/benchmark.rs) drives embedded workloads and a loopback-only test server with a scripted backend. The [benchmark client](../../benchmarks/client.py) shares the HTTP contract with the [real-server checks](../../tests/serving.py) and validates scripted token IDs. Fast deterministic checks use logical steps and synchronization gates. Only benchmark and soak runs rely on elapsed time.

### Artifacts

| Proposed record | Contents and lifetime |
| --- | --- |
| `WorkloadSpec` | Version, seed, request lengths, generation caps, shared prefixes, arrival pattern, concurrency, engine configuration and fault schedule. Commit small synthetic profiles. |
| `ReplayCase` | Concrete ordered actions and expected outcomes, including cancellation and completion order. Save a failing case with its seed so replay survives generator changes. |
| `BatchObservation` | Phase counts, planned positions, actual batch size, scheduler and backend durations, distinct page counts and high-water marks. Aggregate or drain per step. |
| `RunReport` | Revision, hardware, build profile, model digest, workload, sample counts, percentiles, throughput, errors, cache statistics and resource history. Store raw records locally under `target/m5/`. Commit concise summaries and small regressions only. |

Keep request IDs in local traces. Exclude prompt text, weights, machine addresses and credentials from reports. Bound event buffers and record dropped observations. Treat a run with missing required evidence as incomplete.

## Implementation sequence

Each task is one proposed reviewable commit. The IDs below also identify the acceptance checks.

| Task | Depends on | Implementation and acceptance |
| --- | --- | --- |
| M5.1 · Portable checks | M4 | Split reusable [HTTP code](../../src/bin/server.rs) from Metal startup behind an additive `http` feature. Preserve `server` as HTTP plus Metal. Separate the [completion tracker](../../vendor/candle-core/src/metal_backend/completion.rs) from native status conversion. Both socket tests and both injected-status tests run directly on Linux, with no copied source. Keep the default build lightweight. |
| M5.2 · State-machine replay | M5.1 | Add seeded event generation, a small independent ownership model, test-only state snapshots and a replay command. Verify state after every action. Save failing traces and turn confirmed failures into fixed tests. |
| M5.3 · Numerical reference | M5.1 | Extend the [fixture generator](../../tests/fixtures/reference.py) with deterministic boundary and long-context inputs. Verify contiguous CPU output against independent Transformers results. Capture selected logits for diagnosis. |
| M5.4 · Failure matrix | M5.2 | Drive cancellation, overload, partial reservations, stale or malformed results, device uncertainty and stalled streams at deterministic boundaries. Verify safe recovery or explicit shutdown. |
| M5.5 · Instrumentation | M5.1 | Add bounded observations around intake, scheduling, backend submission and completion. Preserve existing metrics. Test durations with a synthetic clock and reconcile request totals against terminal outcomes. |
| M5.6 · Benchmark runner | M5.5 | Implement seeded embedded and HTTP workloads, release-mode warm-up, measurement windows, JSON output and a comparison report. Validate formulas using known timestamps, including zero-token and one-token outcomes. |
| M5.7 · Sustained load | M5.2, M5.4, M5.6 | Run bounded Linux stress and soak profiles. Exercise cache churn, full queues, disconnects and slow readers. Drain between epochs and retain the smallest reproducible failure. |
| M5.8 · Metal validation | M5.3, M5.4, M5.6 | Run the same fixtures through contiguous and paged Metal. Check mixed and cached execution, cancellation during submission, pressure and release-mode performance on one device. Run a bounded real-server soak. |
| M5.9 · Results | M5.7, M5.8 | Publish commands, environment, measurements, pass counts, known gaps and a recommendation for the next bottleneck in the README and a versioned report. Mark unexecuted checks explicitly. |

The first checkpoint is `cargo test --locked --features http` on Linux without a GPU SDK, model assets or temporary source edits. Keep the weighted reference suite explicit. Run all GPU-independent work on the designated Linux host. Only the device-dependent portion of M5.8 requires Apple hardware.

## Correctness and failure criteria

**Stateful replay.** Start with 100 seeds × 200 actions for routine checks and 1,000 seeds × 1,000 actions for the extended profile. Vary page size, pool size, token budget and running limits. Generate valid operations alongside deliberate invalid events. The independent model tracks expected outputs and owners from the event history. Compare with actual per-page references, request positions and cache links. Counting totals alone could miss two requests writing the same slot.

- At most one batch is outstanding. Positions advance once per matching successful completion. Duplicate results have no effect. A live decode request has `confirmed = prompt length + generated length − 1`.
- Check the token budget, admission commitments, nonoverlapping writes, immutable shared pages, valid cache ancestors and the identity `free + active + cache-only = total`. A failed or uncertain batch cannot publish samples or new prefixes.
- Stop arrivals and fault injection, release held work, and drain outputs. Within a step bound derived from remaining prompt and generation work, every accepted request must terminate exactly once. No active pages, commitments or pins may remain. Cached pages may remain until eviction. Force a full-pool allocation to prove reuse.

**Numerical cases.** Use prompt lengths 1, 7/8/9, 63/64/65, 512, 1,024 and 2,047. The current server uses eight-token pages, a 64-position budget and a 2,048-token context. Check 2,047 + 1 as an exact fit and reject 2,047 + 2 under that same limit. Include natural EOS, repeated prefixes, unequal lengths and reordered peers. Only combine requests that fit the pool. For example, a warm 65-token prompt with eight cached pages must compute one position and produce the same output as the cold run.

Require exact greedy IDs and terminal reasons on the fixed corpus. At selected prefill and decode positions, compare finite logits for reference top candidates on identical input prefixes. Freeze absolute and relative tolerances from independent FP32 reference calibration before evaluating the paged path. On a difference report the first position, top-two margin, candidate scores and batch layout. Never loosen tolerances to pass a failing backend. No extra readback in ordinary serving.

**Failures.** A rejected dispatch rolls back only its new allocations. An unresolved device holds pins and blocks further dispatch. After safe synchronization fail affected requests once. If safety cannot be established, stop that driver and discard its state. Use gates with timeouts for cancellation before admission, during submitted work and before publication. Verify that a healthy peer continues when safe. Keep injected statuses separate from hardware observations. Physical device resets are outside M5.

## Benchmark protocol

Use release builds, the same pinned snapshot and fixed seeds. Measure model startup separately. Warm up with unrelated prompts. For paired cache tests, time the first access to each distinct prefix and its primed replay separately. Do not count later hits as cold samples. Record realized lengths, early EOS and admission limits. Keep the same offered requests across pairs. Compare instrumentation on and off at one fixed load to quantify overhead.

| Question | Controlled comparison |
| --- | --- |
| What does paging cost? | Contiguous versus paged Metal, embedded, one sequence, identical prompt and output limits, cache off. |
| What does batching gain? | Paged Metal with one versus eight running slots, same mixed workload and cache setting. Sweep client concurrency 1, 2, 4, 8, 16 and 32. |
| When does reuse help? | Cache off, cold and primed with 0%, 50% and 90% shared prefixes rounded down to complete pages. Report actual reused positions. |
| When does serving saturate? | Fixed arrival rates below, near and above measured capacity. Bound outstanding work, count missed sends and rejections, and measure prefill wait during sustained decode. |

Run one-factor comparisons instead of a full Cartesian product. Start with 32/128/512-token prompts and 16/64-token output caps. Run a short smoke profile first. For published comparisons, use three independent 60-second windows per selected operating point after warm-up. Report sample counts and run-to-run spread. Flag p99 as insufficient below 1,000 observations per metric and profile. Extend selected runs if needed.

Measure client time to first token from send to first token event, first-to-second gap, subsequent inter-token gaps and end-to-end time through the terminal event. Report p50/p95/p99, completed requests/s, delivered output tokens/s, rejection, error and cancellation rates. Count failed attempts separately from successful latency samples. Use monotonic clocks within each process. Report CPU scheduling time, host forward time, peak pages, cache hit positions, evictions and queue times. Label GPU execution time only when measured with device events. Simulator rates describe control-plane work. Compare GPU performance only on matching hardware and builds.

## Reliability and exit decision

Proposed soak profiles are a 60-minute Linux run with simulated inference and real HTTP clients, and a 15-minute Metal run with real inference. Use five-minute load-and-drain epochs with the final 60 seconds reserved for draining. Sample process memory, queue depths, page ownership, cache size and completed work. Stop on a panic, unsafe reuse, unexpected outcome, missed drain deadline or loss of progress under runnable work. Check resident memory after warm-up at equivalent drained states. Investigate sustained growth across three epochs with a repeat run and allocation evidence. A stable allocator high-water mark alone does not prove leak freedom.

M5 is complete when the required scenarios pass, accounting reconciles, no unexplained resource growth remains and another developer can reproduce the report. Publish measured tradeoffs even when batching or caching loses. Set future performance targets from this baseline. A reproducible correctness failure blocks completion and gets a regression case. Changes to serving semantics, scheduling or recovery policy require separate review.
