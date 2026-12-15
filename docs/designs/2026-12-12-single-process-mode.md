# Single-process engine design

**Status** M1–M4 implemented and verified · **Date** 2026-12-12 · **Design baseline** main at `3093438` · **Reading time** About seven minutes

The [project architecture](../../README.md#architecture) shows the deployment boundaries. The [high-level design](2026-12-12-single-gpu-engine.en.md) describes the four milestones. The [M1 implementation tasks](2026-12-12-m1-scheduling-simulator.md#implementation-tasks-in-dependency-order) build the first executable version of the loop described here.

## Goals

Let concurrent callers stream greedy output from one fixed model on one GPU. A new prompt can join while another request is decoding. Each request must see its own causal history, regardless of batch composition, physical page placement, or reuse of an identical prefix. Cancellation must stop further token publication while allowing outstanding device reads to finish safely.

M1 proves scheduling and ownership using token IDs and scripted completions on a CPU. M2 establishes a contiguous-KV reference for real model output. [M6 Phase A](../benchmarks/m6-cuda-validation.md) verified that same single-sequence path on a CUDA T4. M3 uses that reference to check mixed batches and paged KV on the GPU. M4 adds prefix reuse and HTTP streaming in the same process. The proposed standalone API server and worker processes are a future deployment option.

## Execution and ownership

### Cargo packaging and entry points

| Stage | Package layout | Who drives the engine |
| --- | --- | --- |
| M1 embedded use and replay | One Cargo package with the library in `src/lib.rs` and the `replay` binary in `src/main.rs`. | The embedding application or replay driver submits commands and advances the engine loop. |
| M4 standalone HTTP serving | The package provides `src/bin/server.rs` and `src/bin/replay.rs`. The replay binary retains its original name. | The server owns startup, shutdown, and the event loop. Its HTTP layer translates submissions, disconnects, and output events into library calls and streamed responses. |

Both entry points use the library’s scheduling, cancellation, and KV ownership rules. Multiple binaries can share one package for as long as their deployment and build requirements fit.

Split out a workspace member when a component needs independent deployment or a distinct set of build dependencies. For example, a separately deployed worker could own the GPU runtime dependencies while the API server builds with only the request and streaming dependencies. Before moving execution across processes, define the messages for dispatch, cancellation, and completion, including which acknowledgement permits KV page reuse. Extract the component that meets the criterion and keep the shared engine library available to embedded callers.

### Engine loop

One Cargo package provides a library and CLI. The request interface accepts commands while a batch runs. A single EngineCore event loop owns mutable request and pool state. The scheduler reads a snapshot and selects work. The core asks the pool to reserve pages, builds the final plan, and calls the backend. The backend owns execution and signals when its last access to the batch has finished. This division works with an explicitly stepped M1 simulator and with asynchronous device completion.

**Prefill** consumes prompt positions and builds their attention keys and values (KV). A long prompt can span iterations. **Decode** consumes the previous sample, appends its KV, and produces one new sample. **Continuous batching** means membership can change at every completed iteration. The scheduler gives each active decode one position, then spends the remaining budget on prefill in FIFO order. Saturated decode can delay prefill; queue time makes this tradeoff observable.

## Proposed Rust data model

These are proposed types and fields. Page IDs identify metadata on the CPU. The backend owns the corresponding tensors on the Metal paged path.

| Type and owner | Main fields and meaning | Introduced |
| --- | --- | --- |
| `EngineConfig`, core | Context limit, iteration token budget, running and waiting limits, per-request output capacity, page size and page count. Validate positive limits and require running limit ≤ token budget. | M1 task 1 |
| `RequestId`, `BatchId`, `BlockId` | Distinct Rust newtypes. Request and batch IDs remain unique across delayed events within the engine’s lifetime. A block ID becomes reusable after its final reference is released. | M1 tasks 1–2 |
| `RequestSpec`, `RequestHandle`, interface | Submission carries prompt token IDs and generation limit. A handle exposes an ordered token stream, terminal reason, and cancellation. Terminal status remains observable even when the token channel is full. | M1 task 1 |
| `RequestState`, core | ID, prompt, generation limit, phase, confirmed position count, generated tokens, logical commitment, ordered block table, output handle state. Phases are waiting, prefill, decode, terminal. A waiting request has no page commitment. | M1 tasks 1, 5 |
| `BlockPool`, core | Free block IDs, per-page request and batch references, and logical committed capacity. A reservation records provisional page assignments so a partial failure can undo the entire plan. M4 adds cache references. | M1 task 2 |
| `WorkItem`, `BatchPlan`, core → backend | Plan ID and an ordered item per scheduled request. Each item specifies phase, absolute half-open position range, corresponding input IDs, readable history length, logical-to-physical block table, write slots, and whether to sample at the last position. | M1 tasks 3–4 |
| `InFlightBatch`, core | Accepted plan and pins for all pages it may read or write, including history pages. Retain these independently of request handles. | M1 tasks 4–5 |
| `BatchCompletion`, backend → core | Batch ID, execution outcome, and sampled token keyed by request ID for each sampling item. The core checks identity and result shape before committing. | M1 tasks 4–5 |
| `TraceEvent`, replay driver | Iteration, request and batch IDs, position ranges, output or terminal events, and page acquisitions/releases. Ordered events allow an exact replay. | M1 task 6 |
| `PrefixCache`, core | A radix tree keyed by complete pages of token IDs within one model, tokenizer, and inference configuration. Entries hold block IDs and participate in eviction. | M4 |

## One batch from selection to commit

1. **Admit.** Validate prompt length plus generation limit using checked arithmetic. With page size P, charge ceil((prompt length + generation limit) / P) pages. Reject a request that cannot fit by itself. Otherwise wait if the pool commitment or running slots are exhausted. A bounded waiting queue reports overload at submission.
2. **Select and reserve.** Choose work from confirmed positions. For input position i, look up block_table[⌊i/P⌋] and write slot i mod P. Allocate missing pages and pin the full read/write set. On a partial reservation failure or a definite rejection before backend acceptance, undo provisional changes. Previously confirmed KV and progress are still valid.
3. **Execute.** Submit the immutable plan. Each sequence attends only to its own preceding positions and current position. Only the final prompt chunk or a decode item requests a sample. The simulator can hold the batch in flight while commands arrive.
4. **Commit.** At the completion boundary, apply pending cancellations before publishing samples. For a successful matching result, advance live requests by their computed input counts, append sampled tokens, and terminate on EOS or generation limit. Release batch pins after confirmed execution. If an output queue is full, M1 terminates that slow request and records the reason on its handle.
5. **Recover.** Ignore duplicate or stale completions. If execution status is uncertain, stop dispatch and page reuse until synchronization establishes that access has ended. Fail affected live requests and discard unconfirmed writes. If device recovery requires a fresh backend, invalidate all request mappings and cache entries tied to the old device before resuming.

## Invariants and how to check them

| Invariant | Observable check |
| --- | --- |
| **Single commit authority.** Only EngineCore advances confirmed progress. At most one batch is in flight, and each accepted completion changes state at most once. | Hold a batch and deliver its completion twice. The second event changes neither progress, tokens, nor page counts. |
| **Computed positions and output tokens have different lifetimes.** For a live request in decode immediately after a successful sample, confirmed positions = prompt length + generated token count − 1. | With prompt [a, b, c], prefill [a, b] emits nothing. Consuming c emits x with three positions confirmed. Consuming x emits y with four confirmed. |
| **Work and memory are bounded.** Sum of input range lengths ≤ token budget. Total admission commitments ≤ pool capacity. Each distinct physical page is free or held, including provisional reservations. | Assert all three conditions after each replay step, including rollback. Count a multiply referenced physical page once. |
| **Request completion and memory reclamation are independent.** A request terminates once. After cancellation takes effect, it publishes no more tokens. A page can be reassigned only when request, batch, reservation, and cache ownership are all gone. | Cancel C while its final prompt chunk is in flight. Check that C emits nothing further, the batch can still access its pages, and A continues decoding. |
| **Batch membership preserves sequence semantics.** Per-request causal bounds and write slots isolate different sequences. Shared pages are immutable; a partially written tail has one writer. | In M3 compare mixed-length batched output with the M2 reference across a page boundary. In M4 repeat with cold and warm prefixes. |
| **Prefix hits represent confirmed computation.** Only publish complete, successfully written pages. For a nonempty prompt, the effective hit is strictly shorter than the prompt so the backend can produce first-token logits. | With page size four and an eight-token prompt fully present in cache, reuse the first page and execute the second. Eviction drops only the cache reference. |

## Review and verification

The [four-iteration A/B/C replay and M1 verification](2026-12-12-m1-scheduling-simulator.md#worked-acceptance-scenario) cover slot reuse, mixed prefill/decode, cancellation during execution, and final reclamation. The [M2–M4 verification results](2026-12-12-m2-m4-implementation.md#m2-verification) cover reference token IDs, a Metal device capture, cache ownership and streaming socket behavior.
