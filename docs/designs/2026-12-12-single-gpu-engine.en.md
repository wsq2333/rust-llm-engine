# High-level design for a single-GPU Rust LLM inference engine

**Status** Awaiting review · **Date** 2026-12-12 · **Estimated reading time** 7 minutes  
**Design baseline** Empty local main branch. Requirements come from the single-GPU engine specification supplied for this project. [Repository](https://github.com/wsq2333/rust-llm-engine) · [Chinese version](2026-12-12-single-gpu-engine.md)

## Scope and first end-to-end scenario

One process serves one fixed model on one GPU using greedy decoding. The Rust library accepts concurrent submissions and cancellations. A local CLI streams generated tokens and lets developers replay experiments. HTTP streaming follows in the serving milestone. Multi-GPU execution, quantization, KV offload, speculative decoding, and full OpenAI API compatibility are outside the initial scope.

Consider three requests. A is decoding when B finishes. Waiting request C joins the next iteration and reuses complete prompt pages shared with A. The client then cancels C. A single trace should show when C entered the batch, how many prefill positions it skipped, when the device finished accessing its pages, and which pages A or the cache still holds.

## Components and ownership

Start with one Cargo package containing a library and a CLI binary. The simulator and GPU backend use the same engine loop so that scheduling decisions tested on the CPU carry over to the device.

| Component | Owns | Contract |
| --- | --- | --- |
| Request interface | Tokenizer, bounded input queue, bounded per-request output channels | Check context and output limits. Reject submissions immediately when the queue is full. Return a handle for streaming tokens, observing the termination reason, and cancelling. |
| EngineCore | Request table, waiting queue, in-flight batch | Apply submissions, cancellations, and device completions. Only EngineCore advances request progress or marks a request terminal. |
| Scheduler | Per-iteration token budget, running-request limit, scheduling policy | Build work items from confirmed progress. Each identifies a request, absolute position range, block table, write slots, and sampling positions. |
| KV management | BlockPool page accounting, PrefixCache radix tree and eviction order | Use distinct RequestId, BatchId, and BlockId types. Account for admission commitments, reserve physical pages, publish reusable pages, and release references. |
| ModelBackend | Weights, device KV tensors, device completion evidence | Accept an immutable BatchPlan. Return the batch ID, completion status, and greedy tokens for the requested positions. |

The request interface can accept commands while the GPU runs. EngineCore serializes state changes at iteration boundaries and allows at most one batch in flight. Each write or release has a single commit point. A cancellation can therefore take up to the remaining execution time of the current iteration to reach that boundary.

## One scheduling iteration

1. **Settle the previous batch.** Consume its completion once by batch ID. Apply pending cancellations before publishing output. On success, advance the computed positions. A newly sampled token can be emitted immediately, but its own KV is produced when the model consumes it on the next forward pass. End-of-sequence and output limits use the same termination path. Cancel a persistently blocked output stream and expose its terminal status through the request handle so other streams can progress.
2. **Admit and select requests.** Round each request’s maximum allowed final length up to whole pages. The sum of active commitments must fit the pool, even if two requests count the same shared page toward their respective commitments. Reject a request that exceeds the entire pool. Queue one that fits once capacity becomes available. Schedule one input position per active decode, then spend the remaining token budget on prefill chunks in arrival order. Cap the running-request count at the iteration token budget so every active decode can advance. Measure prefill wait time under sustained decode load.
3. **Reserve and dispatch.** Allocate physical pages as new positions require them, evicting cache-only pages when necessary. Dispatch once all reservations for the batch succeed. Sample only at the final prefill position of a prompt and at ordinary decode positions. Attention stays within each sequence, using its own positions and valid history length.
4. **Handle failure or idle time.** Roll back this iteration’s reservations if dispatch has not occurred. If a dispatched batch has unknown completion status, suspend dispatch and page reuse until device synchronization establishes completion. If the device cannot recover, terminate affected requests, rebuild the backend, and discard the old device’s pool and prefix index. An idle engine waits for an event.

## Page sharing and reclamation

For page size P, token position i uses block-table entry ⌊i/P⌋ and offset i mod P. Running requests, the prefix cache, and in-flight batches hold independent references. Cancellation drops the request reference. Eviction drops the cache reference. Device completion releases the batch reference. Only a page with zero references can be reassigned.

The radix tree indexes token IDs in whole-page units under a fixed model, tokenizer, and inference configuration. Publish a full page only after the device confirms its contents. Shared pages are read-only. Each partial tail page has one writer.

For a prompt of length L > 0, reuse at most P × ⌊(L−1)/P⌋ positions. This leaves input to run through the model for the first output logits. For example, if P = 4 and all eight prompt tokens match, reuse the first four and recompute the final four. For empty input, insert a beginning-of-sequence token if the model specifies one, or return an input error.

Evict reclaimable leaves first to preserve searchable prefixes. Count each physical page once as free, held by an active request or in-flight batch, or held only by the cache. These counts must sum to the pool size. Track logical admission commitments separately.

## Milestones and acceptance evidence

| Stage | Deliverable | Evidence required |
| --- | --- | --- |
| M1 · Scheduling simulator | Build the library and CLI skeleton, a backend with controllable completion timing, request state, token budgets, page commitments and references, and iteration traces. | Replay B finishing and C joining while A decodes. Cover multi-iteration prefill, over-capacity rejection, reservation failure, duplicate completion, and cancellation during execution. Check token budgets and page accounting after each iteration. |
| M2 · Model baseline, depends on M1’s backend contract | Select a small decoder-only checkpoint with full causal attention. Pin model and tokenizer revisions, dtype, GPU, and driver. Evaluate Candle first. Stream single-request generation with contiguous KV through the CLI. | Compare token IDs against an independent reference using the same model. Cover EOS, context boundaries, and output limits. Record input and output IDs, environment, and baseline performance. |
| M3 · Device batching and paging, depends on M1 and M2 | Prove block-table reads and writes across physically noncontiguous pages on the target device, then integrate mixed prefill and decode. Scope a dedicated paged-attention operator if backend support is insufficient. | At least two requests of different lengths share a device forward pass. Device traces and the operator path confirm cross-page reads without concatenating each request’s full KV history. Compare output with M2 and inspect per-position logits to diagnose differences. |
| M4 · Prefix sharing and serving, depends on M3 | Implement the whole-page index, eviction, HTTP streaming, disconnect cancellation, and overload handling. | Cold and warm runs produce identical output, and the warm run computes fewer prefill positions. Replay the end-to-end scenario, including full-page matches, slow consumers, and cancellation and eviction while pages are shared. |

Select an available GPU and model revision before M2. The M3 cross-page experiment determines whether the target backend can consume block tables directly before work proceeds on full batching.

## Performance evaluation

Measure time to first token at the client, the first-to-second token gap, and subsequent inter-token gaps. Report p50, p95, p99, throughput, error rate, and cancellation rate. Inside the engine, record queue time, CPU scheduling time, planned positions per iteration, and actual device batch size. Use device events for GPU execution timing. Track prefix-hit positions, computed prefill positions, peak physical page usage, evictions, and index memory. Keep request IDs in traces and use bounded dimensions for aggregate metrics.

Hold model, GPU, dtype, sequence-length distribution, and arrival rate fixed. Compare sequential and batched requests, contiguous and paged KV, and cold and warm caches. Under saturated decode, measure prefill wait time. Under conservative admission, measure queueing alongside idle pages. Set latency and throughput targets after collecting the M2 baseline.

## Decision requested

Approve the component boundaries, single in-flight batch, conservative admission policy, and implementation of M1. M1 is complete when the scheduling and page-lifetime checks can be replayed. M2 through M4 describe subsequent milestones.
