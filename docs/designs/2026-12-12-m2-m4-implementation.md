# M2–M4 implementation and acceptance

**Status** M2–M4 approved and verified on 2026-12-12 · **Date** 2026-12-12 · **Baseline** main at `c22c0a6` · **Reading time** Four minutes

Build on the [single-process design](2026-12-12-single-process-mode.md). Deliver exactly one implementation commit per milestone in dependency order. Include each milestone’s tests, usage, and measured acceptance evidence in its commit. Keep the existing Cargo package, embedding API for the simulator, and replay command usable at every commit.

## M2 · Single-request model baseline

Use the local Apple M5 GPU as the first device target. System Profiler reports Metal support; executing a Candle forward pass on this device remains an implementation check. Use FP32 for the initial numerical baseline and pin weights, tokenizer, config and EOS to revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Load assets from an explicit local snapshot. Record dependency versions in the lockfile and model provenance with the reference outputs. [SmolLM2-135M snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [Candle](https://github.com/huggingface/candle)

Today EngineCore stores SimBackend directly and submission requires scripted output. Extract the execution contract around batch submission, completion and resource release. Keep scripted samples and fault injection in the simulator adapter. Add a model submission path that accepts prompt token IDs, and a generation CLI that tokenizes text, drains the request handle and incrementally decodes its output. Use one active sequence and contiguous per-layer KV for this baseline. Keep resources reachable by submitted work until the device confirms their release is safe.

Compare fixed prompts against independent Hugging Face Transformers greedy generation with the same input IDs, dtype and special-token policy. Record token IDs, environment, time to first token and decode throughput after warm-up. Exercise EOS, the output limit, exact context fit and overflow. Keep small reference fixtures in Git and model weights outside it.

## M3 · Mixed GPU batches and paged attention

Keep M2 as the contiguous reference. Pack the new input positions from one scheduler plan into a shared forward pass. Supply sequence IDs, absolute positions, valid causal lengths, block tables and write slots. Projections operate on packed rows. Scatter new K/V into per-layer physical pages, then run attention over only the pages and positions visible to each query. Sample just the rows designated by the plan.

First validate a Metal attention operation against contiguous attention with deliberately nonconsecutive physical pages. Use a dedicated Metal kernel if the backend lacks the required operation. Exercise unequal prompt lengths, page crossings, and a decode row beside a chunked prefill. Compare greedy tokens with M2 and inspect the first divergent logits on mismatch. Record device trace evidence of multiple requests in one forward pass and direct block-table access without assembling each sequence’s full history. Run the M1 rollback and cancellation suite alongside the GPU checks.

## M4 · Shared prefixes and HTTP streaming

Replace the pool’s single-request ownership flag with request reference counts. Track cache ownership and pin each distinct physical page once per in-flight batch. A radix tree scoped to the model snapshot and execution configuration indexes confirmed complete prompt pages. Acquire references on lookup, leave at least one prompt position to execute, and keep partial tails private. On concurrent identical misses, retain one canonical cache entry and preserve existing request mappings until their owners release them. Evict cache-only leaves under pressure. Track unique physical pages separately from conservative per-request commitments.

Add a second binary for the in-process HTTP server and retain the replay binary name. A bounded command queue feeds one engine driver. A streaming generation endpoint accepts prompt text and a generation limit and returns ordered token and terminal events over SSE. Disconnect initiates cancellation, full admission queues return HTTP 429, and a stalled output stream cannot block the engine driver. Record prefix-hit and computed-prefill positions, queue time, batch size and page usage.

Verify identical cold and warm output with strictly fewer computed prefill positions on the warm request. Replay A/B/C with shared pages, cancel C during execution, apply eviction pressure, and confirm A completes and pages are recycled only after the final owner releases them. Exercise HTTP streaming, disconnect, overload and slow consumption through the server socket.

## Commit sequence

1. Commit M2 after independent reference and device baseline checks pass.
2. Commit M3 after mixed-batch parity and device paging evidence pass.
3. Commit M4 after cache ownership and end-to-end HTTP checks pass.

Approval covers all three commits. Measurements below were taken on the local M5.

### M2 verification

The Metal backend matched all 30 generated IDs across four independent Transformers fixtures, including a natural EOS. Exact context fit and one-token overflow passed. On an Apple M5 with macOS 26.2 (25C56), Candle 0.9.1 and FP32, a warm debug build measured 11.20–12.25 ms from tokenized submission to first token and 87.20–96.73 decode tokens/s on these short prompts. The first cold submission took 3.20 s. These measurements exclude weight loading and tokenization. [Inputs and reference outputs](../../tests/fixtures/smollm2-135m.json)

### M3 verification

On the same M5, the GPU operator read physical pages 3 and 0 and returned the expected causal means of 1, 2 and 4. Four mixed-length requests matched all 30 M2 reference IDs and returned all 32 pool pages. Batch 2 packed one decode row and three prefill rows from two requests. Its Metal capture recorded 30 labeled KV scatter encoders and 30 paged attention encoders in the unsorted device capture, one pair per model layer. The attention kernel reads each history position through the row's block table. [Kernel](../../src/paged/attention.metal) · [Reproduction test](../../tests/paged.rs)

### M4 verification

The real-model HTTP test computed 13 prompt positions cold and 5 warm, reused 8 positions, and returned identical token IDs. Of 40 concurrent long requests, 33 were accepted and 7 received HTTP 429. Disconnecting the accepted clients cancelled 33 requests and returned active pages and commitments to zero. A separate socket test stalled a large output stream while a healthy stream reached its length limit.

The GPU A/B/C test filled the cache, shared two physical pages, and forced an eviction while C joined A. Cancelling C retained the batch pins until completion. A produced the four expected M2 tokens. The complete Rust suite passed 18 tests with the Metal tests explicitly enabled. [GPU scenarios](../../tests/paged.rs) · [Socket acceptance test](../../tests/serving.py)
