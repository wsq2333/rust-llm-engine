# Inference reliability after M4

**Status** Approved and verified on 2026-12-12 · **Date** 2026-12-12 · **Baseline** `main` at `55b108c` · **Reading time** about five minutes

This addresses the [M2–M4 review](https://github.com/wsq2333/rust-llm-engine/compare/c22c0a6...55b108c) and preserves the [single-process invariants](2026-12-12-single-process-mode.md#invariants-and-how-to-check-them). Deliver the fixes, regression tests and development skill in one local commit. Keep one engine owner, one outstanding batch, the existing Rust package and the HTTP generation and streaming formats. Separate worker processes, overlapping GPU batches and a full latency dashboard remain future work.

## 1. Require successful execution before publishing results

Both [contiguous](../../src/model.rs) and [paged](../../src/paged/mod.rs) inference rely on Candle 0.9.1 for synchronization. Its Metal command manager commits intermediate buffers during encoding and replaces the last buffer after waiting. It does not check their final status. A failed first chunk of a long prompt could therefore advance `confirmed` and put unusable KV pages in the shared cache. The review found this path in source. No physical GPU failure was observed.

Use a repository-local Cargo patch for the pinned Candle core. Retain the upstream license, exact source provenance and a short description of the delta. This adds roughly 1.1 MiB of upstream source and requires rechecking the patch on upgrades. The private command manager is the point that sees every submission, including the ones hidden inside tensor readback. Checking only the last application-visible buffer would leave gaps.

Track the buffers submitted since the previous synchronization in queue order. Drain and check all of them at synchronization, including the current buffer. Keep tracking bounded by retiring completed buffers and retaining the first failure until reported. A successful return requires every participating buffer to have completed successfully. Propagate any failure through Candle to `DeviceFailure`, including during logits readback. Use the same check for model initialization before accepting work.

The [core](../../src/engine.rs) must hold the affected plan and pages until device access has stopped. A failed batch emits no samples, advances no live request and publishes no cache entries. Fail affected requests once through the existing recovery path. If safe synchronization cannot be established, stop serving on this engine and discard its device state. Do not replay ambiguous writes. Test an early failed buffer followed by a successful final buffer, a failed final buffer, a successful batch, and a prefill failure with no sampling. Distinguish injected statuses from physical device failures in the results.

## 2. Keep tokenization off the driver

The [HTTP driver](../../src/bin/server.rs) currently runs up to 32 encodes before dispatch. During the review, eight 58 KB prompts that ultimately returned HTTP 400 stretched a live stream's maximum token gap from 15 to 754 ms in a debug build.

Move encoding into bounded CPU work outside the driver and async executor threads. Start with two concurrent encodes and a bounded intake of 32 jobs. Keep permits until CPU work exits, even if the caller disconnects. Pass tokenized requests through the bounded driver channel. Skip abandoned jobs and retain the existing cancellation guard for requests accepted during a disconnect. Saturation returns 429, invalid requests return 400 and a closed driver returns 503. FIFO admission starts at the engine queue, so a short prompt may overtake an earlier long prompt during encoding.

Preserve `queue_micros` as cumulative engine waiting time. Add separate cumulative measurements for time waiting before the engine and time spent encoding, with counts and documented boundaries that include rejected encodes. Keep the server's body and context limits. Prove with a deliberately held tokenizer that an existing decode stream still advances, then repeat the same burst experiment and record the maximum gap. Use a deterministic progress assertion for CI because hardware timing varies.

## 3. Preserve divergent cache branches under pressure

With two-token pages, submit `[1,2,3,4,5]` and `[1,2,6,7,8]` together against an empty cache. [Publication](../../src/prefix.rs) stops at the second physical copy of `[1,2]`. The next B request recomputes positions `2..5`. It should recompute only `4..5`.

Follow the existing canonical node on collision and publish each new complete suffix beneath it. Preserve active requests' physical mappings. A canonical parent can now be cache-only while a child still has an active owner using a private copy of that parent. Prefer cache-only leaves as today. If none can be freed, remove the cache references for a reclaimable ancestor and its indexed descendants, keeping every live request and batch reference intact. This sacrifices some hits under pressure to keep committed work runnable. Test divergent and identical misses, repeated publication, cancellation, exact-capacity eviction and conservation of physical pages.

## 4. Verify cancellation timing and model identity

The [current GPU test](../../tests/paged.rs) cancels after synchronous dispatch returns. Keep that check for batch accounting. Add a Metal test with a shared event holding submitted work. Cancel from a second thread after submission and before releasing the event. Bound the wait and always release the gate on failure. Assert no output for the cancelled request, unchanged peer output, safe page reuse and zero remaining commitments.

Pin SHA-256 digests of `config.json`, `tokenizer.json` and `model.safetensors` to the [SmolLM2 revision used for M2](2026-12-12-m2-m4-implementation.md#m2--single-request-model-baseline). Hash the same bytes consumed by the loaders once at load time. Retain geometry checks. Report the filename and expected revision on mismatch. This adds startup cost and intentionally rejects modified or mixed snapshots, including reserialized files. Exercise each mismatch and rerun the reference cases. Keep model data outside Git.

## 5. Prevent recurrence

Add a versioned English `rust-llm-engine-development` skill under `.agents/skills/` and reference it from [AGENTS.md](../../AGENTS.md) for relevant implementation work. Map each changed subsystem to its invariants, adversarial tests and evidence requirements. Include how to check dependency behavior, resource ownership across cancellation, pressure on queues and cache trees, and model provenance. Preserve the existing design approval rule. Validate skill metadata and exercise its guidance against these regressions.

Run formatting, the default suite, the server suite with ignored model and Metal tests enabled, and the live socket tests. Record actual results and remaining gaps here. Reverting the single commit restores the previous dependency, loader and service behavior. There is no persistent cache migration.

## Investigation record

The three local assets matched the [pinned revision metadata](https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M/revision/93efa2f097d58c2a74874c7e644dbc9b0cee75a2?blobs=true) on 2026-12-12. The weights matched the LFS SHA-256 and both JSON files matched their Git blob IDs. The local Candle package identifies [upstream commit cd96fa8](https://github.com/huggingface/candle/blob/cd96fa80da255e34f7b16b4ff98b6a31d557201b/candle-core/src/metal_backend/device.rs#L61-L89).

**Approval** The user approved all five changes together on 2026-12-12, including the local Candle patch and strict snapshot checks.

## Verification on 2026-12-12

The [development skill](../../.agents/skills/rust-llm-engine-development/SKILL.md) passed the skill validator. The dependency tree resolved one shared local Candle core for the engine, Candle NN and Candle Transformers. The patch retains at most 32 submitted buffers, retires completed work during encoding and preserves failures through synchronization. The local patch must also be applied by a downstream Cargo workspace root. The debug profile optimizes SHA-256 to reduce model load time.

The default suite passed 16 tests. The full server suite passed 26 tests with ignored cases enabled on the local Apple M5. Formatting and project Clippy checks passed. Vendored Candle still emits upstream deprecation and lifetime warnings. Cargo also reports a future compatibility warning for `block 0.1.6`.

- [Completion tests](../../tests/metal_completion.rs) injected Metal statuses, including an earlier failed buffer and a successful tail. A failed prefill held pages through an unsuccessful synchronization and never published KV. No physical device failure was induced.
- [Prefix tests](../../tests/prefix.rs) reproduced two cached pages before the change and three after it. Immediately repeating either branch now executes only position 4. A seven-page pool served an exact fit with a live child under an evictable parent.
- The [Metal shared-event test](../../tests/paged.rs) cancelled a request after device submission and before releasing the GPU gate. The peer produced both expected tokens. A subsequent request used the full pool. All three altered model assets were rejected independently and the pinned model retained reference parity.
- The [held-worker test](../../src/bin/server/socket_tests.rs) filled both workers and 32 waiting slots. An existing stream completed while both encodes remained blocked. The [loopback test](../../tests/serving.py) repeated the eight-prompt burst in two debug runs. Maximum gaps were 15.0 and 14.2 ms without the burst and 15.2 and 13.8 ms with it, compared with the earlier 754 ms stall. These are local observations. The deterministic test checks progress independently of timing.
- Both socket runs computed 13 cold and 5 warm positions, accepted 33 requests, rejected 7 with HTTP 429 and cancelled all 33 disconnected requests.
