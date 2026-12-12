---
name: rust-llm-engine-development
description: Implement or change scheduling, KV ownership, model loading, inference backends or streaming in rust-llm-engine. Use for engine features, bug fixes and backend dependency upgrades to select regression cases and verify safety and latency.
---

# Rust LLM engine development

Start at the repository root. Follow AGENTS.md for design approval. Read the relevant [single-process invariants](../../../docs/designs/2026-12-12-single-process-mode.md#invariants-and-how-to-check-them). Trace a request through the changed boundary, name who owns its resources and identify the last point that can still fail before state becomes visible. Choose the applicable checks below. When fixing a bug, first demonstrate the broken behavior or document why a controlled substitute is needed.

## Device execution and scheduling

- Inspect the locked dependency implementation when changing submission, readback or synchronization. Trace intermediate flushes, implicit readback waits, initialization and prefill without logits. The [Candle patch](../../../vendor/candle-core/README.md) covers all four. Verify the effective dependency with `cargo +stable tree --locked --features server -i candle-core` after dependency changes.
- Exercise an early failed buffer followed by a successful tail, a failed tail and unresolved work. Hold pages until safe synchronization. Only one matching, successful completion may advance confirmed positions, publish prompt pages or emit output. A sampled token becomes input on the next decode step.
- Test cancellation on both sides of submission. Use a bounded shared event or channel to establish the order. Always release the gate on timeout. A cancellation after synchronous dispatch returns checks accounting only. Verify the peer's reference tokens, suppressed cancelled output and eventual reuse. See [Metal statuses](../../../tests/metal_completion.rs) and [GPU cases](../../../tests/paged.rs).

## Prefix sharing and capacity

- Distinguish logical admission commitments from distinct physical pages. Check that free, cache-only and active pages sum to capacity after each step. Include partial reservation rollback, cancellation, eviction and late completion.
- Race two cold prompts with identical first pages and different complete suffixes. Repeat each immediately. Inspect actual position ranges and immutable shared mappings. Leave at least one prompt position to sample. Force exact-capacity allocation while a private copy keeps a descendant live under a cache-only ancestor. Only return a page after request, batch and cache owners release it. See [prefix regressions](../../../tests/prefix.rs).

## Streaming and model changes

- Keep blocking preprocessing off the driver and async executor. Bound both running and queued work. Hold the workers, disconnect a caller, saturate intake, and prove ongoing decode advances before releasing workers. Check queue-full responses, slow readers and disconnect cleanup in [server tests](../../../src/bin/server/socket_tests.rs).
- Compare token gaps with and without a rejected prompt burst using [the loopback test](../../../tests/serving.py). Keep the build profile, model and machine fixed. Distinguish tokenizer queue, encode, driver queue and engine wait time. Report measured timing separately from deterministic progress assertions.
- For a new snapshot, verify asset identities against the intended upstream revision before updating digests. Hash the bytes that are parsed. Test mixed assets and rerun greedy reference cases for contiguous, mixed and warm execution. Keep weights outside Git.

## Verification

Run relevant targeted tests, then `cargo +stable fmt --check` and `cargo +stable test --locked`. For model or serving changes, use the [README commands](../../../README.md#serve-streaming-requests) on Metal with MODEL_DIR set. Record actual test counts, skipped cases, device and build profile. Separate simulated failure statuses from real hardware evidence. If a device or snapshot is unavailable, identify the unverified path.
