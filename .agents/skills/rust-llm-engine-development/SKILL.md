---
name: rust-llm-engine-development
description: Implement or change scheduling, KV ownership, model loading, inference backends or streaming in rust-llm-engine. Use for engine features, bug fixes and backend dependency upgrades to select regression cases and verify safety and latency.
---

# Rust LLM engine development

Start at the repository root. Follow AGENTS.md for design approval. Read the relevant [single-process invariants](../../../docs/designs/2026-12-12-single-process-mode.md#invariants-and-how-to-check-them). Trace a request through the changed boundary, name who owns its resources and identify the last point that can still fail before state becomes visible. Choose the applicable checks below. When fixing a bug, first demonstrate the broken behavior or document why a controlled substitute is needed.

## Device execution and scheduling

- Inspect the locked dependency implementation when changing submission, readback or synchronization. Trace intermediate flushes, implicit readback waits, initialization and prefill without logits. The [Candle patch](../../../vendor/candle-core/README.md) covers all four. After dependency changes, inspect the effective dependency on Linux with `cargo tree --locked --features model -i candle-core`. Check the Metal graph when running device validation.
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

Use the Linux development host for every GPU-independent check, including compilation, formatting, Clippy, simulator tests and CPU inference. Keep the SSH destination in this checkout's local Git configuration. Resolve it from the repository root before connecting.

```sh
host=$(git config --local --get rustllm.linuxHost) || exit 1
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "$host" 'uname -sm; rustc --version; cargo --version'
```

For a fresh checkout without this setting, use the user's supplied SSH target if available. Never commit host details or private keys. If access fails, diagnose the remote issue and report blocked checks. Do not switch to Apple hardware for CPU-only work.

1. Use an isolated directory on the host. Transfer the exact source under test, including the lockfile, vendored dependencies and any new or modified inputs. For a clean committed revision, stream `git archive HEAD Cargo.toml Cargo.lock src tests vendor/candle-core` over SSH to `tar -xf -` in that directory. For pending edits, transfer reviewed working-tree inputs instead. Exclude secrets, Git metadata, local build output and model weights from the source archive. For CPU inference, provision only the pinned public snapshot separately, verifying asset hashes before use. Clean up only the temporary directory created for this run.
2. Run the following commands **inside the remote source directory** with the host's default Rust toolchain, plus targeted cases for the change.

```sh
cargo fmt --check
cargo build --locked
cargo clippy --locked --all-targets --no-deps -- -D warnings
cargo test --locked
```

3. For CPU model changes, add `cargo test --locked --features model`. Run the ignored reference test with `--features model --test model -- --ignored` only when the pinned snapshot is available on Linux and MODEL_DIR is set. Report skipped fixtures explicitly.
4. The current `server` feature enables `metal`, including for its mock socket tests. For GPU-independent changes, use Linux-compatible coverage and flag any inaccessible tests. If a temporary Linux harness isolates mock tests from Metal dependencies, identify the omitted code and report its results separately from the standard suite. Only use the [Metal verification commands](../../../README.md#serve-streaming-requests) on Apple hardware when the change requires real GPU behavior, such as kernel correctness or device synchronization.

Report the host platform, revision or pending edits tested, features, pass counts and remaining gaps. Distinguish injected failures from real hardware evidence.
