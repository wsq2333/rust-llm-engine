# rust-llm-engine

A single-process Rust engine for streaming greedy generation from SmolLM2-135M. The contiguous FP32 backend runs on CPU, Metal and CUDA, with CUDA correctness verified on a Colab Tesla T4. On Apple Silicon, the engine batches prefill and decode on one Metal GPU and shares complete KV pages across requests with common prompt prefixes.

The crate exposes an embedded library, a deterministic CPU replay, a contiguous-KV reference CLI, and an HTTP streaming server. [Verification by platform](#verification-by-platform) · [M2–M4 results](docs/designs/2026-12-12-m2-m4-implementation.md#m2-verification) · [M5 Linux results](docs/benchmarks/m5-baseline.md) · [M6 T4 results](docs/benchmarks/m6-cuda-validation.md)

## Run the simulator

With stable Rust installed, run the built-in replay and regression suite from the repository root.

```sh
cargo run --locked --bin replay -- abc
cargo test --locked
```

The trace shows B finishing in iteration 2 and C joining A in iteration 3. In iteration 4, cancellation stops C's output while its pages remain pinned. Completion releases the remaining pages. The final line reads `free_pages=8 committed_pages=0`.

The library exposes a manually stepped `EngineCore`. Submit token IDs and a sample script, call `dispatch`, and pass the simulator's `completion` to `complete` when the batch should finish. Request handles support cancellation and bounded token streams. An exhausted script produces EOS. Use `drain_trace` to consume recorded events between steps.

## Architecture

### Single-process engine

The [single-process design](docs/designs/2026-12-12-single-process-mode.md) defines component ownership, core data structures, and correctness invariants. The [M1 task breakdown](docs/designs/2026-12-12-m1-scheduling-simulator.md) maps the simulator to implementation and acceptance tests.

Each engine instance runs in one Rust process and owns one backend. The driver submits requests and advances the engine. The scheduler selects work for each iteration. Prefill builds the prompt's KV state and decode extends it one position at a time.

```mermaid
flowchart TD
    embed["Embedded Rust caller"]
    cli["CLI · replay or generate"]
    http["HTTP server · tokenizer workers and SSE"]
    embed <--> api["Request interface · submit, cancel, stream"]
    cli <--> api
    http <--> api
    api <--> core["EngineCore · request state and one in-flight batch"]
    core <-->|"select work"| sched["Scheduler<br/>Decode and prefill"]
    core -->|"BatchPlan"| backend["ModelBackend"]
    backend -->|"BatchCompletion"| core
    core <-->|"reserve and release"| kv["BlockPool<br/>Optional PrefixCache"]
    backend --> sim["SimBackend<br/>Scripted CPU replay"]
    backend --> refkv["ContiguousBackend<br/>One FP32 sequence"]
    backend --> paged["PagedBackend<br/>Mixed batches and prefix reuse"]
    refkv --> cpu["CPU"]
    refkv --> cuda["CUDA · T4 verified"]
    refkv --> metal["Metal"]
    paged --> metal
```

The three backend branches are alternatives. `replay` uses the simulator, `generate` uses contiguous KV, and `server` uses paged KV on Metal. The [Colab validation](#validate-the-cuda-reference-backend) exercises the same contiguous backend as `generate`. It does not start the HTTP server.

| Component | Responsibility |
| --- | --- |
| Request interface | Accepts token IDs from the caller or tokenizer, checks length limits and returns a handle for streaming and cancellation. Bounded queues limit pending work and buffered output. |
| EngineCore | Owns request progress and the single in-flight batch. At each iteration boundary it applies cancellations, commits completed work, and delivers output. |
| Scheduler | Selects one input position per active decode, then uses the remaining token budget for chunks of waiting prompts. |
| BlockPool | Tracks page capacity, reservations, and references on the CPU. A page can be reused when requests, the prefix cache, and in-flight work have all released it. |
| PrefixCache | Uses a radix tree to find complete KV pages shared with an earlier prompt. A hit lets the scheduler skip those prefill positions. |
| ModelBackend | Executes a batch plan and reports completion. The simulator controls completion timing for tests. The contiguous and paged backends own the model weights and KV tensors and return greedy samples. |

### Embedded and standalone entry points

Embedded callers drive `EngineCore` through `src/lib.rs`. The replay, generation, and HTTP server binaries under `src/bin/` use that library in the same Cargo package. The HTTP server owns its engine driver thread and streams responses to clients.

Consider a Cargo workspace when a component needs an independent deployment lifecycle or a separate build dependency set, such as a GPU worker whose runtime dependencies should be isolated from embedded callers. [Workspace split criteria](docs/designs/2026-12-12-single-process-mode.md#cargo-packaging-and-entry-points)

### Future multi-process deployment

One possible deployment separates the API server, EngineCore, scheduler and workers into processes. The diagram shows workers specialized by phase.

```mermaid
flowchart TD
    api["API server"] <-->|"requests, cancellations, tokens"| core["EngineCore"]
    core <-->|"progress and batch plans"| sched["Scheduler"]
    core <-->|"prompt batches and results"| prefill["Prefill workers"]
    core <-->|"decode steps and results"| decode["Decode workers"]
    prefill -.->|"KV handoff"| decode
    decode -.->|"release acknowledgement"| prefill
```

The API server would own client connections and streaming. EngineCore would own request lifecycles, consult the scheduler for each batch, and dispatch work to the workers. The workers could handle both phases or specialize by phase. Separate prefill and decode workers would need a way for the decode worker to access the KV produced during prefill and acknowledge when those pages can be released.

## Roadmap

| Milestone | Deliverable |
| --- | --- |
| M1 | Simulate continuous batching, chunked prefill, cancellation, and KV page ownership. |
| M2 | Stream greedy output through a local CLI and compare token IDs with a reference model using contiguous KV storage. |
| M3 | Run mixed prefill and decode in a single GPU batch using paged KV storage. |
| M4 | Reuse complete prompt pages through a radix tree and expose HTTP streaming from the engine process. |
| M5 | [Verify correctness, measure serving behavior and exercise sustained load](docs/designs/2026-12-12-m5-correctness-benchmarking-reliability.md). Linux coverage includes the simulator, real contiguous CPU inference and loopback HTTP with scripted inference. The M5.8 Metal serving checks remain deferred. |
| M6 Phase A | [CUDA reference inference](docs/designs/2026-12-15-m6-phase-a.md) passed [correctness validation on a Colab Tesla T4](docs/benchmarks/m6-cuda-validation.md) with CUDA Toolkit 12.6. |

The design explains how a request enters a batch, when its pages become reusable, and what evidence each milestone requires. [English high-level design](docs/designs/2026-12-12-single-gpu-engine.en.md) · [Chinese version](docs/designs/2026-12-12-single-gpu-engine.md)

## Generate with the contiguous model backend

Use a local snapshot of `HuggingFaceTB/SmolLM2-135M` at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. The generator reads `config.json`, `tokenizer.json`, and `model.safetensors` from that directory. Each loader checks SHA-256 before parsing. Edited or mixed revisions fail at startup, even when tensor shapes match. On Apple Silicon, enable Metal to run FP32 greedy generation on the GPU. The `model` feature alone selects the CPU.

```sh
cargo +stable run --locked --features metal --bin generate -- "$MODEL_DIR" "The capital of France is" 8
MODEL_DIR="$MODEL_DIR" cargo +stable test --locked --features metal --test model -- --ignored --nocapture
```

The reference test uses token IDs generated independently with PyTorch and Transformers. [Pinned model snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [Fixture generator](tests/fixtures/reference.py)

## Validate the CUDA reference backend

[Open in Colab](https://colab.research.google.com/github/wsq2333/rust-llm-engine/blob/main/notebooks/colab_gpu_validation.ipynb) · [Notebook source](notebooks/colab_gpu_validation.ipynb) · [Validation procedure and results](docs/benchmarks/m6-cuda-validation.md)

Select a single T4 runtime, keep `MODE="correctness"` and `USE_CUDA_126=True`, then choose **Run all**. The notebook selects CUDA Toolkit 12.6 for this session. If needed, it downloads about 660 MiB of NVIDIA components and verifies their SHA-256 hashes. Allow at least 6 GiB free. The driver can still report CUDA 13.0 in `nvidia-smi`. Check that `nvcc --version` reports release 12.6.

Leave `REVISION` blank to test the current `main` commit or set it to `00748cfa91b1d35b7bebb450aa92395807acbda6` to repeat the verified run. Save the result ZIP from `/content` before disconnecting. Only a complete correctness run can report **PASS**.

On a CUDA host with `MODEL_DIR` exported, run from a clean checkout.

```sh
cargo run --locked --release --features cuda --bin generate -- \
    --device cuda:0 "$MODEL_DIR" "The capital of France is" 8
./scripts/validate_cuda.sh correctness
```

The CLI accepts `--device cpu`, `--device cuda:N` and `--device metal:N` before the existing arguments. A build with one accelerator defaults to that accelerator's device 0. With both features enabled, select the device explicitly. An unavailable device returns an error. CUDA supports one sequence with contiguous KV storage. Paged inference and the production HTTP server still require Metal.

## Run paged GPU inference

On Apple Silicon, construct `paged::PagedBackend` with the checkpoint directory, Metal device, page size and page count. Pass it to `EngineCore::new` with matching pool dimensions, enqueue tokenized requests, and advance batches using the same engine API as M2. Each forward pass packs new rows from all scheduled sequences. The Metal attention kernel reads per-layer KV directly through each sequence's block table.

```sh
MODEL_DIR="$MODEL_DIR" cargo +stable test --locked --features metal --test paged -- --ignored --nocapture
```

The [local Candle patch](vendor/candle-core/README.md) checks intermediate Metal command buffers and readbacks before the engine can publish results. If embedding the engine in another Cargo workspace, apply the same `[patch.crates-io]` at that workspace root with a path to this checkout's `vendor/candle-core`.

To capture the mixed batch, also set `MTL_CAPTURE_ENABLED=1` and `METAL_TRACE_PATH` to a new absolute path ending in `.gputrace`.

## Serve streaming requests

Start the single-process server on Apple Silicon with the same model snapshot. The default address is `127.0.0.1:8080`. Send a prompt and a positive generation limit to receive server-sent events containing token IDs and incremental text, followed by the termination reason.

```sh
cargo +stable run --locked --features server --bin server -- "$MODEL_DIR"
```

```sh
curl -N http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_new_tokens":8}'
```

Two CPU workers encode prompts outside the engine driver. The tokenizer intake, tokenized command queue and engine waiting queue each hold up to 32 pending requests. A short prompt can finish encoding ahead of a longer prompt. The engine admits requests in enqueue order. Disconnecting cancels the request. A full queue returns HTTP 429.

Each server instance owns its prefix cache. Embedded callers can opt in using `with_prefix_cache()` on a paged engine. `GET /metrics` reports prefix hits, computed prefill positions, batch size, evictions, cancellations, physical page usage and cumulative timings in microseconds.

| Timing | Interval | Count |
| --- | --- | --- |
| `tokenizer_queue_micros` | Intake submission to start of encoding | `encodes` |
| `tokenize_micros` | Encoding including token ID extraction | `encodes` |
| `driver_queue_micros` | Tokenized command submission to driver receipt | `driver_commands` |
| `queue_micros` | Engine enqueue to admission | `admitted` |

Each stage counts the work it completes. Encoding includes failed encodes and prompts later rejected for length. Jobs abandoned before encoding do not contribute. The [reliability design](docs/designs/2026-12-12-inference-reliability.md) covers error handling, cancellation and cache pressure.

Run the full Rust suite on a Metal-capable machine and the real-model HTTP checks against loopback with these commands.

```sh
MODEL_DIR="$MODEL_DIR" cargo +stable test --locked --features server -- --include-ignored --test-threads=1
cargo +stable build --locked --features server --bin server
python3 tests/serving.py target/debug/server "$MODEL_DIR"
```

## Verification by platform

Use Linux for CPU-only development and Apple Silicon for checks that require Metal. The suites overlap, so their counts should not be added together.

### M6 Phase A on Colab · Tesla T4

On 2026-12-15, [commit 00748cf](https://github.com/wsq2333/rust-llm-engine/commit/00748cfa91b1d35b7bebb450aa92395807acbda6) passed all four stages on `cuda:0` with driver 580.82.07 and nvcc 12.6.85. SmolLM2-135M matched **58/58 greedy token IDs** across four prompts and ten boundary cases. **140/140 candidate logits** met the FP32 tolerance. The run also verified eight-token CLI generation, cancellation before publication, KV cleanup and a fresh request on the same engine.

The [validation record](docs/benchmarks/m6-cuda-validation.md) covers single-sequence correctness. CUDA batching, paged attention, HTTP serving and throughput remain outside Phase A.

### M5 on Linux

The default suite passed 22 tests. The portable `http` feature passed 26, including socket tests against the same adapter used by `server`. The release suite with `model,http` and the pinned snapshot passed **29 tests, 0 ignored**. This includes 30 greedy token IDs from the original prompts and 28 more IDs with 140 candidate logits at context and page boundaries. The extended simulator replay checked one million actions.

The isolated one-hour soak drained all **287,911 accepted requests** across 12 cycles. An earlier run that overlapped with builds and tests failed when a normal reader received `SlowConsumer`. Under scripted load with eight clients, eight running slots and prefix reuse enabled, the server completed a median 136.55 requests/s. At 240 offered requests/s it returned HTTP 429 for 42.9% of attempts. These rates describe a mock backend with a fixed 1 ms delay per batch.

Run these commands in the Linux checkout. Only the last one needs weights in `MODEL_DIR`.

```sh
cargo test --locked --features http
M5_EXTENDED=1 cargo test --release --locked --lib seeded_replay
RAYON_NUM_THREADS=2 cargo test --release --locked --features model,http -- --include-ignored --test-threads=1
```

See the [M5 baseline](docs/benchmarks/m5-baseline.md) for reproducible workloads, timings, failure evidence and limitations. `EngineCore::with_observations()` enables fixed-size batch statistics. Scheduling and backend timings measure elapsed host time. The benchmark server runs on loopback with a scripted backend. The production `server` feature still requires Metal. **M5.8 was skipped** and the historical GPU results below have not been reverified for M5.

### Earlier results

The following debug-build results cover [commit 27878f6](https://github.com/wsq2333/rust-llm-engine/commit/27878f6).

#### Linux CPU

We verified the default build on Ubuntu 24.04.4 LTS, x86-64, with Rust 1.98.1. Formatting and Clippy passed. The A/B/C replay finished with all eight pages free and no outstanding commitments.

| Suite | Result | What it exercised |
| --- | --- | --- |
| Default | 16 passed | [10 simulator tests](tests/simulator.rs) for scheduling, admission, cancellation, rollback and completion handling, plus [6 cache tests](tests/prefix.rs) for sharing, divergent misses, eviction and failed prefill |
| CPU model without weights | 17 passed, 1 ignored | The default suite and rejection of modified configuration, tokenizer and weight files. The ignored test requires the pinned snapshot. |
| CPU model with pinned weights | **18 passed, 0 ignored** | [Contiguous FP32 inference](tests/model.rs) matched the input IDs and all 30 generated IDs in the [four Transformers fixtures](tests/fixtures/smollm2-135m.json). The test also checked EOS, length limits, exact context fit, overflow rejection and commitment cleanup. |

Run these commands in the Linux checkout. The final command assumes `MODEL_DIR` points to the [pinned snapshot](#generate-with-the-contiguous-model-backend).

```sh
cargo fmt --check
cargo build --locked
cargo clippy --locked --all-targets --no-deps -- -D warnings
cargo test --locked
cargo test --locked --features model
MODEL_DIR="$MODEL_DIR" RAYON_NUM_THREADS=2 cargo test --locked --features model -- --include-ignored --test-threads=1
```

**Supplemental Linux checks.** Four more test cases passed in temporary harnesses outside the standard Cargo suites. The [two socket tests](src/http/socket_tests.rs) ran with Metal startup omitted and verified that blocked tokenizers and a stalled reader did not stop other streams. The [two completion tests](tests/metal_completion.rs) exercised the generic tracker with injected statuses and the Metal 0.27 status enum, with the native adapter omitted. The checked-in `server` feature still enables `metal`. These checks do not establish Linux support for the GPU server.

#### Apple Silicon and Metal

The earlier Apple M5 run on macOS 26.2 passed **26 Rust tests** with the `server` feature and ignored tests enabled. This includes the same 18 cases with contiguous inference on Metal, the four socket and injected-status cases, and four GPU-specific cases. The [server verification commands](#serve-streaming-requests) also run a separate Python loopback test.

| Check | Observed result |
| --- | --- |
| [Contiguous inference](tests/model.rs) and [mixed paged batches](tests/paged.rs) | Both matched all 30 greedy output token IDs across four independent Transformers fixtures. |
| [Paged attention](src/paged/attention.rs) | Noncontiguous physical pages 3 and 0 produced the expected causal means of 1, 2 and 4. |
| [Cancellation during GPU execution](tests/paged.rs) | A Metal shared event held submitted work during cancellation. The cancelled request emitted no token, its peer matched the reference, and a later request reused the full pool. |
| [Live HTTP streaming](tests/serving.py) | Repeating the prompt reduced computed prefill positions from 13 to 5 with identical output. Of 40 concurrent requests, 33 were accepted and 7 received HTTP 429. Disconnecting the 33 clients released all active pages and commitments. |

In two local runs, eight oversized prompts produced maximum token gaps of 15.2 and 13.8 ms during an active stream. The corresponding runs without the burst measured 15.0 and 14.2 ms. These timings describe the local workload. Execution failures were injected in tests. No physical GPU fault was induced. [Reliability test details](docs/designs/2026-12-12-inference-reliability.md#verification-on-2026-12-12)
