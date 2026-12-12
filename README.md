# rust-llm-engine

A single-GPU inference engine under design in Rust. The goal is to let concurrent callers stream tokens from one decoder-only language model, share the KV cache for common prompt prefixes, and cancel a request while other requests continue decoding.

**Project status.** M1 provides a deterministic CPU simulator. The library schedules batches, streams scripted tokens, and tracks KV page ownership through cancellation and backend completion. M2 adds single-request greedy generation with contiguous KV and a local SmolLM2 checkpoint.

## Run the simulator

With stable Rust installed, run the built-in replay and regression suite from the repository root.

```sh
cargo +stable run --bin replay -- abc
cargo +stable test
```

The trace shows B finishing in iteration 2 and C joining A in iteration 3. In iteration 4, cancellation stops C's output while its pages remain pinned. Completion releases the remaining pages. The final line reads `free_pages=8 committed_pages=0`.

The library exposes a manually stepped `EngineCore`. Submit token IDs and a sample script, call `dispatch`, and pass the simulator's `completion` to `complete` when the batch should finish. Request handles support cancellation and bounded token streams. An exhausted script produces EOS. Use `drain_trace` to consume recorded events between steps.

## Planned architecture

### Single-process MVP

The [single-process design](docs/designs/2026-12-12-single-process-mode.md) defines component ownership, core data structures, and correctness invariants. The [M1 task breakdown](docs/designs/2026-12-12-m1-scheduling-simulator.md) maps the simulator to implementation and acceptance tests.

The request interface, EngineCore, scheduler, KV manager, and model backend run in one Rust process. Prefill computes KV for prompt tokens, and decode uses that KV to generate subsequent tokens. Both run through the same backend, which owns the model weights and KV tensors on one GPU. M1 exercises the same engine loop with a CPU simulator.

```mermaid
flowchart TD
    clients["Rust callers · CLI · HTTP clients (M4)"]
    api["Request interface"]
    core["EngineCore"]
    sched["Scheduler"]
    kv["KV management: BlockPool and PrefixCache"]
    backend["ModelBackend"]
    sim["CPU simulator (M1)"]
    gpu["Single GPU: model weights and KV tensors (M2 onward)"]

    clients <-->|"requests and token streams"| api
    api -->|"submit or cancel"| core
    core -->|"tokens and termination reason"| api
    core <-->|"request progress and batch selection"| sched
    core <-->|"page reservations and prefix lookup"| kv
    core -->|"BatchPlan"| backend
    backend -->|"completion and sampled tokens"| core
    backend --> sim
    backend --> gpu
```

| Component | Responsibility |
| --- | --- |
| Request interface | Tokenizes prompts, checks length limits, and gives each caller a handle to stream tokens or cancel. Bounded queues limit pending work and buffered output. |
| EngineCore | Owns request progress and the single in-flight batch. At each iteration boundary it applies cancellations, commits completed work, and delivers output. |
| Scheduler | Selects one input position per active decode, then uses the remaining token budget for chunks of waiting prompts. |
| BlockPool | Tracks page capacity, reservations, and references on the CPU. A page can be reused when requests, the prefix cache, and in-flight work have all released it. |
| PrefixCache | Uses a radix tree to find complete KV pages shared with an earlier prompt. A hit lets the scheduler skip those prefill positions. |
| ModelBackend | Executes a batch plan and reports completion. The simulator controls completion timing for tests. The GPU backend runs the model, stores the KV tensors, and returns greedily selected tokens. |

### Embedded and standalone entry points

M1 uses one Cargo package. Embedded callers drive `EngineCore` through `src/lib.rs`, and the replay CLI in `src/main.rs` uses the same library. When HTTP serving arrives in M4, add `src/bin/server.rs` to drive the engine and stream responses, and move the replay entry point to `src/bin/replay.rs`. Both binaries can live in the same package.

Consider a Cargo workspace when a component needs an independent deployment lifecycle or a separate build dependency set, such as a GPU worker whose runtime dependencies should be isolated from embedded callers. [Workspace split criteria](docs/designs/2026-12-12-single-process-mode.md#cargo-packaging-and-entry-points)

### Future multi-process deployment

Beyond the MVP, we are considering a standalone API server, an EngineCore process, a scheduler process, and one or more worker processes for prefill and decode.

```mermaid
flowchart LR
    api["API server"] <-->|"requests, cancellations, tokens"| core["EngineCore"]
    core <-->|"request progress and batch plans"| sched["Scheduler"]
    core <-->|"batch dispatch and results"| workers["Prefill / decode workers"]
```

The API server would own client connections and streaming. EngineCore would own request lifecycles, consult the scheduler for each batch, and dispatch work to the workers. The workers could handle both phases or specialize by phase. Separate prefill and decode workers would need a way for the decode worker to access the KV produced during prefill and acknowledge when those pages can be released.

## Roadmap

| Milestone | Deliverable |
| --- | --- |
| M1 | Simulate continuous batching, chunked prefill, cancellation, and KV page ownership. |
| M2 | Stream greedy output through a local CLI and compare token IDs with a reference model using contiguous KV storage. |
| M3 | Run mixed prefill and decode in a single GPU batch using paged KV storage. |
| M4 | Reuse complete prompt pages through a radix tree and expose HTTP streaming from the engine process. |

The design explains how a request enters a batch, when its pages become reusable, and what evidence each milestone requires. [English high-level design](docs/designs/2026-12-12-single-gpu-engine.en.md) · [Chinese version](docs/designs/2026-12-12-single-gpu-engine.md)

## Generate with the contiguous model backend

Use a local snapshot of `HuggingFaceTB/SmolLM2-135M` at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. The generator reads `config.json`, `tokenizer.json`, and `model.safetensors` from that directory. On Apple Silicon, enable Metal to run FP32 greedy generation on the GPU. The `model` feature alone selects the CPU.

```sh
cargo +stable run --locked --features metal --bin generate -- "$MODEL_DIR" "The capital of France is" 8
MODEL_DIR="$MODEL_DIR" cargo +stable test --locked --features metal --test model -- --ignored --nocapture
```

The reference test uses token IDs generated independently with PyTorch and Transformers. [Pinned model snapshot](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [Fixture generator](tests/fixtures/reference.py)

## Run paged GPU inference

On Apple Silicon, construct `paged::PagedBackend` with the checkpoint directory, Metal device, page size and page count. Pass it to `EngineCore::new` with matching pool dimensions, enqueue tokenized requests, and advance batches using the same engine API as M2. Each forward pass packs new rows from all scheduled sequences. The Metal attention kernel reads per-layer KV directly through each sequence's block table.

```sh
MODEL_DIR="$MODEL_DIR" cargo +stable test --locked --features metal --test paged -- --ignored --nocapture
```

To capture the mixed batch, also set `MTL_CAPTURE_ENABLED=1` and `METAL_TRACE_PATH` to a new absolute path ending in `.gputrace`.
