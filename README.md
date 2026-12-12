# rust-llm-engine

A single-GPU inference engine under design in Rust. The goal is to let concurrent callers stream tokens from one decoder-only language model, share the KV cache for common prompt prefixes, and cancel a request while other requests continue decoding.

**Project status.** The high-level design is awaiting review. The first planned deliverable is a CPU simulator that can replay scheduling and page reclamation before a model or GPU is needed.

## Roadmap

| Milestone | Deliverable |
| --- | --- |
| M1 | Simulate continuous batching, chunked prefill, cancellation, and KV page ownership. |
| M2 | Stream greedy output through a local CLI and compare token IDs with a reference model using contiguous KV storage. |
| M3 | Run mixed prefill and decode in a single GPU batch using paged KV storage. |
| M4 | Reuse complete prompt pages through a radix tree and expose an HTTP streaming interface. |

The design explains how a request enters a batch, when its pages become reusable, and what evidence each milestone requires. [English high-level design](docs/designs/2026-12-12-single-gpu-engine.en.md) · [Chinese version](docs/designs/2026-12-12-single-gpu-engine.md)
