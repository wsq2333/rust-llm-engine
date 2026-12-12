# Local Candle core patch

Source is the library from [candle-core 0.9.1](https://github.com/huggingface/candle/tree/cd96fa80da255e34f7b16b4ff98b6a31d557201b/candle-core), crates.io package SHA-256 `a9f51e2ecf6efe9737af8f993433c839f956d2b6ed4fd2dd4a7c6d8b0fa667ff`. See [LICENSE](LICENSE). The normalized manifest omits examples, tests, benches and development dependencies. A trailing space in a documentation comment in `tensor_cat.rs` was trimmed.

The engine modifies [device.rs](src/metal_backend/device.rs) and adds [completion.rs](src/metal_backend/completion.rs). All Metal commits, including intermediate flushes and readback, share one bounded completion tracker. The engine calls the patched synchronization API at initialization so a missing root Cargo patch fails at build time.

On upgrades compare against the original library source, recheck every commit and synchronization path, and run the engine's completion, Metal and serving tests. Remove the patch once upstream propagates failures from every command buffer and retains pending work until safe reclamation.
