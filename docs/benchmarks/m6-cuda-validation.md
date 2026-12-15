# M6 Phase A · CUDA validation record

**2026-12-15 · Linux checks passed · Colab Tesla T4 correctness passed**

[Phase A design](../designs/2026-12-15-m6-phase-a.md) · [Colab notebook](../../notebooks/colab_gpu_validation.ipynb) · [M5 reference](m5-baseline.md)

## Colab GPU result

**PASS** on [commit 00748cfa91b1d35b7bebb450aa92395807acbda6](https://github.com/wsq2333/rust-llm-engine/commit/00748cfa91b1d35b7bebb450aa92395807acbda6). The completed notebook and the downloaded report identify the same run, `3da41a4b37e841ceb0beb8147609ba5b`. Both numerical records in `run.log` agree with `correctness.json`. The run used a clean checkout and passed checkout, preflight, smoke and correctness in order.

| Environment | Recorded value |
| --- | --- |
| Device | One Tesla T4, compute capability 7.5, driver 580.82.07, `cuda:0`, FP32 |
| Build | Rust and Cargo 1.100.1, release with `--locked --features cuda`, nvcc 12.6.85 |
| Dependencies | Candle core and kernels 0.9.1, cudarc 0.16.6 |
| `Cargo.lock` SHA-256 | `4f9f83205cb60975080f3329a2df61b2241d3f2444bb98300d7fe9ee47f77dd0` |
| Model | SmolLM2-135M at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. All three file hashes matched the [loader](../../src/model.rs). |

| Check | Observed result |
| --- | --- |
| CUDA probe and generation | Tensor operation, readback and synchronization succeeded on device 0. The contiguous CLI generated eight tokens and stopped at the length limit. |
| [Request lifecycle](../../src/model/lifecycle.rs) | A cancellation after dispatch suppressed output. The engine released the private cache and page commitments. An unrelated prompt then produced the expected eight IDs on the same engine. |
| [Four prompts](../../tests/model.rs) | 30/30 greedy IDs and terminal reasons matched, including EOS. |
| [Ten boundary cases](../../src/model/boundaries.rs) | 28/28 greedy IDs matched and 140/140 candidate logits met the frozen FP32 tolerance. At the 2,048-token limit, 2,047 + 1 fit and 2,047 + 2 was rejected. |

The total of 58 IDs excludes warm-up, CLI and lifecycle checks. This run establishes single-sequence correctness with contiguous KV. It provides no measurements of paged attention, concurrent serving or sustained throughput. M5.8 on Metal remains deferred.

### Why the notebook selects CUDA 12.6

The first attempt at the same revision stopped at preflight with **INCOMPLETE**. Colab supplied nvcc 13.0.88, which the locked cudarc version does not support. No model comparison ran. The successful notebook selected a session-local CUDA 12.6.3 toolkit and left the driver in place. The NVIDIA driver banner can continue to show CUDA 13.0. Check the compiler selected on `PATH` with `nvcc --version`.

The repository notebook now includes that setup. The verification above applies to the pinned engine revision. The updated runner also records the driver and compiler in the report when the toolkit is unsupported.

## Linux development checks

The designated Linux x86-64 development host ran Rust 1.98.1 with the pinned SmolLM2-135M model. The host had no NVIDIA GPU available. All three snapshot files downloaded through a mirror matched the [loader's pinned SHA-256 digests](../../src/model.rs). The counts below overlap.

| Check | Result |
| --- | --- |
| Formatting, default build and Clippy | Passed for the project, including Clippy with `model,http` and `cuda`. The vendored core still emits lifetime warnings. |
| Default / portable HTTP | 22 / 26 passed |
| CPU model suite without weights | 25 passed, 3 ignored |
| Release `model,http` with the pinned snapshot | 32 passed, 0 ignored. Includes cancellation before publication, a second request with fresh KV, 58 greedy IDs and 140 candidate logits on CPU. |
| CLI | Existing positional syntax and explicit `--device cpu` produced identical output. A build without CUDA rejected `--device cuda:0` before opening model files. |
| CUDA compilation | The release generator and test executables compiled and linked for `sm_75` with NVIDIA CUDA Toolkit 12.6.85 and the toolkit's driver stub. This does not demonstrate GPU execution. |
| Validation workflow | Notebook schema and Python code cells checked. The Python tests cover the verdict logic and simulate both observed nvcc versions with the same T4 driver. A real missing-GPU preflight returned `INCOMPLETE`. Both real CPU suite records were rejected as CUDA evidence. |

Cargo initially selected `candle-kernels` 0.9.2, whose mixture-of-experts kernels failed to compile BF16 operations for the T4 target. The lockfile now selects 0.9.1 alongside the vendored 0.9.1 core. Preserve `--locked` when reproducing the build. Check the T4 target again before updating the lockfile.

## Run on a single NVIDIA GPU

Use a clean checkout with the [validation script](../../scripts/validate_cuda.sh), Python 3.11+, GNU timeout, Git, Rust, NVIDIA drivers, `nvidia-smi` and a supported `nvcc` on PATH. Keep model assets outside the checkout. The locked `cudarc` 0.16.6 checks the toolkit version reported by `nvcc`. A newer driver alone does not establish toolkit compatibility.

In Colab select a T4 runtime and run all cells with `MODE="correctness"` and `USE_CUDA_126=True`. Use the full commit above for a replay. An empty `REVISION` resolves the current `main` commit once. The notebook reuses CUDA 12.6 when available or downloads six NVIDIA components from a pinned manifest and checks each SHA-256. Allow at least 6 GiB free. It also downloads the three pinned model files. Save the ZIP from `/content` before releasing the runtime. If validation fails after the runner starts, the last cell offers the available evidence before raising the error.

For another Linux CUDA machine, export `MODEL_DIR` pointing to the same snapshot and run one of these modes. Each mode includes earlier checks.

```sh
./scripts/validate_cuda.sh preflight
./scripts/validate_cuda.sh smoke
M6_COMMIT="$(git rev-parse HEAD)" ./scripts/validate_cuda.sh correctness
```

| Mode | Checks |
| --- | --- |
| `preflight` | Clean revision, toolchain, single GPU identity, compute capability, a CUDA tensor operation, readback and synchronization |
| `smoke` | Model load, eight-token CLI generation, cancellation before publication, first fixture ID comparison and private KV cleanup |
| `correctness` | Four independent prompts and ten boundary cases, exact terminal reasons and token IDs, FP32 candidate scores and resource cleanup |

Each run writes `environment.json`, `correctness.json`, `run.log` and `report.md` in a unique `target/m6a/<run-id>/` directory. Exit 0 indicates the requested checks succeeded. Only a complete correctness run may record **PASS**. A successful shorter mode keeps the overall verdict incomplete. Exit 1 indicates a failed check. Exit 2 indicates missing evidence or an interrupted run. A lost runtime may prevent final artifact delivery.

## Acceptance criteria for repeat runs

The [prompt test](../../tests/model.rs) must match 30 token IDs and the [boundary test](../../src/model/boundaries.rs) another 28. Every forward must produce FP32 logits on the resolved device. The 140 candidate scores must be finite and satisfy `abs(actual - expected) <= 0.000213623046875 + 0.00001 * abs(expected)`. The 2,047 + 1 request must fit and 2,047 + 2 must fail admission with a 2,048-token limit. On numerical divergence, inspect the first failure in `run.log` before changing any backend code.
