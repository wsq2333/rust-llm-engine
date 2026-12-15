# M6 Phase A · CUDA validation record

**2026-12-15 · Linux checks passed · Real CUDA execution incomplete**

[Phase A design](../designs/2026-12-15-m6-phase-a.md) · [Colab notebook](../../notebooks/colab_gpu_validation.ipynb) · [M5 reference](m5-baseline.md)

## What was verified

The designated Linux x86-64 development host ran Rust 1.98.1 with the pinned SmolLM2-135M model. The host had no NVIDIA GPU available. All three snapshot files downloaded through a mirror matched the [loader's pinned SHA-256 digests](../../src/model.rs). The counts below overlap.

| Check | Result |
| --- | --- |
| Formatting, default build and Clippy | Passed for the project, including Clippy with `model,http` and `cuda`. The vendored core still emits lifetime warnings. |
| Default / portable HTTP | 22 / 26 passed |
| CPU model suite without weights | 25 passed, 3 ignored |
| Release `model,http` with the pinned snapshot | 32 passed, 0 ignored. Includes cancellation before publication, a second request with fresh KV, 58 greedy IDs and 140 candidate logits on CPU. |
| CLI | Existing positional syntax and explicit `--device cpu` produced identical output. A build without CUDA rejected `--device cuda:0` before opening model files. |
| CUDA compilation | The release generator and test executables compiled and linked for `sm_75` with NVIDIA CUDA Toolkit 12.6.85 and the toolkit's driver stub. This does not demonstrate GPU execution. |
| Validation workflow | Notebook schema and Python code cells checked. Three Python tests covered the verdict logic. A real missing-GPU preflight returned `INCOMPLETE`. Both real CPU suite records were rejected as CUDA evidence. |

Cargo initially selected `candle-kernels` 0.9.2, whose mixture-of-experts kernels failed to compile BF16 operations for the T4 target. The lockfile now selects 0.9.1 alongside the vendored 0.9.1 core. Preserve `--locked` when reproducing the build. Check the T4 target again before updating the lockfile.

## Run on a single NVIDIA GPU

Use a clean checkout with the [validation script](../../scripts/validate_cuda.sh), Python 3.11+, GNU timeout, Git, Rust, NVIDIA drivers, `nvidia-smi` and a supported `nvcc` on PATH. Keep model assets outside the checkout. The locked `cudarc` 0.16.6 checks the toolkit version reported by `nvcc`. A newer driver alone does not establish toolkit compatibility.

In Colab select a GPU runtime, set `REVISION` to a full commit available from GitHub, select `correctness` and run all cells. An empty revision resolves the current branch head once. The notebook downloads the three model files at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. It offers a ZIP of the evidence before raising a validation error. Download the ZIP before releasing the runtime.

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

## Acceptance criteria for the pending run

The [prompt test](../../tests/model.rs) must match 30 token IDs and the [boundary test](../../src/model/boundaries.rs) another 28. Every forward must produce FP32 logits on the resolved device. The 140 candidate scores must be finite and satisfy `abs(actual - expected) <= 0.000213623046875 + 0.00001 * abs(expected)`. The 2,047 + 1 request must fit and 2,047 + 2 must fail admission with a 2,048-token limit. On numerical divergence, inspect the first failure in `run.log` before changing any backend code.

Retain the exact revision, GPU, driver, toolkit and artifact counts when recording a future CUDA pass. Paged attention, batching, HTTP serving, performance and Metal execution are outside this record.
