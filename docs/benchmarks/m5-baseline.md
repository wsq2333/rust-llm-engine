# M5 Linux baseline · 2026-12-14

[Design and acceptance criteria](../designs/2026-12-12-m5-correctness-benchmarking-reliability.md) · [Platform history](../../README.md#verification-by-platform)

## Scope

The HTTP comparisons and hour-long soak used the release binary at `e607512`. The [M5.7 harness](../../benchmarks/soak.py), embedded measurements, short repeat and final Linux checks cover `099e73c`. M5.7 changed the embedded measurement path and Python runners. The mock server and engine code stayed the same.

The CPU numerical checks use real SmolLM2-135M weights. The HTTP tests exercise the actual tokenizer intake, driver, scheduler, KV bookkeeping and SSE adapter with scripted output. Each mock batch sleeps for 1 ms regardless of its size. Results measure this service configuration and cannot predict model throughput, GPU speedup or kernel cost. **M5.8 was skipped.** The native Metal status mapping, paged numerical parity, Metal performance and real-device soak remain unverified for this revision.

The host ran Ubuntu 24.04.4 LTS x86-64 on an AMD EPYC 9A75 with a four-CPU quota and a 16 GiB memory limit. Rust 1.98.1, Python 3.12.3, two Rayon threads and the checked-in lockfile were used. The [mixed workload](../../benchmarks/workloads/mixed.json) has SHA-256 `7a6f8780d918ff90e74295a09bc0225df66f7559e191072c5325b19094ff1c2c`. The [model loader](../../src/model.rs) binds revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` and the three asset digests.

## Reproduce on Linux

Run in the repository root. Set `MODEL_DIR` to the [pinned snapshot](../../README.md#generate-with-the-contiguous-model-backend) for the weighted cases. Keep the load generator and engine on the same otherwise idle host. Run the expensive profiles sequentially. Each profile replaces files with the same name in `target/m5/`. Archive previous evidence before repeating a profile.

```sh
export RAYON_NUM_THREADS=2
export M5_REVISION=$(git rev-parse HEAD)
cargo fmt --check
cargo build --locked
cargo clippy --locked --all-targets --no-deps -- -D warnings
cargo clippy --locked --all-targets --features model,http --no-deps -- -D warnings
cargo test --locked
cargo test --locked --features http
cargo test --locked --features model
M5_EXTENDED=1 cargo test --release --locked --lib seeded_replay
cargo test --release --locked --features model,http -- --include-ignored --test-threads=1

cargo build --release --locked --features model,http --bin benchmark
python3 -B benchmarks/test_report.py
python3 -B benchmarks/embedded.py sim --iterations 1000
python3 -B benchmarks/embedded.py cpu --iterations 10
python3 -B benchmarks/cache.py
python3 -B benchmarks/measure.py --name sweep --seconds 2 --repeats 1
python3 -B benchmarks/soak.py --smoke
python3 -B benchmarks/soak.py
python3 -B benchmarks/soak.py --probe
python3 -B benchmarks/baseline.py
```

Without weights, omit the release test with `--include-ignored` and the embedded CPU command. The scripted workloads also build with `--features http` alone. Python 3.11+ is sufficient for the runners. The independent [fixture generator](../../tests/fixtures/boundaries.py) additionally uses PyTorch 2.8.0 CPU and Transformers 4.53.3 with the local snapshot including tokenizer metadata.

```sh
python3 tests/fixtures/boundaries.py "$MODEL_DIR" > target/m5/regenerated.json
diff -u tests/fixtures/boundaries.json target/m5/regenerated.json
```

## Correctness

| Linux suite | Result | Evidence |
| --- | --- | --- |
| Default | 22 passed | Simulator, prefix ownership, injection, status tracking, randomized replay and timing arithmetic |
| Portable HTTP | 26 passed | Adds four adapter tests for blocked encoders, stalled sockets, rejection classes and driver shutdown |
| CPU model without weights | 23 passed, 2 ignored | Asset mismatch checks ran. Both numerical fixtures require weights. |
| Release with model and HTTP | 29 passed, 0 ignored | Adds asset mismatch rejection, original reference prompts and boundary logits |
| Extended replay | 1,000 seeds × 1,000 actions | Checks positions, cache paths, write exclusivity, commitments, page references, terminals and full-pool reuse |
| Python metric checks | 2 passed | Monotonic timestamps, window boundaries, missing samples, cancellation, zero and one token |

Suites overlap. Formatting, the default build and both Clippy checks passed. The vendored Candle dependency still emits lifetime warnings. The [state-machine test](../../src/engine/randomized.rs) saves concrete actions on panic. Replay a saved failure with `M5_REPLAY=target/m5/failures/seed-42.json cargo test --locked --lib seeded_replay`, substituting the actual file. [Gated cancellation](../../tests/fault_injection.rs) covers waiting, submission and publication. The [completion tracker](../../tests/metal_completion.rs) uses injected statuses. No physical failure was induced.

The original four prompts matched all 30 generated IDs. Ten additional cases at lengths 1, 7, 8, 9, 63, 64, 65, 512, 1,024 and 2,047 matched all 28 greedy IDs, terminal reasons and 140 candidate scores. Regenerating the boundary fixture on this host produced a byte-identical file. The largest eager versus SDPA reference difference was 0.000026702880859375. The frozen comparison uses `abs(actual - expected) <= 0.000213623046875 + 0.00001 * abs(expected)`. The 2,047 + 1 case fit and 2,047 + 2 was rejected under a 2,048-token limit. These inputs cross server boundaries in length. The contiguous backend processes a single sequence with its own physical layout.

All 36 [cache cases](../../benchmarks/cache.py) matched the expected computed and reused positions. With cache enabled, a primed 512-token prompt at 90% nominal sharing reused 456 complete-page positions and computed 56. Disabled and first-access cases had zero hits. These single pairs verify accounting only.

## Embedded measurements

Each process loads one backend, warms up on token ID 505, then submits token ID 504 repeated to the indicated length with a 16-token generation cap and one running slot. Backend load is timed separately. Throughput divides measured output tokens by the sum of measured request durations. These short runs are diagnostic samples.

| Backend | Prompt tokens | Requests | Load ms | TTFT p50 / p95 / p99 ms | First gap p50 ms | Later gaps p50 ms | End to end p50 ms | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 32 | 10 | 292.03 | 86.89 / 143.05 / — | 20.29 | 16.97 | 379.94 | 43.22 |
| CPU FP32 | 128 | 10 | 290.18 | 221.55 / 258.83 / — | 15.89 | 15.40 | 473.52 | 32.98 |
| CPU FP32 | 512 | 10 | 294.56 | 1352.87 / 1466.15 / — | 32.22 | 18.27 | 1652.50 | 9.64 |
| Simulator | 32 | 1,000 | <0.001 | 0.0008 / 0.0010 / 0.0011 | 0.0006 | 0.0005 | 0.0088 | 1,754,478 |
| Simulator | 128 | 1,000 | <0.001 | 0.0018 / 0.0019 / 0.0024 | 0.0008 | 0.0007 | 0.0134 | 1,254,465 |
| Simulator | 512 | 1,000 | <0.001 | 0.0084 / 0.0087 / 0.0125 | 0.0012 | 0.0011 | 0.0254 | 621,498 |

Every request reached the cap. No request ended on EOS. With ten CPU samples the p95 is the maximum and p99 is omitted. The simulator performs scheduling and bookkeeping with scripted tokens. Its timings exclude model math.

## HTTP measurements

The [runner](../../benchmarks/measure.py) uses seed 42, 32/128/512-token prompts, 16/64-token generation caps and a 50% shared prefix. The mock uses a 64-position budget, 256 eight-token pages, 32 waiting slots and 16 output slots per request. A two-second smoke sweep covered 1, 2, 4, 8, 16 and 32 clients and three fixed rates. Longer comparisons use three fresh 60-second windows per point after 20 unrelated warm-up requests each.

The first four profiles keep eight clients busy. **Serial** allows one running request. **Batched** allows eight. **Untimed** disables optional batch observations at the batched setting. These three disable prefix reuse. **Cached** enables it with eight slots. The open-loop profiles enable reuse and allow 48 outstanding clients at 40, 100 and 240 offered requests/s. Late or capacity-limited sends are counted separately from HTTP 429 responses.

The [comparison command](../../benchmarks/baseline.py) supports `--report-only` to recompute the tables from local JSON. Counts sum all windows. Rates show the median and range of three independent windows. Only completions and token arrivals within each window count toward throughput. Latency includes all successful requests sent within the window, through their final event even if it arrived later.

| Profile | Attempts | Misses | 429 | Requests/s (range) | Tokens/s (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial | 4017 | 0 | 0 | 22.18 (22.18–22.18) | 887.10 (886.93–887.35) |
| batched | 21189 | 0 | 0 | 117.63 (117.48–117.63) | 4705.18 (4700.88–4705.28) |
| untimed | 21174 | 0 | 0 | 117.63 (117.23–117.63) | 4705.50 (4689.03–4705.87) |
| cached | 24609 | 0 | 0 | 136.55 (136.50–136.70) | 5462.57 (5460.65–5469.07) |
| light | 7200 | 0 | 0 | 39.97 (39.97–39.97) | 1598.92 (1598.92–1598.92) |
| steady | 18000 | 0 | 0 | 99.93 (99.93–99.93) | 3997.48 (3997.47–3997.52) |
| saturated | 43196 | 4 | 18537 | 136.30 (136.13–136.68) | 5390.32 (5377.78–5442.80) |

All 21 windows reconciled client and engine counts. No unexpected errors or cancellations occurred. The four missed sends at saturation never reached the server. HTTP 429 accounted for 42.9% of the 43,196 attempts in that profile.

The latency table uses the window with the median completed requests/s for each profile. Each cell gives p50 / p95 / p99 in milliseconds using nearest rank. TTFT runs from send to first token. First gap measures the first to second token. Later gaps exclude that pair. Each request contributed one TTFT, first gap and end-to-end sample. The reporter suppresses p99 below 1,000 samples.

| Profile | Requests | Later gap count | TTFT | First gap | Later gaps (ms) | End to end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1339 | 50858 | 297.69 / 347.49 / 348.18 | 1.03 / 1.05 / 1.08 | 1.06 / 1.07 / 1.09 | 361.95 / 413.93 / 415.03 |
| batched | 7066 | 268460 | 32.65 / 34.93 / 35.13 | 1.05 / 1.10 / 1.14 | 1.06 / 1.12 / 1.18 | 52.76 / 101.65 / 102.18 |
| untimed | 7066 | 268460 | 32.68 / 34.92 / 35.07 | 1.05 / 1.10 / 1.15 | 1.06 / 1.13 / 1.18 | 52.92 / 101.68 / 102.09 |
| cached | 8201 | 311614 | 18.91 / 26.63 / 26.86 | 1.07 / 1.14 / 1.18 | 1.07 / 1.14 / 1.20 | 43.90 / 94.07 / 94.66 |
| light | 2400 | 91200 | 2.82 / 6.43 / 6.73 | 1.05 / 1.07 / 1.09 | 1.06 / 1.09 / 1.13 | 23.83 / 73.15 / 73.53 |
| steady | 6000 | 228000 | 2.96 / 6.76 / 7.04 | 1.06 / 1.10 / 1.14 | 1.06 / 1.13 / 1.19 | 24.95 / 73.76 / 74.39 |
| saturated | 8216 | 308320 | 232.57 / 287.03 / 310.48 | 1.06 / 1.21 / 1.30 | 1.08 / 1.22 / 1.33 | 274.00 / 346.55 / 369.70 |

Engine measurements for those same windows use per-batch means for batch size, scheduling including reservation, and host time in backend submission. Queue time is the mean from engine enqueue to admission. Maximum time from enqueue to first submission and peak active pages include warm-up. Hits count reused prompt positions. The untimed profile disables the optional observations.

| Profile | Sequences/batch | Schedule µs | Backend µs | Queue ms | Max prefill wait ms | Peak pages | Hits | Evictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| serial | 1.00 | 0.22 | 1052.40 | 313.28 | 345.83 | 72 | 0 | 0 |
| batched | 5.44 | 0.72 | 1052.58 | 14.88 | 32.36 | 233 | 0 | 0 |
| untimed | — | — | — | 14.90 | — | — | 0 | 0 |
| cached | 6.09 | 5.67 | 1052.89 | 11.59 | 26.90 | 189 | 917920 | 114602 |
| light | 1.84 | 2.01 | 1052.55 | 0.00 | 0.07 | 89 | 268544 | 33393 |
| steady | 4.44 | 4.36 | 1052.84 | 0.00 | 0.12 | 141 | 671744 | 83798 |
| saturated | 6.07 | 6.21 | 1052.92 | 226.81 | 341.01 | 179 | 931648 | 116293 |

With eight clients and reuse disabled, changing from one to eight running slots raised throughput by 5.30×. Enabling reuse at eight slots raised it another 16.1%. Observations on and off produced the same median request rate to two decimals. The fixed per-batch delay dominates host scheduling time, so this comparison cannot bound observer overhead for other backends.

## Sustained load

The [soak](../../benchmarks/soak.py) uses twelve five-minute epochs with 240 seconds of load and up to 60 seconds for drain. Groups of eight requests alternate with a burst of 40 every twentieth group. Some clients disconnect after the first token. Once per epoch a reader deliberately stops reading large events until its output buffer fills. A normal client receiving `SlowConsumer` fails the run.

An initial run overlapped with Rust builds and tests. It stopped in epoch two when a normal stream received `SlowConsumer`. The first drain reconciled all 23,907 accepted requests. CPU contention is a possible contributor. The observation alone cannot establish the cause. The isolated run used the same delay, concurrency, buffer size and failure criteria.

**The isolated 3,600-second run passed all 12 drains.** The engine recorded 287,911 accepted requests and 287,911 terminal outcomes. The client recorded 200,929 normal completions, 86,970 disconnects and 12 deliberate slow readers. Another 853 requests received HTTP 429. There were zero backend failures. The engine emitted 12,951,473 tokens, reused 32,189,376 prompt positions and evicted 4,023,534 pages. At the final drain the pool held 30 free and 226 cache-only pages. No requests, commitments or batch pins remained.

Drained RSS in KiB was 10,052 → 10,320 → 10,400 → 10,488 → 10,492 → 10,396 → 10,352 → 10,388 → 10,488 → 9,960 → 9,848 → 9,984. The initial climb reversed. Anonymous memory sampled every 30 seconds from the second drain through the last ranged from 4,812 to 5,040 KiB. The samples describe resident memory and cannot prove leak freedom.

Most regular samples occur between request groups. A separate one-minute `--probe` repeat also sampled during 24 bursts. It observed up to 31 waiting requests, eight running requests and 252 committed pages out of 256. It drained all 4,363 accepted requests across 12 short epochs. Anonymous memory at drain rose from 3,932 KiB to a peak of 4,896 KiB and finished at 4,884 KiB. These values are consistent with the range after warm-up in the hour-long test.

## Next investigation

At 100 offered requests/s, p95 TTFT was 6.76 ms. At 240 it reached 287.03 ms while p95 later gaps remained around 1.2 ms. Mean admission wait rose to 226.81 ms. Narrow the saturation point with intermediate arrival rates and measure queue delay before considering changes to admission policy. Separately, reproduce the unexpected slow reader with controlled CPU contention and correlate executor delays with output queue occupancy. The isolated pass does not establish reliability under competing builds.
