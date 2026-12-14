"""Compute comparable client-side distributions from monotonic timestamps."""

import math
import statistics
from collections import Counter


def distribution(values):
    """Nearest rank, milliseconds. Suppress p99 for sparse samples."""
    samples = sorted(t * 1000 for t in values)

    def percentile(q):
        if not samples or (q == 99 and len(samples) < 1000):
            return None
        return round(samples[math.ceil(len(samples) * q / 100) - 1], 4)

    return dict(
        n=len(samples), p50=percentile(50), p95=percentile(95), p99=percentile(99)
    )


def summarize(rows, seconds, missed=0):
    # Rows include the whole cohort started in the window, through the last
    # terminal. Throughput only counts events delivered during the window.
    counts = Counter()
    completed = tokens = 0
    first, second, later, tpot, total, lag = [], [], [], [], [], []
    for row in rows:
        start, duration = row["start"], row["elapsed"]
        if not 0 <= start < seconds:
            raise ValueError("attempt outside measurement window")
        times = row["tokens"]
        if any(a > b for a, b in zip([0] + times, times + [duration])):
            raise ValueError("out-of-order timestamps")
        counts[row["outcome"]] += 1
        if "lag" in row:
            lag.append(row["lag"])
        tokens += sum(start + t < seconds for t in times)
        if row["outcome"] not in ("Length", "Eos"):
            continue
        completed += int(start + duration < seconds)
        total.append(duration)
        if times:
            first.append(times[0])
        if len(times) > 1:
            second.append(times[1] - times[0])
            later.extend(b - a for a, b in zip(times[1:], times[2:]))
            tpot.append((times[-1] - times[0]) / (len(times) - 1))
    attempted = counts.total()
    rejected = counts["overload"]
    cancelled = counts["disconnect"] + counts["SlowConsumer"]
    failures = attempted - len(total) - rejected - cancelled
    return dict(
        attempts=attempted,
        missed_sends=missed,
        outcomes=dict(counts),
        complete_in_window=completed,
        delivered_tokens=tokens,
        requests_s=completed / seconds,
        tokens_s=tokens / seconds,
        rejection_rate=rejected / max(1, attempted),
        error_rate=failures / max(1, attempted),
        cancellation_rate=cancelled / max(1, attempted - rejected),
        ttft_ms=distribution(first),
        first_gap_ms=distribution(second),
        subsequent_gap_ms=distribution(later),
        tpot_ms=distribution(tpot),
        end_to_end_ms=distribution(total),
        launch_lag_ms=distribution(lag),
    )


def aggregate(windows):
    # Never average percentiles. Show variation in throughput across windows.
    keys = ("requests_s", "tokens_s")
    return {
        k: dict(
            min=min(w[k] for w in windows),
            max=max(w[k] for w in windows),
            median=statistics.median(w[k] for w in windows),
        )
        for k in keys
    }


def engine_delta(before, after):
    keys = (
        "tokenizer_queue_micros",
        "tokenize_micros",
        "driver_queue_micros",
        "queue_micros",
        "accepted",
        "terminated",
        "output_tokens",
        "batches",
        "cancellations",
        "slow_consumers",
        "backend_failures",
        "evictions",
        "prefix_hit_tokens",
        "computed_prefill_tokens",
    )
    result = {k: after[k] - before[k] for k in keys}
    if after["observations"]:
        result["observations"] = {
            k: v - before["observations"][k]
            for k, v in after["observations"].items()
            if k not in ("peak_active_pages", "max_prefill_wait_us")
        }
        result["including_warmup"] = {
            k: after["observations"][k]
            for k in ("peak_active_pages", "max_prefill_wait_us")
        }
    return result
