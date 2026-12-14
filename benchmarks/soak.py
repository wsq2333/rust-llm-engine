"""Finite, loopback-only sustained load. Use --smoke for a short wiring check."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from client import (
    check_drain,
    clock,
    environment,
    metrics,
    output,
    prompt,
    server,
    stream,
)


def rss_kib(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("missing RSS sample")


def anonymous_kib(pid):
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        if line.startswith("Anonymous:"):
            return int(line.split()[1])
    raise RuntimeError("missing anonymous memory sample")


def run(profile):
    epochs, load, drain = {
        "smoke": (2, 3, 5),
        "probe": (12, 4, 1),
        "soak": (12, 240, 60),
    }[profile]
    seed = 42
    path = output(f"{profile}.jsonl")
    with path.open("w") as log, server() as (port, pid), ThreadPoolExecutor(40) as pool:

        def record(**row):
            print(json.dumps(row), file=log, flush=True)

        record(
            **environment(),
            epochs=epochs,
            load_seconds=load,
            drain_seconds=drain,
            seed=seed,
        )
        counts = Counter()
        started = clock()
        index = 0
        previous = metrics(port)
        drained = []
        for epoch in range(epochs):
            until = started + epoch * (load + drain) + load
            deadline = until + drain
            # A non-reading client fills its own bounded output buffer.
            reason = stream(port, "stall", 1024, "stall")[0]
            if reason != "SlowConsumer":
                raise RuntimeError(f"stalled stream ended with {reason}")
            counts[reason] += 1
            batch = 0
            sample = clock()
            while clock() < until:
                # Long prompts and repeated prefixes force churn in the 256-page pool.
                burst = batch % 20 == 0
                jobs = []
                for i in range(40 if burst else 8):
                    index += 1
                    length = (32, 128, 512)[index % 3]
                    mode = "cancel" if i % (2 if burst else 7) == 0 else "normal"
                    jobs.append(
                        pool.submit(
                            stream, port, prompt(seed, index, length, 0.5), 64, mode
                        )
                    )
                if profile == "probe" and burst:
                    # The regular samples fall between groups. Observe pressure
                    # while readers are still active in this shorter repeat.
                    wait(jobs, timeout=0.02)
                    record(
                        burst=batch,
                        epoch=epoch,
                        elapsed=clock() - started,
                        rss_kib=rss_kib(pid),
                        stats=metrics(port),
                    )
                for offset, job in enumerate(jobs):
                    reason = job.result(timeout=12)[0]
                    if reason not in ("Length", "disconnect", "overload"):
                        record(
                            failed=reason,
                            epoch=epoch,
                            batch=batch,
                            request_index=index - len(jobs) + offset + 1,
                            elapsed=clock() - started,
                            stats=metrics(port),
                        )
                        raise RuntimeError(f"unexpected outcome {reason}")
                    counts[reason] += 1
                if clock() >= sample:
                    record(
                        epoch=epoch,
                        elapsed=clock() - started,
                        rss_kib=rss_kib(pid),
                        stats=metrics(port),
                    )
                    sample = clock() + 5
                batch += 1
            expected = counts.total() - counts["overload"]
            stats = check_drain(port, expected, deadline)
            if (
                stats["slow_consumers"] != counts["SlowConsumer"]
                or stats["cancellations"] != counts["disconnect"]
            ):
                raise RuntimeError(f"terminal accounting mismatch {counts} {stats}")
            if any(
                stats[key] <= previous[key]
                for key in ("evictions", "prefix_hit_tokens", "output_tokens")
            ):
                raise RuntimeError("cache pressure missing")
            previous = stats
            drained.append(rss_kib(pid))
            record(
                drained=epoch + 1,
                elapsed=clock() - started,
                rss_kib=drained[-1],
                **({"anonymous_kib": anonymous_kib(pid)} if profile == "probe" else {}),
                counts=dict(counts),
                stats=stats,
            )
            print(epoch + 1, counts, drained[-1], flush=True)
            time.sleep(max(0, deadline - clock()))
        record(finished=True, elapsed=clock() - started, drained_kib=drained)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument(
        "--smoke",
        dest="profile",
        action="store_const",
        const="smoke",
        help="check wiring in 16 seconds",
    )
    profiles.add_argument(
        "--probe",
        dest="profile",
        action="store_const",
        const="probe",
        help="sample active queues and anonymous memory over 12 short epochs",
    )
    run(parser.parse_args().profile or "soak")
