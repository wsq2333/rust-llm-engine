"""Release loopback workloads. The model-free server is private to each run."""

import argparse
import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from client import (
    check_drain,
    clock,
    environment,
    output,
    prompt,
    server,
    stream,
)
from report import aggregate, engine_delta, summarize


def traffic(port, spec, seconds, clients, rate):
    """Closed loop replaces completed jobs. Open loop never queues late sends."""
    started = clock()
    end = started + seconds
    missed = index = 0
    pending, results = set(), []
    lengths, caps = spec["prompt_lengths"], spec["output_caps"]

    def one(i, scheduled):
        text = prompt(
            spec["seed"], i, lengths[i % len(lengths)], spec["shared_prefix_ratio"]
        )
        cap = caps[(i // len(lengths)) % len(caps)]
        result = stream(port, text, cap, window_end=end)
        if result is None:
            return None
        reason, times, duration, start = result
        return dict(
            index=i,
            start=start - started,
            elapsed=duration,
            tokens=times,
            outcome=reason,
            lag=0 if scheduled is None else start - scheduled,
        )

    def collect(done):
        nonlocal missed
        for job in done:
            row = job.result()
            if row is None:
                missed += 1
            else:
                if len(results) >= 100_000:
                    raise RuntimeError("observation limit reached, shorten the window")
                results.append(row)

    with ThreadPoolExecutor(clients) as executor:
        while clock() < end:
            if rate:
                scheduled = started + index / rate
                if scheduled >= end:
                    break
                time.sleep(max(0, scheduled - clock()))
                done = {job for job in pending if job.done()}
                pending -= done
                collect(done)
                if len(pending) >= clients or clock() - scheduled >= 1 / rate:
                    missed += 1
                else:
                    pending.add(executor.submit(one, index, scheduled))
                index += 1
            else:
                while len(pending) < clients:
                    pending.add(executor.submit(one, index, None))
                    index += 1
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                collect(done)
        collect(pending)
    if rate:
        missed += max(0, seconds * rate - index)
    if not results:
        raise RuntimeError("no measured responses")
    return results, missed


def window(spec, seconds, clients, rate, running, cache, observe):
    launch = clock()
    with server(running, cache, observe) as (port, _):
        startup = clock() - launch
        for i in range(spec["warmup"]):
            if stream(port, "t4093 " * 16, 4)[0] != "Length":
                raise RuntimeError("warm-up failed")
        base = check_drain(port, spec["warmup"], clock() + 10)
        rows, missed = traffic(port, spec, seconds, clients, rate)
        result = summarize(rows, seconds, missed)
        accepted = result["attempts"] - result["outcomes"].get("overload", 0)
        final = check_drain(port, base["accepted"] + accepted, clock() + 10)
        delta = engine_delta(base, final)
        if (
            delta["accepted"] != delta["terminated"]
            or result["error_rate"]
            or delta["output_tokens"] != sum(len(row["tokens"]) for row in rows)
        ):
            raise RuntimeError("incomplete workload")
        result.update(startup_s=startup, engine=delta)
        return result, rows


def run(args):
    spec = json.loads(Path(args.workload).read_text())
    if spec["version"] != 1:
        raise ValueError("unknown workload format")
    if not args.name.replace("-", "").isalnum():
        raise ValueError("expected a simple profile name")
    profiles = [(n, 0) for n in spec["concurrency"]] + [
        (48, r) for r in spec["arrival_rates"]
    ]
    if args.clients is not None:
        profiles = [(args.clients, args.rate)]
    seconds = args.seconds or spec["seconds"]
    repeats = args.repeats or spec["repeats"]
    if not (0 < seconds <= 300 and 1 <= repeats <= 10):
        raise ValueError("expected 1..300 seconds and 1..10 repeats")
    if not (
        0 < spec["warmup"] <= 1000
        and spec["prompt_lengths"]
        and spec["output_caps"]
        and min(spec["prompt_lengths"]) >= 1
        and min(spec["output_caps"]) >= 1
        and max(spec["prompt_lengths"]) + max(spec["output_caps"]) <= 2048
    ):
        raise ValueError("invalid workload sizes")
    if not 0 <= spec["shared_prefix_ratio"] <= 1:
        raise ValueError("invalid shared prefix fraction")
    for clients, rate in profiles:
        if not (1 <= clients <= 64 and 0 <= rate <= 5000):
            raise ValueError("invalid client count or arrival rate")
        name = f"{args.name}-c{clients}-r{rate}"
        summary = dict(
            **environment(),
            workload=spec,
            seconds=seconds,
            clients=clients,
            rate=rate,
            running=args.running,
            cache=not args.no_cache,
            observe=not args.no_observe,
        )
        runs = []
        for repeat in range(repeats):
            result, rows = window(
                spec,
                seconds,
                clients,
                rate,
                args.running,
                not args.no_cache,
                not args.no_observe,
            )
            with output(f"{name}-{repeat}.jsonl").open("w") as trace:
                for row in rows:
                    print(json.dumps(row), file=trace)
            runs.append(result)
            print(
                name,
                repeat,
                round(result["requests_s"], 2),
                result["outcomes"],
                flush=True,
            )
        summary.update(windows=runs, spread=aggregate(runs))
        output(f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", default="benchmarks/workloads/mixed.json")
    parser.add_argument("--name", default="mixed")
    parser.add_argument("--clients", type=int)
    parser.add_argument("--rate", type=int, default=0)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--running", type=int, default=8)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-observe", action="store_true")
    run(parser.parse_args())
