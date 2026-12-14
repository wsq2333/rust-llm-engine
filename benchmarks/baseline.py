"""Run representative comparisons sequentially on an otherwise idle host."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple


class Point(NamedTuple):
    clients: int = 8
    rate: int = 0
    running: int = 8
    cache: bool = True
    observe: bool = True


POINTS = {
    "serial": Point(running=1, cache=False),
    "batched": Point(cache=False),
    "untimed": Point(cache=False, observe=False),
    "cached": Point(),
    "light": Point(48, 40),
    "steady": Point(48, 100),
    "saturated": Point(48, 240),
}


def spread(runs, key):
    low, median, high = sorted(w[key] for w in runs)
    return f"{median:.2f} ({low:.2f}–{high:.2f})"


def tails(stats):
    return " / ".join(
        "—" if x is None else f"{x:.2f}"
        for x in (stats[q] for q in ("p50", "p95", "p99"))
    )


def compare(root):
    """Show ranges across independent windows and tails for the middle-throughput run."""
    common = None
    print(
        "| Profile | Attempts | Misses | 429 | Requests/s (range) | Tokens/s (range) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    middle = []
    for name, point in POINTS.items():
        data = json.loads(
            (root / f"{name}-c{point.clients}-r{point.rate}.json").read_text()
        )
        identity = [
            data[k]
            for k in (
                "revision",
                "cpu",
                "platform",
                "rust",
                "backend",
                "delay_ms",
                "profile",
                "workload",
            )
        ]
        if common is None:
            common = identity
        runs = data["windows"]
        if (
            identity != common
            or data["seconds"] != 60
            or len(runs) != 3
            or any(data[key] != value for key, value in point._asdict().items())
        ):
            raise ValueError(f"incompatible or incomplete profile: {name}")
        for run in runs:
            engine = run["engine"]
            if (
                run["error_rate"]
                or run["cancellation_rate"]
                or engine["accepted"] != engine["terminated"]
                or engine["accepted"] + run["outcomes"].get("overload", 0)
                != run["attempts"]
                or engine["accepted"] != run["ttft_ms"]["n"]
                or (
                    point.rate
                    and run["attempts"] + run["missed_sends"] != 60 * point.rate
                )
            ):
                raise ValueError(f"unreconciled window: {name}")
        attempts = sum(w["attempts"] for w in runs)
        missed = sum(w["missed_sends"] for w in runs)
        rejected = sum(w["outcomes"].get("overload", 0) for w in runs)
        print(
            f"| {name} | {attempts} | {missed} | {rejected} | {spread(runs, 'requests_s')} | {spread(runs, 'tokens_s')} |"
        )
        middle.append((name, sorted(runs, key=lambda w: w["requests_s"])[1]))

    print(
        "\n| Profile | Requests | Later gaps | TTFT | First gap | Later gaps (ms) | End to end |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, run in middle:
        print(
            f"| {name} | {run['ttft_ms']['n']} | {run['subsequent_gap_ms']['n']} | {tails(run['ttft_ms'])} | {tails(run['first_gap_ms'])} | {tails(run['subsequent_gap_ms'])} | {tails(run['end_to_end_ms'])} |"
        )


def run_all():
    for name, point in POINTS.items():
        args = [
            "--clients",
            str(point.clients),
            "--rate",
            str(point.rate),
            "--running",
            str(point.running),
        ]
        if not point.cache:
            args.append("--no-cache")
        if not point.observe:
            args.append("--no-observe")
        subprocess.run(
            [sys.executable, "-B", "benchmarks/measure.py", "--name", name, *args],
            check=True,
            timeout=220,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    if not parser.parse_args().report_only:
        run_all()
    compare(Path("target/m5"))
