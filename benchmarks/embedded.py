"""Summarize serial control-plane and contiguous CPU runs with warm-up excluded."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from client import environment, output
from report import distribution


def run(mode, length, cap, iterations):
    raw = subprocess.check_output(
        ["target/release/benchmark", mode, str(length), str(cap), str(iterations)],
        text=True,
    )
    result = json.loads(raw)
    system = environment()
    system.pop("delay_ms")
    system.pop("backend")
    if mode == "cpu":
        system["model"] = "SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
        with (Path(os.environ["MODEL_DIR"]) / "model.safetensors").open("rb") as f:
            system["weights_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        sum(result["output_lengths"]) != result["measured_tokens"]
        or len(result["output_lengths"]) != iterations
        or result["metrics_including_warmup"]["terminated"] != iterations + 1
    ):
        raise RuntimeError("incomplete embedded workload")
    elapsed = sum(result["elapsed_ns"]) / 1e9
    result.update(
        **system,
        ttft_ms=distribution([v / 1e9 for v in result["first_ns"]]),
        first_gap_ms=distribution([v / 1e9 for v in result["first_gap_ns"]]),
        subsequent_gap_ms=distribution([v / 1e9 for v in result["later_gaps_ns"]]),
        e2e_ms=distribution([v / 1e9 for v in result["elapsed_ns"]]),
        requests_s=iterations / elapsed,
        tokens_s=result["measured_tokens"] / elapsed,
    )
    output(f"embedded-{mode}-{length}-{cap}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(mode, length, cap, round(result["tokens_s"], 2), result["ttft_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("sim", "cpu"))
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    for size in (32, 128, 512):
        run(args.mode, size, 16, args.iterations)
