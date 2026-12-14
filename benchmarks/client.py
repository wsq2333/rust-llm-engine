"""Loopback client shared by the Linux benchmark and drain tests."""

import http.client
import json
import os
import platform
import random
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

clock = time.monotonic


def environment():
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        platform.machine(),
    )
    return dict(
        cpu=cpu,
        revision=os.environ["M5_REVISION"],
        platform=platform.platform(),
        rust=subprocess.check_output(["rustc", "-V"], text=True).strip(),
        backend="mock",
        delay_ms=1,
        profile="release",
        model=None,
    )


@contextmanager
def server(limit=8, cache=True, observe=True):
    args = [
        "target/release/benchmark",
        "mock",
        str(limit),
        str(cache).lower(),
        str(observe).lower(),
    ]
    proc = subprocess.Popen(args, stderr=subprocess.PIPE, text=True)
    try:
        line = proc.stderr.readline()
        if not line.startswith("listening on 127.0.0.1:"):
            raise RuntimeError(line)
        yield int(line.rsplit(":", 1)[1]), proc.pid
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def metrics(port):
    with connection(port) as conn:
        conn.request("GET", "/metrics")
        return json.load(conn.getresponse())


@contextmanager
def connection(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        yield conn
    finally:
        conn.close()


def prompt(seed, index, length, share):
    """Use two base-4096 digits of the index to distinguish private tails."""
    shared = int(length * share) // 8 * 8
    rng = random.Random((seed << 32) + index)
    unique = [index % 4096, index // 4096 % 4096]
    while len(unique) < length - shared:
        unique.append(rng.randrange(4096))
    return " ".join(["t4095"] * shared + [f"t{n}" for n in unique[: length - shared]])


def stream(port, text, cap, mode="normal", *, window_end=None):
    body = json.dumps({"prompt": text, "max_new_tokens": cap})
    slow_before = metrics(port)["slow_consumers"] if mode == "stall" else None
    times = []
    with connection(port) as conn:
        start = clock()
        if window_end is not None and start >= window_end:
            return None

        def finish(outcome, arrivals, duration):
            result = (outcome, arrivals, duration)
            return (*result, start) if window_end is not None else result

        conn.request("POST", "/generate", body, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status == 429:
                return finish("overload", [], clock() - start)
            if response.status != 200:
                raise RuntimeError(f"unexpected status {response.status}")
            if mode == "stall":
                deadline = clock() + 8
                while metrics(port)["slow_consumers"] == slow_before:
                    if clock() >= deadline:
                        raise RuntimeError("slow stream did not hit backpressure")
                    time.sleep(0.025)
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                arrival = clock() - start
                event = json.loads(line[6:])
                if "reason" in event:
                    if event["reason"] == "Length" and len(times) != cap:
                        raise RuntimeError("truncated token stream")
                    return finish(event["reason"], times, arrival)
                if event.get("id") != (3 if mode == "stall" else 1):
                    raise RuntimeError("unexpected mock token")
                times.append(arrival)
                if mode == "cancel":
                    if conn.sock:
                        conn.sock.shutdown(socket.SHUT_RDWR)
                    return finish("disconnect", times, arrival)
    raise RuntimeError("missing terminal event")


def check_drain(port, expected, deadline):
    while clock() < deadline:
        snapshot = metrics(port)
        if snapshot["accepted"] == snapshot["terminated"] == expected and not any(
            snapshot[k]
            for k in (
                "active_pages",
                "waiting",
                "running",
                "in_flight",
                "batch_pins",
                "committed_pages",
            )
        ):
            if snapshot["free_pages"] + snapshot["cache_only_pages"] != 256:
                raise RuntimeError("pool accounting mismatch")
            if (
                snapshot["cached_pages"] != snapshot["cache_only_pages"]
                or snapshot["backend_failures"]
            ):
                raise RuntimeError("cache accounting or backend failure")
            return snapshot
        time.sleep(0.05)
    raise RuntimeError(f"missed drain deadline for {expected} accepted requests")


def output(name):
    path = Path("target/m5") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
