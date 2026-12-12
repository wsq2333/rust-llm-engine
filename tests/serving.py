"""Socket acceptance checks. Run with the built server path and pinned snapshot."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import http.client
import json
import socket
import subprocess
import sys
import time


@contextmanager
def server(binary, snapshot):
    proc = subprocess.Popen([binary, snapshot, "127.0.0.1:0"], stderr=subprocess.PIPE, text=True)
    try:
        line = proc.stderr.readline()
        assert line.startswith("listening on "), line
        yield int(line.strip().rsplit(":", 1)[1])
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def metrics(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        return json.load(conn.getresponse())
    finally:
        conn.close()


def request(port, prompt, limit):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    body = json.dumps({"prompt": prompt, "max_new_tokens": limit})
    conn.request("POST", "/generate", body, {"Content-Type": "application/json"})
    return conn, conn.getresponse()


def stream(port, prompt, limit):
    conn, response = request(port, prompt, limit)
    try:
        assert response.status == 200, response.status
        assert response.getheader("content-type").startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in response if line.startswith(b"data: ")]
        assert events[-1]["reason"] in ("Eos", "Length")
        return [e["id"] for e in events[:-1]]
    finally:
        response.close()
        conn.close()


def wait_metrics(port, predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = metrics(port)
        if predicate(result):
            return result
        time.sleep(0.02)
    raise AssertionError(result)


def run(port):
    prompt = "The capital of France is the capital of France and the capital of"
    cold = stream(port, prompt, 8)
    m1 = wait_metrics(port, lambda m: m["committed_pages"] == 0 and m["batches"] > 0)
    warm = stream(port, prompt, 8)
    m2 = wait_metrics(port, lambda m: m["committed_pages"] == 0 and m["batches"] > m1["batches"])
    recomputed = m2["computed_prefill_tokens"] - m1["computed_prefill_tokens"]
    assert warm == cold
    assert 0 < recomputed < m1["computed_prefill_tokens"]
    assert m2["prefix_hit_tokens"] == m1["computed_prefill_tokens"] - recomputed
    print("cold positions", m1["computed_prefill_tokens"], "warm", recomputed, "hits", m2["prefix_hit_tokens"])
    # Each request commits more than half the pool, so only one can run at a time.
    # Keep accepted streams open until the bounded waiting queue reports overload.
    with ThreadPoolExecutor(max_workers=40) as pool:
        clients = list(pool.map(lambda _: request(port, "The first thing", 1500), range(40)))
    try:
        statuses = [response.status for _, response in clients]
        assert set(statuses) == {200,429}, statuses
        print("accepted", statuses.count(200), "overloaded", statuses.count(429))
    finally:
        for conn, response in clients:
            if conn.sock:
                conn.sock.shutdown(socket.SHUT_RDWR)
            response.close()
            conn.close()
    stats = wait_metrics(port, lambda m: m["cancellations"] > 0 and m["committed_pages"] == 0)
    assert stats["active_pages"] == 0
    assert stream(port, "The capital of France is", 2) == [260,3575]
    print("disconnected requests cancelled", stats["cancellations"])


if __name__ == "__main__":
    with server(*sys.argv[1:]) as port:
        run(port)
