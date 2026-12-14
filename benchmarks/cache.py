"""Check actual reused positions with unrelated cold keys and primed pairs."""

import json

from client import check_drain, clock, environment, output, server, stream


def run():
    rows = []
    for enabled in (False, True):
        with server(cache=enabled) as (port, _):
            accepted = 0
            for ratio in (0, 0.5, 0.9):
                for length in (32, 128, 512):
                    shared = int(length * ratio) // 8 * 8
                    key = f"t{len(rows) + 10}"
                    for primed in (False, True):
                        private = f"t{len(rows) + 100}"
                        text = " ".join([key] * shared + [private] * (length - shared))
                        before = check_drain(port, accepted, clock() + 5)
                        reason, times, _ = stream(port, text, 16)
                        after = check_drain(port, before["accepted"] + 1, clock() + 5)
                        accepted += 1
                        hits = after["prefix_hit_tokens"] - before["prefix_hit_tokens"]
                        computed = (
                            after["computed_prefill_tokens"]
                            - before["computed_prefill_tokens"]
                        )
                        expected = shared if primed and enabled else 0
                        if (
                            reason != "Length"
                            or hits != expected
                            or computed != length - expected
                        ):
                            raise RuntimeError((reason, hits, computed, expected))
                        rows.append(
                            dict(
                                enabled=enabled,
                                primed=primed,
                                ratio=ratio,
                                length=length,
                                hits=hits,
                                computed=computed,
                                ttft_ms=times[0] * 1000,
                            )
                        )
    output("cache.json").write_text(
        json.dumps(dict(**environment(), cases=rows), indent=2) + "\n"
    )
    print(len(rows), "cache cases passed")


if __name__ == "__main__":
    run()
