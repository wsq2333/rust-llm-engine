import unittest

from report import aggregate, distribution, summarize


def row(start, times, end, outcome="Length"):
    return dict(start=start, tokens=times, elapsed=end, outcome=outcome)


class MetricsTest(unittest.TestCase):
    def test_monotonic_clock_and_window_edges(self):
        result = summarize(
            [
                row(0, [0.1, 0.3, 0.4, 0.8], 0.9),
                row(0.8, [0.1, 0.4], 0.6),
                row(0.5, [], 0.1, "overload"),
                row(0.5, [], 0.1, "failure"),
            ],
            1,
            3,
        )
        self.assertEqual(result["requests_s"], 1)
        self.assertEqual(result["tokens_s"], 5)
        self.assertEqual(result["missed_sends"], 3)
        self.assertEqual(result["rejection_rate"], 0.25)
        self.assertEqual(result["error_rate"], 0.25)
        self.assertEqual(result["ttft_ms"]["p50"], 100)
        self.assertEqual(result["first_gap_ms"]["p95"], 300)
        self.assertEqual(result["subsequent_gap_ms"]["p95"], 400)
        self.assertEqual(result["tpot_ms"]["p50"], 233.3333)
        self.assertEqual(result["end_to_end_ms"]["n"], 2)
        self.assertIsNone(result["ttft_ms"]["p99"])

    def test_zero_and_single_token_outcomes(self):
        run = summarize([row(0, [], 0.1, "disconnect"), row(0, [0.05], 0.1, "Eos")], 1)
        self.assertEqual(run["cancellation_rate"], 0.5)
        self.assertEqual(run["ttft_ms"]["n"], 1)
        self.assertEqual(run["tpot_ms"]["n"], 0)
        self.assertEqual(aggregate([run, run])["tokens_s"]["median"], 1)
        self.assertEqual(distribution([0.001] * 1000)["p99"], 1)
        with self.assertRaises(ValueError):
            summarize([row(0, [0.2, 0.1], 0.3)], 1)


if __name__ == "__main__":
    unittest.main()
