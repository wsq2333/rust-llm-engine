"""Exercise the validation verdict without initializing a GPU."""

import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from validate_cuda import SNAPSHOT, Incomplete, Run, check_evidence, check_test


def record(run_id, suite="prompts"):
    return {
        "run_id": run_id,
        "suite": suite,
        "device": "cuda:0",
        "dtype": "f32",
        "snapshot": SNAPSHOT,
        "cases": 4 if suite == "prompts" else 10,
        "tokens": 30 if suite == "prompts" else 28,
        "logits": 0 if suite == "prompts" else 140,
    }


class ValidationTest(unittest.TestCase):
    def test_t4_preflight_uses_compiler_version_with_the_same_driver(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            redirect_stdout(io.StringIO()),
            patch("validate_cuda.shutil.which", return_value="/bin/tool"),
        ):
            for release, version, code in (
                ("13.0", "13.0.88", 2),
                ("12.6", "12.6.85", 0),
            ):
                run = Run("preflight")
                run.env["CUDA_VISIBLE_DEVICES"] = "0"
                output = [
                    "rustc",
                    "cargo",
                    f"Cuda compilation tools, release {release}, V{version}",
                    "Tesla T4, GPU-test, 7.5, 580.82.07, 14913",
                ]
                with (
                    patch.object(run, "checkout"),
                    patch.object(run, "command", side_effect=output),
                    patch.object(run, "test", return_value="cuda:0") as probe,
                ):
                    self.assertEqual(run.run(), code)
                report = (run.directory / "report.md").read_text()
                for field in ("Tesla T4", "580.82.07", version, "INCOMPLETE"):
                    self.assertIn(field, report)
                if code == 2:
                    self.assertIn("USE_CUDA_126", report)
                    probe.assert_not_called()
                else:
                    self.assertEqual(run.env["CUDA_COMPUTE_CAP"], "75")
                    probe.assert_called_once()

    def test_filter_must_execute_one_test(self):
        summary = "test result: ok. 1 passed; 0 failed; 0 ignored; 3 filtered out;"
        marker = "M6_PROBE "
        evidence = "test cuda_tensor_probe ... M6_PROBE cuda:0\nok\n"
        self.assertEqual(check_test(evidence + summary, marker), "cuda:0")
        for output in (
            summary,
            evidence + "test result: ok. 0 passed",
            evidence * 2 + summary,
        ):
            with self.assertRaises(Incomplete):
                check_test(output, marker)

    def test_stale_partial_or_wrong_execution(self):
        for change in (
            {"run_id": "old"},
            {"tokens": 29},
            {"suite": "boundaries"},
            {"cases": None},
        ):
            with self.assertRaises(Incomplete):
                check_evidence(record("new") | change, "new", "prompts")
        for change in (
            {"device": "cpu"},
            {"device": "cuda:1"},
            {"dtype": "f16"},
            {"snapshot": "unknown"},
        ):
            with self.assertRaises(RuntimeError):
                check_evidence(record("new") | change, "new", "prompts")

    def test_verdict_and_artifact_isolation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            redirect_stdout(io.StringIO()),
        ):
            for mode, outcome, code in (
                ("smoke", "INCOMPLETE", 0),
                ("correctness", "PASS", 0),
                ("correctness", "INCOMPLETE", 2),
                ("correctness", "FAIL", 1),
            ):
                run = Run(mode)
                run.info["git_commit"] = "rev"
                evidence = [
                    json.dumps(record(run.directory.name)),
                    json.dumps(record(run.directory.name, "boundaries")),
                ]
                if code == 2:
                    evidence[1] = Incomplete("interrupted")
                if code == 1:
                    evidence[0] = RuntimeError("numerical mismatch")
                with (
                    patch.object(run, "checkout"),
                    patch.object(run, "preflight"),
                    patch.object(run, "smoke"),
                    patch.object(run, "test", side_effect=evidence),
                    patch.object(run, "command", side_effect=["rev", ""]),
                ):
                    self.assertEqual(run.run(), code)
                result = json.loads((run.directory / "correctness.json").read_text())
                self.assertEqual(result["status"], outcome)
                if outcome == "PASS":
                    self.assertEqual(
                        (result["matched_token_ids"], result["matched_logits"]),
                        (58, 140),
                    )
                else:
                    self.assertNotIn("matched_token_ids", result)
            self.assertEqual(len(list(Path("target/m6a").glob("*/report.md"))), 4)


if __name__ == "__main__":
    unittest.main()
