"""CUDA validation orchestration for a clean Linux checkout (Python 3.11+)."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path

SNAPSHOT = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
ASSETS = ("config.json", "tokenizer.json", "model.safetensors")
BUILD = ["--locked", "--release", "--features", "cuda"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Incomplete(Exception):
    """Execution did not establish enough evidence to decide correctness."""


def check_test(output, marker):
    # Rust's --exact filter also succeeds if no test matches.
    if "test result: ok. 1 passed; 0 failed; 0 ignored;" not in output:
        raise Incomplete("expected exactly one executed Rust test")
    records = [
        line.split(marker, 1)[1].strip()
        for line in output.splitlines()
        if marker in line
    ]
    if len(records) != 1:
        raise Incomplete(f"expected one {marker} record")
    return records[0]


def check_evidence(record, run_id, suite):
    expected = {"prompts": (4, 30, 0), "boundaries": (10, 28, 140)}
    if record.get("run_id") != run_id or record.get("suite") != suite:
        raise Incomplete(f"missing or stale {suite} evidence")
    if (record.get("device"), record.get("dtype"), record.get("snapshot")) != (
        "cuda:0",
        "f32",
        SNAPSHOT,
    ):
        raise RuntimeError(f"wrong device, precision or snapshot for {suite}")
    counts = tuple(record.get(k) for k in ("cases", "tokens", "logits"))
    if counts != expected[suite]:
        raise Incomplete(f"unexpected {suite} counts {counts}")


class Run:
    def __init__(self, mode):
        self.mode = mode
        self.directory = Path("target/m6a") / uuid.uuid4().hex
        self.directory.mkdir(parents=True)
        self.log = self.directory / "run.log"
        self.log.touch()
        self.env = dict(
            os.environ,
            M6_RUN_ID=self.directory.name,
            CARGO_TARGET_DIR=str(Path("target").resolve()),
        )
        self.info = {"schema_version": 1, "run_id": self.directory.name}
        self.result = dict(self.info, mode=mode, status="INCOMPLETE", stages=[])
        self.stage = "checkout"
        self.save()

    def save(self):
        self.result["stage"] = self.stage
        for name, value in (("environment", self.info), ("correctness", self.result)):
            dest = self.directory / (name + ".json")
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(value, indent=2) + "\n")
            tmp.replace(dest)
        gpu = self.info.get("gpu", {})
        lines = [
            "# M6 Phase A · " + self.result["status"],
            f"Run {self.directory.name} · {self.mode} · {self.stage}",
            "Revision " + self.info.get("git_commit", "unknown"),
            (
                f"GPU {gpu.get('name', 'unknown')} · compute capability "
                f"{gpu.get('compute_cap', 'unknown')} · driver "
                f"{gpu.get('driver_version', 'unknown')} · nvcc "
                f"{self.info.get('nvcc_version', 'unknown')}"
            ),
            "Completed stages " + ", ".join(self.result["stages"]),
            self.result.get("detail", ""),
        ]
        (self.directory / "report.md").write_text("\n\n".join(lines) + "\n")

    def command(self, *args, seconds=60, quiet=False):
        # GNU timeout terminates the process group, including cargo's children.
        proc = subprocess.run(
            ["timeout", "--kill-after=10", str(seconds), *args],
            check=False,
            env=self.env,
            text=True,
            capture_output=True,
        )
        with self.log.open("a") as log:
            print(f"[{self.stage}] {args[0]} (exit {proc.returncode})", file=log)
            if not quiet:
                log.write(proc.stdout)
            log.write(proc.stderr)
        if proc.returncode in (124, 137):
            raise Incomplete(f"{args[0]} exceeded its time budget")
        if proc.returncode:
            raise RuntimeError(f"{args[0]} exited {proc.returncode}, see run.log")
        return proc.stdout.strip() if not quiet else proc.stderr.strip()

    def test(self, target, name, marker):
        out = self.command(
            "cargo",
            "test",
            *BUILD,
            *target,
            name,
            "--",
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
            seconds=1800,
        )
        return check_test(out, marker)

    def checkout(self):
        revision = self.command("git", "rev-parse", "HEAD")
        self.info["git_commit"] = revision
        if revision != self.env.get("M6_COMMIT", revision) or self.command(
            "git", "status", "--porcelain"
        ):
            raise Incomplete("expected a clean checkout of the requested commit")
        self.info["cargo_lock_sha256"] = digest(Path("Cargo.lock"))
        packages = tomllib.loads(Path("Cargo.lock").read_text())["package"]
        self.info["dependencies"] = {
            p["name"]: p["version"]
            for p in packages
            if p["name"].startswith("candle-") or p["name"] == "cudarc"
        }

    def preflight(self):
        for tool in ("rustc", "cargo", "nvidia-smi", "nvcc"):
            if not shutil.which(tool):
                raise Incomplete(f"missing {tool} on PATH")
        for tool in ("rustc", "cargo", "nvcc"):
            self.info[tool] = self.command(tool, "--version")
        version = re.search(r"\brelease (\d+\.\d+),(?: V([\d.]+))?", self.info["nvcc"])
        if version:
            self.info["nvcc_version"] = version[2] or version[1]
        fields = "name,uuid,compute_cap,driver_version,memory.free"
        gpu = self.command(
            "nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"
        ).splitlines()
        if len(gpu) != 1:
            raise Incomplete("this profile requires one NVIDIA GPU")
        data = dict(zip(fields.split(","), gpu[0].split(", "), strict=True))
        self.info["gpu"] = data
        # cudarc 0.16.6 selects its bindings from nvcc at build time.
        supported = {
            "11.4",
            "11.5",
            "11.6",
            "11.7",
            "11.8",
            "12.0",
            "12.1",
            "12.2",
            "12.3",
            "12.4",
            "12.5",
            "12.6",
            "12.8",
            "12.9",
        }
        if not version or version[1] not in supported:
            raise Incomplete(
                "Unsupported nvcc for locked cudarc 0.16.6. Select CUDA Toolkit 12.6 "
                "on PATH or enable USE_CUDA_126 in the Colab notebook."
            )
        mask = self.env.get("CUDA_VISIBLE_DEVICES", "0")
        if mask not in ("0", data["uuid"]):
            raise Incomplete("CUDA visibility does not match device 0")
        self.env["CUDA_COMPUTE_CAP"] = data["compute_cap"].replace(".", "")
        self.info["device"] = "cuda:0"
        self.info["dtype"] = "f32"
        if (
            self.test(["--test", "device"], "cuda_tensor_probe", "M6_PROBE ")
            != "cuda:0"
        ):
            raise RuntimeError("CUDA tensor probe used the wrong device")

    def smoke(self):
        if not self.env.get("MODEL_DIR"):
            raise Incomplete("set MODEL_DIR to the pinned SmolLM2-135M snapshot")
        model = Path(self.env["MODEL_DIR"]).resolve()
        self.info["snapshot"] = SNAPSHOT
        self.info["assets_sha256"] = {name: digest(model / name) for name in ASSETS}
        self.command("cargo", "build", *BUILD, "--bin", "generate", seconds=1800)
        prompt = json.loads(Path("tests/fixtures/smollm2-135m.json").read_text())[0][
            "prompt"
        ]
        diagnostics = self.command(
            "target/release/generate",
            "--device",
            "cuda:0",
            str(model),
            prompt,
            "8",
            seconds=180,
            quiet=True,
        )
        if (
            "device=cuda:0 dtype=f32 backend=contiguous" not in diagnostics
            or "terminal=Some(Length) tokens=8 " not in diagnostics
        ):
            raise RuntimeError("expected eight CUDA FP32 tokens")
        if (
            self.test(["--lib"], "model::lifecycle::cuda_lifecycle", "M6_LIFECYCLE ")
            != "cuda:0"
        ):
            raise RuntimeError("CUDA lifecycle check used the wrong device")

    def correctness(self):
        suites = self.result["evidence"] = {}
        for key, target, test in (
            ("prompts", ["--test", "model"], "contiguous_cuda_matches_reference"),
            ("boundaries", ["--lib"], "model::boundaries::cuda_boundary_logits"),
        ):
            record = json.loads(self.test(target, test, "M6_EVIDENCE "))
            check_evidence(record, self.directory.name, key)
            suites[key] = record
            self.save()
        if self.command("git", "rev-parse", "HEAD") != self.info[
            "git_commit"
        ] or self.command("git", "status", "--porcelain"):
            raise Incomplete("checkout changed during verification")
        self.result.update(
            matched_token_ids=sum(s["tokens"] for s in suites.values()),
            matched_logits=sum(s["logits"] for s in suites.values()),
            detail="Matched 58 greedy IDs and 140 candidate logits on CUDA device 0.",
        )

    def run(self):
        print(self.directory, flush=True)
        try:
            for name in ("checkout", "preflight", "smoke", "correctness"):
                self.stage = name
                self.save()
                print("Running", name, flush=True)
                getattr(self, name)()
                self.result["stages"].append(name)
                if self.mode == name:
                    break
            if self.mode == "correctness":
                self.result["status"] = "PASS"
            else:
                self.result["detail"] = (
                    "Requested checks succeeded. Full numerical validation pending."
                )
            return 0
        except (Incomplete, FileNotFoundError, KeyboardInterrupt) as exc:
            self.result["detail"] = str(exc) or "interrupted"
            return 2
        except Exception as exc:  # noqa: BLE001 - Record any runner failure in the ZIP.
            self.result.update(status="FAIL", detail=str(exc))
            return 1
        finally:
            self.save()
            print((self.directory / "report.md").read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "smoke", "correctness"])
    sys.exit(Run(parser.parse_args().mode).run())
