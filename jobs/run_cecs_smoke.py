"""One bounded allocation: smoke Base, VGR and SMC with shared CECS assets."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise SystemExit("Submit jobs/cecs_smc_smoke.sbatch; GPU work requires Slurm.")
    output = ROOT / "outputs/cecs-smoke" / job_id
    output.mkdir(parents=True, exist_ok=False)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    record = {
        "source_commit": source,
        "job_id": job_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": hashlib.sha256(
            (ROOT / "config-cecs/qm9_inference.yaml").read_bytes()
        ).hexdigest(),
        "scope": "Single-seed API/accounting smoke using earlier CECS assets; no benchmark conclusion.",
        "methods": [],
    }
    try:
        for method in ("Base", "VGR", "SMC"):
            filename = method.lower()
            command = [
                sys.executable,
                "src/qm9/inference.py",
                "--config",
                "config-cecs/qm9_inference.yaml",
                "--algorithm",
                method,
                "--device",
                "cuda",
                "--count",
                "16",
                "--seed",
                "0",
                "--output",
                str(output / (filename + ".jsonl")),
            ]
            if method == "SMC":
                command += ["--particles", "8", "--steps", "32"]
            start = time.perf_counter()
            with (output / (filename + ".log")).open("wb") as log:
                process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            record["methods"].append(
                {
                    "method": method,
                    "command": command,
                    "wall_seconds": time.perf_counter() - start,
                    "exit_code": process.returncode,
                }
            )
            (output / "timing.json").write_text(json.dumps(record, indent=2) + "\n")
            if process.returncode:
                raise SystemExit(f"{method} failed; inspect its log. No automatic retry.")
        subprocess.run(
            [sys.executable, "src/qm9/compare_results.py", "--input-dir", str(output)],
            cwd=ROOT,
            check=True,
        )
    finally:
        (output / "timing.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Smoke outputs:", output)


if __name__ == "__main__":
    main()
