"""Resolve Vinh's historical asset layout and validate examples on CECS."""

import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

from src.qm9 import task


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_ROOT = Path("/mnt/data2/vinhbk/sampling-25000")
REPORT = ROOT / "reports/modal-comparison-2026-11-18"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(run_dir):
    root = Path(os.environ.get("SMC_ASSET_ROOT", HISTORICAL_ROOT)).resolve(strict=True)
    source = os.environ.get("SMC_ASSET_SOURCE")
    if not source and root != HISTORICAL_ROOT.resolve():
        raise ValueError("Identify the source volume export or dataset revision in SMC_ASSET_SOURCE.")
    config = yaml.safe_load((ROOT / "config-25000/qm9/qm9_inference.yaml").read_text())
    files = set()
    for section, key in (("model", "model_name"), ("model", "tokenizer_path"),
                         ("verifier", "checkpoint"), ("data", "dataset_dir")):
        relative = Path(config[section][key]).relative_to(HISTORICAL_ROOT)
        path = root / relative
        if not path.exists():
            raise FileNotFoundError(path)
        config[section][key] = str(path)
        if path.is_dir():
            files.update(p for p in path.rglob("*") if p.is_file()
                         and not p.name.startswith("cache-") and "__pycache__" not in p.parts)
        else:
            files.add(path)
    task.configure(config)
    examples = task.load_examples(config["data"]["split"])
    digest = hashlib.sha256()
    for example in examples:
        digest.update(json.dumps(example, sort_keys=True).encode() + b"\n")
    reference = json.loads((REPORT / "comparison.json").read_text())
    if (len(examples) != 6695 or digest.hexdigest() != reference["input_examples_sha256"]
            or task.REWARD_THRESHOLD != reference["reward_threshold"]
            or task.REWARD_MODE != "quantile_indicator"):
        raise ValueError("Validation examples, order or reward differ from the historical run.")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    provenance = {
        "job_id": os.environ["SLURM_JOB_ID"],
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "asset_root": str(root), "asset_source": source or "original sampling-data volume mount",
        "asset_sha256": {str(p.relative_to(root)): sha256(p) for p in sorted(files)},
        "scorer_source_sha256": sha256(ROOT / "src/qm9/task.py"),
        "packages": {p: version(p) for p in ("rdkit", "datasets", "transformers", "torch")},
        "input_examples_sha256": digest.hexdigest(),
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
