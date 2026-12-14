"""Freeze all MATH train subjects and nested MATH-500 cohorts on CECS."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
from urllib.parse import urlencode
from urllib.request import urlopen

from ..experiment import atomic_text
from .grading import MATH_VERIFY_VERSION, last_boxed

BASE = "GSAI-ML/LLaDA-8B-Base"
TRAIN = "EleutherAI/hendrycks_math"
EVAL = "HuggingFaceH4/MATH-500"
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus")
SEED = 20261214


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "big") % (2**63)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n" for row in rows))


def stratified(rows, size, seed):
    if not 0 < size <= len(rows) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Subset size or source IDs are invalid.")
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["id"]):
        groups[row["subject"], row["level"]].append(row)
    rng = random.Random(seed)
    allocations = {}
    for key in sorted(groups):
        rng.shuffle(groups[key])
        allocations[key], _ = divmod(size * len(groups[key]), len(rows))
    priority = sorted(groups, key=lambda key: (-(size * len(groups[key]) % len(rows)), key))
    for key in priority[:size - sum(allocations.values())]:
        allocations[key] += 1
    result = [row for key in sorted(groups) for row in groups[key][:allocations[key]]]
    rng.shuffle(result)
    return result


def eval_cohorts(rows, seed):
    evaluation = stratified(rows, 200, seed)
    eval_ids = {row["id"] for row in evaluation}
    return dict(eval200=evaluation, oracle50=stratified(evaluation, 50, seed + 1),
                pilot10=stratified([row for row in rows if row["id"] not in eval_ids], 10, seed + 2))


def viewer_rows(repo, config, split):
    records = []
    while True:
        query = urlencode(dict(dataset=repo, config=config, split=split, offset=len(records), length=100))
        with urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=120) as stream:
            page = json.load(stream)
        end = min(len(records) + 100, page["num_rows_total"])
        if ([row["row_idx"] for row in page["rows"]] != list(range(len(records), end))
                or any(row.get("truncated_cells") for row in page["rows"])):
            raise ValueError(f"Incomplete {repo}/{config}/{split} page at {len(records)}")
        records.extend(row["row"] for row in page["rows"])
        if len(records) == page["num_rows_total"]:
            return records


def dataset_rows(api, repo, configs, split, cache, requested_revision):
    from datasets import load_dataset

    revision = api.dataset_info(repo, revision=requested_revision).sha
    try:
        rows = {config: list(load_dataset(repo, config, split=split, revision=revision,
                                          cache_dir=str(cache / "datasets"))) for config in configs}
        return rows, dict(revision=revision, source="datasets")
    except (OSError, RuntimeError, ValueError) as exc:
        if requested_revision:
            raise
        print(f"Using dataset viewer for {repo} ({type(exc).__name__})", flush=True)
        rows = {config: viewer_rows(repo, config, split) for config in configs}
        return rows, dict(hub_head=revision, source="viewer", pinned=False)


def record(row, split, subject=None, source_index=None):
    problem = row["problem"].strip()
    if subject is None:
        subject = re.sub(r"[^a-z0-9]+", "_", row["subject"].lower()).strip("_")
    level_label = str(row.get("level")).strip()
    level_match = re.fullmatch(r"(?:Level\s+)?([1-5])", level_label, flags=re.IGNORECASE)
    level = int(level_match[1]) if level_match else 0
    source_id = row.get("unique_id") or row.get("id")
    identity = str(source_id) if source_id is not None else hashlib.sha256(problem.encode()).hexdigest()
    if source_id is None and source_index is not None:
        identity = f"{source_index}/{identity}"
    answer = row.get("answer") or last_boxed(row["solution"])
    if answer:
        answer = last_boxed(answer) or answer.strip()
    return dict(id=f"{split}/{subject}/{identity}", subject=subject, level=level,
                problem=problem, answer=answer, reference_available=bool(answer), source_id=source_id)


def prepare(cache, out):
    from huggingface_hub import HfApi
    from ..assets import checkpoint

    manifest = out / "assets.json"
    if manifest.exists():
        frozen = json.loads(manifest.read_text())
        if frozen.get("base_model") != BASE or not frozen.get("pilot_disjoint"):
            raise ValueError(f"The M1 asset manifest needs a fresh B0 directory: {out}")
        if all(digest(out / name) == sha for name, sha in frozen["files"].items()):
            from ..assets import verify_weights
            verify_weights(Path(frozen["base_checkpoint"]))
            return frozen
        raise ValueError(f"Frozen assets changed in {out}. Use a new asset directory.")
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "task-c").mkdir(exist_ok=True)
    base = checkpoint(cache, BASE, os.getenv("MATH_BASE_REVISION"))
    api = HfApi()
    train, train_meta = dataset_rows(api, TRAIN, SUBJECTS, "train", cache, os.getenv("MATH_TRAIN_REVISION"))
    eval_sets, eval_meta = dataset_rows(api, EVAL, ("default",), "test", cache, os.getenv("MATH_EVAL_REVISION"))
    train_rows = [record(row, "train", subject, index) for subject, group in train.items()
                  for index, row in enumerate(group)]
    eval_rows = [record(row, "eval") for row in eval_sets["default"]]
    if len(train_rows) != 7500 or len(eval_rows) != 500:
        raise ValueError(f"Unexpected source sizes: train={len(train_rows)} eval={len(eval_rows)}")
    if any(not row["reference_available"] for row in eval_rows):
        raise ValueError("MATH-500 has an ungradeable reference.")
    if (len({row["id"] for row in train_rows}) != 7500
            or len({row["id"] for row in eval_rows}) != 500):
        raise ValueError("Source IDs are duplicated.")
    sets = {f"{name}.jsonl": rows for name, rows in
            dict(train=train_rows, math500=eval_rows, **eval_cohorts(eval_rows, SEED)).items()}
    for name, rows in sets.items():
        write_rows(out / name, rows)
    frozen = dict(base_model=BASE, base_checkpoint=str(base), seed=SEED, train=train_meta, evaluation=eval_meta,
                  pilot_disjoint=True, math_verify_version=MATH_VERIFY_VERSION,
                  missing_train_answers=sum(not row["reference_available"] for row in train_rows),
                  files={name: digest(out / name) for name in sets})
    atomic_text(manifest, json.dumps(frozen, indent=2) + "\n")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(prepare(Path(os.environ["HF_HOME"]), args.out)), flush=True)


if __name__ == "__main__":
    main()
