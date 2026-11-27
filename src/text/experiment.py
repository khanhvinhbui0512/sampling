"""Plan, reference-check and sample one shard of the paired LLaDA comparison."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .assets import checkpoint, dataset, mbpp_dataset
from .benchmarks import preflight, source_records
from .grading import public_inputs
from .llada_pilot import LLaDA, POLICIES, draw_row, encode_prompt, load_model
from .verify_checkpoint import CHILD, PARENT


BUDGETS = (128, 256)
LENGTH, BLOCK, SHARDS = 256, 32, 4


def atomic_text(path, content):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def pilot_rate():
    supplied = os.getenv("TEXT_PILOT_LOG")
    paths = [Path(supplied)] if supplied else [
        Path("outputs/text/1661/samples.jsonl"), Path("outputs/text/1661/summary.jsonl"),
        Path.home() / "data/logs/nam_llada-1661.out"]
    for path in paths:
        if not path.exists():
            if supplied:
                raise FileNotFoundError(path)
            continue
        rows = []
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and "model_nfe" in row and "sampling_seconds" in row:
                    rows.append(row)
        totals = [r for r in rows if r.get("view") == "equal_draws_and_cap"]
        measured = totals or [r for r in rows if "draw" in r and "view" not in r]
        nfe = sum(r["model_nfe"] for r in measured)
        if nfe:
            seconds = sum(r["sampling_seconds"] + r.get("grading_seconds", 0) for r in measured)
            if seconds > 0:
                return seconds / nfe, str(path)
    return 0.08, "fallback"


def allocate(ids, rate):
    # Reserve eight of forty allocated GPU-hours for startup, slower prompts and sandbox work.
    slots = math.floor(32 * 3600 / (rate * sum(BUDGETS) * 6) + 1e-9)
    ranked = sorted(ids, key=lambda t: hashlib.sha256(("text-v2/" + t).encode()).digest())
    human = [t for t in ranked if t.startswith("HumanEval/")]
    mbpp = [t for t in ranked if t.startswith("MBPP/")]
    if slots < len(human) + 3:
        raise ValueError(f"At {rate:.4f}s/NFE, full HumanEval and a pass@2 cohort on both suites exceed the budget.")
    # Give slower measured runs a paired pass@2 cohort on each benchmark, then maximize coverage.
    order = human.copy()
    for h, m in zip(human[:16], mbpp[:16]):
        order.extend((h, m, m))
    order.extend(mbpp[16:])
    order.extend(human[16:])
    order.extend(mbpp[16:])
    draws = dict.fromkeys(ids, 0)
    for task_id in order[:slots]:
        draws[task_id] += 1
    return draws


def model_spec():
    name = os.environ.get("LLADA_CHECKPOINT", PARENT)
    manifest = Path(os.getenv("LLADA_MANIFEST", "docs/llada15_checkpoint.json"))
    models = json.loads(manifest.read_text())["models"] if manifest.exists() else {}
    if Path(name).is_dir():
        name = str(Path(name).resolve())
        revision = os.getenv("LLADA_REVISION") or Path(name).name
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            revision = None
        repo = next((key for key, m in models.items() if m["revision"] == revision), None)
        if repo is None:
            repo = next((key for key in (PARENT, CHILD) if key.split("/")[1] == Path(name).name), None)
    else:
        repo = name
        revision = os.getenv("LLADA_REVISION") or models.get(repo, {}).get("revision")
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise ValueError("Run src.text.verify_checkpoint to pin the Hub SHA, or set LLADA_REVISION.")
    override = os.getenv("TEXT_POLICIES")
    if not override and repo not in (PARENT, CHILD):
        raise ValueError("Set TEXT_POLICIES for an unidentified local snapshot.")
    policies = override.split() if override else (list(POLICIES) if repo == PARENT else ["base", "vgb"])
    if not policies or len(set(policies)) != len(policies) or not set(policies) <= set(POLICIES):
        raise ValueError(f"Invalid policy selection {policies}")
    return dict(checkpoint=name, revision=revision, repository=repo, policies=policies)


def prepare(out, shard, cache):
    (cache / "task-c").mkdir(parents=True, exist_ok=True)
    human, mbpp = dataset(cache), mbpp_dataset(cache)
    records = source_records(human, mbpp)
    rate, source = pilot_rate()
    draws = allocate([t for t, _ in records], rate)
    spec = model_spec()
    plan = dict(**spec, budgets=list(BUDGETS), length=LENGTH, block_length=BLOCK, shards=SHARDS,
                sec_per_nfe=rate, rate_source=source, draws=draws,
                data_sha256={p: hashlib.sha256(f.read_bytes()).hexdigest()
                             for p, f in (("HumanEval", human), ("MBPP", mbpp))},
                code_sha256=source_digest())
    nfe = sum(draws.values()) * sum(BUDGETS)
    shard_nfe = sum(draws[t] for t, _ in records[shard::SHARDS]) * sum(BUDGETS)
    print(f"Pre-exclusion NFE per policy {nfe}. Rate {rate:.5f} s/NFE ({source}). "
          f"Checkpoint {nfe * len(spec['policies']) * rate / 3600:.2f} GPU-h, "
          f"shard {shard_nfe * len(spec['policies']) * rate / 3600:.2f} GPU-h, "
          f"both checkpoints {nfe * 6 * rate / 3600:.2f} GPU-h before reserve.", flush=True)
    for benchmark in ("HumanEval", "MBPP"):
        counts = [n for t, n in draws.items() if t.startswith(benchmark + "/")]
        print(f"{benchmark}: {sum(n > 0 for n in counts)} scheduled, {counts.count(2)} with two draws.", flush=True)
    path = out / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != plan:
            raise ValueError("Run configuration, code or input changed. Use a fresh run ID.")
    else:
        atomic_text(path, json.dumps(plan, indent=2))
    if (out / "preflight.json").exists():
        return
    audit, cases = [], []
    for index in range(shard, len(records), SHARDS):
        task_id, record = records[index]
        case, status = preflight(task_id, record)
        audit.append(dict(index=index, task_id=task_id, draws=draws[task_id], **status))
        if case and draws[task_id]:
            cases.append(dict(index=index, **case))
        if not case or status.get("public_reference") != "pass":
            print(task_id, status, flush=True)
    atomic_text(out / "cases.json", json.dumps(cases))
    atomic_text(out / "preflight.json", json.dumps(audit, indent=2))


def source_digest():
    sha = hashlib.sha256()
    for directory in (Path(__file__).parent, Path(__file__).resolve().parents[1] / "algorithms"):
        for path in sorted(directory.glob("*.py")):
            if path.name.startswith("test_") or path.name == "merge.py":
                continue
            sha.update(path.name.encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def sample_shard(out, cache):
    if (out / "samples.jsonl").is_file():
        print(f"Finished shard {out}, skipping.")
        return
    plan = json.loads((out / "plan.json").read_text())
    cases = json.loads((out / "cases.json").read_text())
    parts = out / "tasks"
    parts.mkdir(exist_ok=True)
    pending = [c for c in cases if not (parts / f"{c['index']}.jsonl").exists()]
    if pending:
        path = checkpoint(cache, plan["checkpoint"], plan["revision"])
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        model, tokenizer, mask_id, metadata = load_model(path)
    policies = plan["policies"]
    for case in pending:
        index = case["index"]
        prompt = encode_prompt(tokenizer, case)
        prompt_sha = hashlib.sha256(json.dumps(prompt.tolist()).encode()).hexdigest()
        public = public_inputs(case)
        rows = []
        for cap in BUDGETS:
            for draw in range(plan["draws"][case["task_id"]]):
                seed = 100003 * index + draw
                offset = (index + draw) % len(policies)
                for policy in policies[offset:] + policies[:offset]:
                    harness = LLaDA(model, tokenizer, prompt, mask_id, cap)
                    row = draw_row(harness, case, public, policy, LENGTH, seed, BLOCK)
                    row.update(draw=draw, budget=cap, length=LENGTH, block_length=BLOCK,
                               prompt_ids_sha256=prompt_sha, prompt_tokens=prompt.shape[1],
                               revision=plan["revision"], **metadata)
                    rows.append(json.dumps(row) + "\n")
        atomic_text(parts / f"{index}.jsonl", "".join(rows))
        print(f"Finished {case['task_id']} ({len(rows)} draws)", flush=True)
    atomic_text(out / "samples.jsonl", "".join((parts / f"{c['index']}.jsonl").read_text() for c in cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "sample"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    args = parser.parse_args()
    cache = Path(os.environ["HF_HOME"])
    if args.stage == "prepare":
        prepare(args.out, args.shard, cache)
    else:
        sample_shard(args.out, cache)


if __name__ == "__main__":
    main()
