"""Merge complete array shards and summarize matched draws. Optionally pair two runs."""

import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path
import random

from .experiment import SHARDS, atomic_text
from .llada_pilot import reports


def read_run(root):
    rows, audit, plan = [], {}, None
    prompt_hashes = {}
    for shard in range(SHARDS):
        path = root / f"shard-{shard}"
        current = json.loads((path / "plan.json").read_text())
        if plan and current != plan:
            raise ValueError(f"Plan mismatch in {path}")
        plan = current
        expected = set()
        for task in json.loads((path / "preflight.json").read_text()):
            key = task["task_id"]
            if (key in audit or task["draws"] != plan["draws"][key]
                    or task["index"] % SHARDS != shard):
                raise ValueError(f"Inconsistent preflight for {key} in {path}")
            audit[key] = task
            if "exclusion" not in task:
                expected.update((key, b, p, d) for b in plan["budgets"] for p in plan["policies"]
                                for d in range(task["draws"]))
        with (path / "samples.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                key = r["task_id"]
                expected.remove((key, r["budget"], r["policy"], r["draw"]))
                if (r["seed"] != 100003 * audit[key]["index"] + r["draw"]
                        or r["revision"] != plan["revision"] or not 0 < r["model_nfe"] <= r["budget"]
                        or prompt_hashes.setdefault(key, r["prompt_ids_sha256"]) != r["prompt_ids_sha256"]):
                    raise ValueError(f"Unpaired draw in {path}: {key}")
                rows.append(r)
        if expected:
            raise ValueError(f"{path} missing {len(expected)} draws")
    if set(audit) != set(plan["draws"]):
        raise ValueError("Incomplete reference preflight")
    rows.sort(key=lambda r: (r["task_id"], r["draw"]))
    return plan, audit, rows, prompt_hashes


def pass_at_k(n, c, k):
    return 1 - comb(n - c, k) / comb(n, k) if n >= k else None


def summarize(rows):
    for (dataset, budget), group in partitions(rows).items():
        scores = defaultdict(dict)
        for result in reports(group):
            policy = result["policy"]
            if result["view"] == "per_task":
                for k in (1, 2):
                    score = pass_at_k(result["draws"], result["passed"], k)
                    result[f"pass@{k}"] = score
                    if score is not None:
                        scores[policy, k][result["task_id"]] = score
            elif result["view"] == "equal_draws_and_cap":
                for k in (1, 2):
                    cohort = scores[policy, k]
                    result[f"pass@{k}_tasks"] = len(cohort)
                    result[f"pass@{k}"] = sum(cohort.values()) / len(cohort) if cohort else None
            yield dict(dataset=dataset, budget=budget, **result)
        # Resample tasks, preserving pairing of the two policies and all draws.
        baseline = "parent/base" if ("parent/base", 1) in scores else "base"
        for (policy, k), cohort in sorted(scores.items()):
            if policy == baseline or not cohort or (baseline, k) not in scores:
                continue
            deltas = [score - scores[baseline, k][t] for t, score in sorted(cohort.items())]
            rng = random.Random(1661)
            reps = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(2000))
            yield dict(view="paired_bootstrap", dataset=dataset, budget=budget, policy=policy,
                       baseline=baseline, k=k, tasks=len(deltas), difference=sum(deltas) / len(deltas),
                       ci95=[reps[49], reps[1949]])


def partitions(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task_id"].split("/")[0], row["budget"]].append(row)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--child", type=Path, help="Compare Base and VGB in the two runs")
    args = parser.parse_args()
    plan, audit, rows, hashes = read_run(args.run)
    output = args.run / "summary.jsonl"
    if args.child:
        child, other_audit, others, other_hashes = read_run(args.child)
        fields = ("budgets", "length", "block_length", "draws", "data_sha256", "code_sha256")
        if (any(child[k] != plan[k] for k in fields) or hashes != other_hashes or audit != other_audit
                or child["revision"] == plan["revision"]
                or any(not {"base", "vgb"} <= set(p["policies"]) for p in (plan, child))):
            raise ValueError("Cannot pair these checkpoints: inspect plans, reference logs and prompt hashes.")
        rows = [dict(r, policy=f"{label}/{r['policy']}") for label, run in (("parent", rows), ("child", others))
                for r in run if r["policy"] in ("base", "vgb")]
        output = args.run / f"paired-{args.child.name}.jsonl"
    if not rows:
        raise ValueError("No eligible draws in the completed shards")
    atomic_text(output, "".join(json.dumps(result) + "\n" for result in summarize(rows)))
    for dataset in sorted({t.split("/")[0] for t in audit}):
        tasks = [v for t, v in audit.items() if t.startswith(dataset + "/")]
        print(f"{dataset}: audited {len(tasks)}, reference exclusions {sum('exclusion' in v for v in tasks)}, "
              f"eligible scheduled {sum('exclusion' not in v and v['draws'] > 0 for v in tasks)}")
    print(output)


if __name__ == "__main__":
    main()
