"""Compare the four CECS pilot arms at equal completed-prefix costs."""

import csv
import json
import sys
from pathlib import Path

from src.qm9.compare_results import prefix_metrics


def summarize(directory):
    summaries = []
    records = {}
    cost_scales = {"model": (1, 0), "adjusted": (10000, 1367)}
    for arm in ("full", "no_cache", "no_exclusion", "no_backtracking"):
        path = directory / f"{arm}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        log = (directory / f"{arm}.log").read_text()
        metric_lines = [line.split(" | metrics ", 1)[1] for line in log.splitlines() if " | metrics {" in line]
        if len(metric_lines) != 1:
            raise ValueError(f"{arm} needs one completed inference log")
        metrics = json.loads(metric_lines[0])
        if len(rows) != 512 or metrics["num_samples"] != len(rows) or metrics["seed"] != 1:
            raise ValueError(f"{arm} has an incomplete pilot or unexpected seed")
        cfg = metrics["sampler_config"]
        for key in ("cache", "exclusion", "backtracking"):
            if cfg[key] != (arm != f"no_{key}"):
                raise ValueError(f"{arm} has unexpected {key} setting")
        passes = [r["canonical_smiles"] for r in rows if r["pass95"]]
        valid = [r["canonical_smiles"] for r in rows if r["valid"]]
        if cfg["exclusion"] and len(set(valid)) != len(valid):
            raise ValueError(f"{arm} returned a duplicate canonical molecule")
        stats = [r["stats"] for r in rows]
        model = sum(s["nfe"] for s in stats)
        verifier = sum(s["verifier_nfe"] for s in stats)
        if model != metrics["total_model_nfe"] or verifier != metrics["verifier_evaluations"]:
            raise ValueError(f"{arm} row costs disagree with inference metrics")
        summaries.append(dict(
            method="Tree-Backtrack" if arm == "full" else f"Tree-Backtrack ({arm})",
            group="CECS pilot", arm=arm, num_outputs=len(rows), seed=metrics["seed"], valid=len(valid),
            valid_pct=100 * len(valid) / len(rows), pass95_count=len(passes),
            pass95_pct=100 * len(passes) / len(rows), unique_valid=len(set(valid)),
            unique_valid_pass95=len(set(passes)), pass95_duplicates=len(passes) - len(set(passes)),
            unique_fraction_of_pass95_pct=100 * len(set(passes)) / len(passes) if passes else None,
            total_model_nfe=model, model_nfe_per_output=model / len(rows),
            verifier_evaluations=verifier, verifier_nfe_per_output=verifier / len(rows),
            candidate_budget_failures=sum(s["budget_exhausted"] for s in stats),
            sampling_seconds=metrics["sampling_seconds"], sampler_config=json.dumps(cfg, sort_keys=True),
            cache_hits=metrics["cache_hits"],
            model_cache_hits=metrics["model_cache_hits"], verifier_cache_hits=metrics["verifier_cache_hits"],
            canonical_duplicates=metrics["canonical_duplicates"], scorer_evaluations=metrics["scorer_evaluations"],
            excluded_tokens=metrics["excluded_tokens"],
            backtracks=metrics["backward"], partial_backtracks=metrics["partial_backtracks"], source_jsonl=path.name,
        ))
        for cost, (scale, verifier_units) in cost_scales.items():
            records[arm, cost] = [(scale * s["nfe"] + verifier_units * s["verifier_nfe"], r["valid"],
                                   r["canonical_smiles"] if r["pass95"] else None)
                                  for r, s in zip(rows, stats)]
    for cost, (scale, _) in cost_scales.items():
        budget = min(sum(r[0] for r in records[s["arm"], cost]) for s in summaries)
        for summary in summaries:
            data = records[summary["arm"], cost]
            result = prefix_metrics(data, budget)
            summary[f"total_{cost}_cost"] = sum(r[0] for r in data) / scale
            summary[f"common_{cost}_budget"] = budget / scale
            summary[f"outputs_at_{cost}_budget"] = result["num_samples"]
            summary[f"u95_at_{cost}_budget"] = result["unique_valid_pass95"]
    with (directory / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(directory / "comparison.csv")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
