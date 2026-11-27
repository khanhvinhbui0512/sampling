"""Compare ordered VGB-Tree and Momentum output prefixes on both CECS cost axes."""

import argparse
from collections import Counter
import json
from pathlib import Path

from jobs.summarize_tree_backtrack import COSTS, read_metrics
from jobs.summarize_tree_round3 import integer_cost, matched_curve, summarize_run, write_csv


ARMS = ("full", "no_novelty", "no_exclusion")


def read_run(directory, arm, seed, slots):
    tree = arm in ARMS
    method = "VGB-Tree" if tree else "VGB-Momentum"
    metrics = read_metrics(directory, arm)
    if tree:
        cfg = metrics["sampler_config"]
        expected = dict(memory=True, novelty=arm != "no_novelty", exclusion=arm != "no_exclusion")
        if any(cfg[k] != v for k, v in expected.items()):
            raise ValueError(f"{arm} settings disagree with its label")
    with (directory / f"{arm}.jsonl").open() as handle:
        rows = [json.loads(line) for line in handle]
    summary, curve = summarize_run(arm, rows, metrics, seed, slots, budget=None, method=method)
    summary.pop("budget_per_slot")
    totals = Counter()
    seen = set()
    for row in rows:
        s = row["stats"]
        totals["leaf_backtrack"] += integer_cost(s.get("leaf_backtrack", 0))
        if tree:
            for k in ("model_cache_hits", "verifier_cache_hits", "cache_hits", "duplicates_avoided",
                      "invalid_leaves", "new_leaf_edges", "empty_slots", "denoiser_evaluations"):
                totals[k] += integer_cost(s[k])
            if (s["cache_hits"] != s["model_cache_hits"] + s["verifier_cache_hits"]
                    or s["nfe"] != s["denoiser_evaluations"] + s.get("leaf_backtrack", 0)):
                raise ValueError(f"{arm} inconsistent per-slot neural charges")
            if cfg["exclusion"] and not row["valid"] and (row["output"] or row.get("state_ids") is not None
                                                          or not s["empty_slots"]):
                raise ValueError(f"{arm} returned a rejected terminal")
        if row["pass95"]:
            if tree and cfg["exclusion"] and row["canonical_smiles"] in seen:
                raise ValueError(f"{arm} returned a duplicate pass")
            seen.add(row["canonical_smiles"])
            totals["pass95_outputs"] += 1
    if metrics["verifier_nfe"] != summary["verifier_nfe"]:
        raise ValueError(f"{arm} inconsistent measured verifier total")
    if tree and any(metrics[k] != total for k, total in totals.items() if k not in ("leaf_backtrack", "pass95_outputs")):
        raise ValueError(f"{arm} row and inference diagnostics disagree")
    if not tree:
        totals["denoiser_evaluations"] = summary["model_nfe"] - totals["leaf_backtrack"]
        totals.update(dict.fromkeys(("model_cache_hits", "verifier_cache_hits", "cache_hits", "duplicates_avoided"), 0))
    summary.update(method=method, pass95_outputs=totals["pass95_outputs"],
                   duplicate_pass_outputs=totals["pass95_outputs"] - len(seen))
    summary.update(totals)
    return summary, curve


def evaluate_arm(arm, curve, momentum):
    points, details = [], []
    qualifies = True
    margins = {}
    for axis in COSTS:
        grid = list(matched_curve(arm, curve, momentum, axis))
        points.extend(grid)
        common = next(p for p in grid if p["common_endpoint"])
        end = grid[-1]
        if common["margin"] < 0 or end["margin"] <= 0:
            qualifies = False
        margins[axis] = end["margin"]
        for label, p in (("common", common), ("Momentum full", end)):
            details.append(f"At the {label} {axis} ceiling of {p['ceiling']}, {arm} found "
                           f"{p['candidate_u95_le9']} distinct passes with ≤9 heavy atoms and Momentum "
                           f"found {p['momentum_u95_le9']} (margin {p['margin']:+d}).")
    rank = (margins["adjusted"], margins["model"], -ARMS.index(arm)) if qualifies else None
    return points, details, rank


def summarize(protocol, directory):
    pilot = protocol == "pilot"
    if pilot:
        seed, slots, arms = 1, 512, ARMS
    else:
        selected = (directory / "selected_arm.txt").read_text().strip()
        if selected not in ARMS:
            raise ValueError(f"Unknown pilot selection {selected!r}")
        seed, slots, arms = 0, 6695, (selected,)
    baseline, momentum = read_run(directory, "momentum", seed, slots)
    summaries, matched, details, winners = [baseline], [], [], {}
    for arm in arms:
        summary, curve = read_run(directory, arm, seed, slots)
        points, counts, rank = evaluate_arm(arm, curve, momentum)
        summaries.append(summary)
        matched.extend(points)
        details.extend(counts)
        if rank is not None:
            winners[arm] = rank
    write_csv(directory / "comparison.csv", summaries)
    write_csv(directory / "matched_prefixes.csv", matched)
    if pilot:
        selected = max(winners, key=winners.get) if winners else "none"
        (directory / "selected_arm.txt").write_text(selected + "\n")
        verdict = f"Pilot selected {selected}." if winners else "Pilot failed. Skip seed 0."
    else:
        verdict = f"Seed 0 {selected} {'passed' if winners else 'failed'} the Round 4 rule."
    report = "\n".join([verdict, *details]) + "\n"
    (directory / "decision.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("pilot", "full"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    summarize(args.protocol, args.directory)
