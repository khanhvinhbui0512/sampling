"""Round 2 CECS comparisons on complete, identically ordered validation slots."""

import argparse
import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from rdkit import Chem

from src.qm9.compare_results import prefix_metrics


PILOT_ARMS = ("old_full", "old_no_backtracking", "terminal", "no_cache", "no_exclusion",
              "no_backtracking", "momentum", "base")
BASELINES = {"momentum": "VGB-Momentum", "vgr": "VGR", "base": "Base"}
# Integer units keep exact-budget boundary rows in the prefix.
COSTS = {"model": (1, 0), "adjusted": (10000, 1367)}


@lru_cache(maxsize=None)
def heavy_atoms(canonical):
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise ValueError(f"Unparseable valid canonical SMILES {canonical!r}")
    return mol.GetNumHeavyAtoms()


def distinct_le9(rows):
    return {r["canonical_smiles"] for r in rows
            if r["valid"] and r["pass95"] and heavy_atoms(r["canonical_smiles"]) <= 9}


def read_metrics(directory, arm):
    log = (directory / f"{arm}.log").read_text()
    lines = [line.split(" | metrics ", 1)[1] for line in log.splitlines() if " | metrics {" in line]
    if len(lines) != 1:
        raise ValueError(f"{arm} needs one completed inference log")
    return json.loads(lines[0])


def read_arm(directory, arm, seed, count):
    metrics = read_metrics(directory, arm)
    with (directory / f"{arm}.jsonl").open() as handle:
        rows = [json.loads(line) for line in handle]
    method = BASELINES.get(arm, "Tree-Backtrack")
    if (len(rows) != count or metrics["num_samples"] != count or metrics["seed"] != seed
            or metrics["algorithm"] != method
            or any(r["example"]["id"] != f"qm9-val-{i}" for i, r in enumerate(rows))):
        raise ValueError(f"{arm} has the wrong method, seed, count or slot order")
    if method == "Tree-Backtrack":
        cfg = metrics["sampler_config"]
        old = arm.startswith("old_")
        expected = dict(cache=arm != "no_cache", exclusion=arm != "no_exclusion",
                        backtracking=not arm.endswith("no_backtracking"),
                        reveal_policy="confidence" if old else "prefix",
                        backtrack_trigger="drawdown" if old else "terminal")
        if any(cfg[k] != v for k, v in expected.items()):
            raise ValueError(f"{arm} settings do not match its label: {cfg}")
        valid = [r["canonical_smiles"] for r in rows if r["valid"]]
        if cfg["exclusion"] and len(set(valid)) != len(valid):
            raise ValueError(f"{arm} returned duplicate valid canonical identities")
        if not old and metrics["partial_backtracks"]:
            raise ValueError(f"{arm} repaired a partial state")
    return rows, metrics


def summarize_arm(arm, rows, metrics):
    valid = [r for r in rows if r["valid"]]
    passes = [r["canonical_smiles"] for r in valid if r["pass95"]]
    hist = Counter(heavy_atoms(r["canonical_smiles"]) for r in valid)
    pass_hist = Counter(heavy_atoms(s) for s in set(passes))
    stats = [r["stats"] for r in rows]
    model = sum(s["nfe"] for s in stats)
    # Base uses only the denoiser. Every guided arm must supply measured row costs.
    verifier = 0 if arm == "base" else sum(s["verifier_nfe"] for s in stats)
    if model != metrics["total_model_nfe"] or verifier != metrics["verifier_evaluations"]:
        raise ValueError(f"{arm} row costs disagree with the independent inference totals")
    summary = dict(arm=arm, method=metrics["algorithm"], seed=metrics["seed"], num_outputs=len(rows),
                   u95_le9=len(distinct_le9(rows)), u95=len(set(passes)), pass95_count=len(passes),
                   valid=len(valid), valid_pct=100 * len(valid) / len(rows), qed_mean=metrics["qed_mean"],
                   mean_heavy_atoms_valid=sum(size * n for size, n in hist.items()) / len(valid) if valid else None,
                   heavy_atom_histogram_valid=json.dumps(hist, sort_keys=True),
                   heavy_atom_histogram_distinct_pass95=json.dumps(pass_hist, sort_keys=True),
                   total_model_nfe=model, verifier_evaluations=verifier, sampling_seconds=metrics["sampling_seconds"],
                   sampler_config=json.dumps(metrics.get("sampler_config", {}), sort_keys=True))
    for key in ("model_cache_hits", "verifier_cache_hits", "canonical_duplicates",
                "scorer_evaluations", "excluded_tokens", "backward", "partial_backtracks"):
        summary[key] = metrics.get(key)
    if arm not in BASELINES:
        eos = Counter(r["stats"]["first_eos_position"] for r in valid)
        no_eos = eos.pop(None, 0)
        steps = Counter(r["stats"]["eos_reveal_step"] for r in valid if r["stats"]["eos_reveal_step"] is not None)
        summary.update(first_eos_position_histogram_valid=json.dumps(eos, sort_keys=True),
                       valid_without_eos=no_eos, suffix_reveals_valid=sum(r["stats"]["suffix_reveals"] for r in valid),
                       eos_reveal_step_histogram_valid=json.dumps(steps, sort_keys=True))
        if (summary["u95_le9"] != metrics["u95_le9"]
                or any(r["heavy_atoms"] != heavy_atoms(r["canonical_smiles"]) for r in valid)):
            raise ValueError(f"{arm} heavy atom counts disagree with the runner")
    records = {}
    for cost, (scale, units) in COSTS.items():
        records[cost] = [(s["nfe"] * scale + (0 if arm == "base" else units * s["verifier_nfe"]),
                          r["valid"], r["canonical_smiles"] if r["valid"] and r["pass95"] else None)
                         for r, s in zip(rows, stats)]
        summary[f"total_{cost}_cost"] = sum(record[0] for record in records[cost]) / scale
    return summary, records


def matched_prefixes(arms, summaries, records, rows_by_arm, label):
    for cost, (scale, _) in COSTS.items():
        budget = min(sum(r[0] for r in records[arm][cost]) for arm in arms)
        for arm in arms:
            prefix = prefix_metrics(records[arm][cost], budget)
            n = prefix["num_samples"]
            tag = f"{label}_{cost}"
            summaries[arm].update({f"{tag}_budget": budget / scale, f"{tag}_outputs": n,
                                   f"{tag}_u95_le9": len(distinct_le9(rows_by_arm[arm][:n])),
                                   f"{tag}_u95": prefix["unique_valid_pass95"]})


def baseline_replay(arm, rows, previous):
    path = previous / f"{BASELINES[arm]}.jsonl"
    if not path.exists():
        return "job 1627 JSONL unavailable"
    archived = [json.loads(line) for line in path.read_text().splitlines()]
    differences = abs(len(archived) - len(rows))
    for old, new in zip(archived, rows):
        # Compare every field and every old statistic, including the final state.
        stats = dict(new["stats"])
        del stats["verifier_nfe"]
        differences += old != dict(new, stats=stats)
    return f"{differences} differing rows"


def summarize(protocol, directory):
    pilot = protocol == "pilot"
    if pilot:
        arms, count, seed = PILOT_ARMS, 512, 1
    else:
        selected = (directory / "selected_arm.txt").read_text().strip()
        if selected not in ("terminal", "no_backtracking"):
            raise ValueError(f"Unknown pilot selection {selected!r}")
        arms, count, seed = (selected, "momentum", "vgr"), 6695, 0
    rows_by_arm, summaries, records = {}, {}, {}
    for arm in arms:
        rows, metrics = read_arm(directory, arm, seed, count)
        rows_by_arm[arm] = rows
        summaries[arm], records[arm] = summarize_arm(arm, rows, metrics)
        if not pilot and arm in BASELINES:
            previous = Path("reports/cecs-full-table-2026-11-27/raw/1627")
            summaries[arm]["replay_vs_1627"] = baseline_replay(arm, rows, previous)

    matched_prefixes(arms, summaries, records, rows_by_arm, "common")
    if pilot:
        pair = ("terminal", "no_backtracking")
        matched_prefixes(pair, summaries, records, rows_by_arm, "pair")
        repair, forward = (summaries[arm] for arm in pair)
        wins = (repair["pair_adjusted_u95_le9"] > forward["pair_adjusted_u95_le9"]
                and repair["pair_model_u95_le9"] >= forward["pair_model_u95_le9"])
        selected = "terminal" if wins else "no_backtracking"
        verdict = ("Terminal backtracking helped on this pilot." if wins else
                   "Terminal backtracking did not help under the pilot criterion. Use forward-only Tree.")
        details = [verdict]
        for cost in COSTS:
            key = f"pair_{cost}"
            details.append(f"{cost} budget {repair[key + '_budget']}: U95 <=9, "
                           f"terminal {repair[key + '_u95_le9']}, forward-only {forward[key + '_u95_le9']}.")
        for arm in ("old_full", selected, "base"):
            details.append(f"{arm}: mean heavy atoms among valid outputs {summaries[arm]['mean_heavy_atoms_valid']}, "
                           f"histogram {summaries[arm]['heavy_atom_histogram_valid']}.")
        message = "\n".join(details) + "\n"
        print(message, end="")
        (directory / "decision.txt").write_text(message)
    fields = list(dict.fromkeys(key for summary in summaries.values() for key in summary))
    with (directory / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries.values())
    if pilot:
        (directory / "selected_arm.txt").write_text(selected + "\n")
    print(directory / "comparison.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=["pilot", "full"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    summarize(args.protocol, args.directory)
