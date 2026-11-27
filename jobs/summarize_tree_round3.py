"""Compare discovery ledgers at equal model and adjusted cost ceilings."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import json
from pathlib import Path

from jobs.summarize_tree_backtrack import BASELINES, COSTS, heavy_atoms, read_metrics


BUDGETS = (32, 128, 256)


class CoverageCurve:
    """Entry i includes all charges and discoveries in the first i ledger rows."""

    def __init__(self):
        self.spent = {axis: [0] for axis in COSTS}
        self.u95 = [0]
        self.le9 = [0]

    def append(self, model, verifier, u95, le9):
        for axis, (scale, units) in COSTS.items():
            costs = self.spent[axis]
            costs.append(costs[-1] + model * scale + verifier * units)
        self.u95.append(u95)
        self.le9.append(le9)

    def prefix(self, axis, ceiling):
        costs = self.spent[axis]
        i = bisect_right(costs, ceiling) - 1
        return costs[i], self.u95[i], self.le9[i]


def integer_cost(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected nonnegative integer work, got {value!r}")
    return value


def summarize_run(arm, rows, metrics, seed, slots, budget, *, method=None):
    tree = budget is not None
    method = method or ("Tree-Backtrack" if tree else BASELINES[arm])
    if metrics["algorithm"] != method or metrics["seed"] != seed:
        raise ValueError(f"{arm}: unexpected method or seed")
    if tree:
        cfg = metrics["sampler_config"]
        expected = dict(budget=budget, reveal_policy="prefix", backtracking=False, exclusion=True,
                        cache=True, shortlist=4, temperature=1.0, frontier_batch_size=32, frontier_temperature=0.25)
        if any(cfg[k] != v for k, v in expected.items()):
            raise ValueError(f"{arm}: unexpected search configuration {cfg}")

    curve = CoverageCurve()
    seen = set()
    valid_sizes, pass_sizes, leaf_sizes = Counter(), Counter(), Counter()
    totals = Counter()
    slot = slot_cost = outputs = le9 = records = 0
    for records, row in enumerate(rows, 1):
        stats = row["stats"]
        if slot >= slots or row["example"]["id"] != f"qm9-val-{slot}":
            raise ValueError(f"{arm}: unexpected slot order at {slot}")
        model = integer_cost(stats["nfe"])
        verifier = integer_cost(stats.get("verifier_nfe", 0) if arm == "base" else stats["verifier_nfe"])
        totals["verifier_nfe"] += verifier
        slot_cost += model
        if tree and slot_cost > budget:
            raise ValueError(f"{arm}: slot {slot} exceeded its budget")
        size = heavy_atoms(row["canonical_smiles"]) if row["valid"] else None
        if tree and row["heavy_atoms"] != size:
            raise ValueError(f"{arm}: RDKit size disagrees with row")
        if tree and stats["tree_event"] == "slot_end":
            if row["valid"] or row["pass95"] or row["output"] or row["canonical_smiles"]:
                raise ValueError(f"{arm}: nonempty accounting marker")
            if slot_cost != integer_cost(stats["model_rows_expanded"]):
                raise ValueError(f"{arm}: model row charges disagree with expansions in slot {slot}")
            if slot_cost != budget and not stats["exhausted"]:
                raise ValueError(f"{arm}: unfinished slot {slot}")
            sizes = {int(k): integer_cost(n) for k, n in stats["valid_leaf_heavy_atoms"].items()}
            if sum(sizes.values()) + stats["invalid_leaves"] != stats["scorer_evaluations"]:
                raise ValueError(f"{arm}: incomplete terminal histogram in slot {slot}")
            leaf_sizes.update(sizes)
            for key in ("model_batches", "verifier_batches", "scorer_evaluations", "invalid_leaves", "canonical_duplicates"):
                totals[key] += integer_cost(stats[key])
            slot += 1
            slot_cost = 0
        else:
            if tree and (stats["tree_event"] != "pass" or size is None or not row["pass95"]
                         or row["canonical_smiles"] in seen):
                raise ValueError(f"{arm}: expected a new distinct valid pass")
            outputs += 1
            if size is not None:
                valid_sizes[size] += 1
                if row["pass95"] and row["canonical_smiles"] not in seen:
                    seen.add(row["canonical_smiles"])
                    pass_sizes[size] += 1
                    le9 += int(size <= 9)
            if not tree:
                slot += 1
                slot_cost = 0
        curve.append(model, verifier, len(seen), le9)

    model = curve.spent["model"][-1]
    if (slot != slots or outputs != metrics["num_samples"] or model != metrics["total_model_nfe"]
            or totals["verifier_nfe"] != metrics["verifier_evaluations"]
            or len(seen) != metrics["unique_valid_pass95"]):
        raise ValueError(f"{arm}: incomplete run or inconsistent totals")
    if tree and (records != metrics["num_records"] or slots != metrics["num_slots"] or le9 != metrics["u95_le9"]
                 or any(total != metrics[key] for key, total in totals.items())):
        raise ValueError(f"{arm}: ledger and inference diagnostics disagree")
    summary = dict(arm=arm, seed=seed, budget_per_slot=budget, slots=slots, records=records, outputs=outputs,
                   valid_outputs=sum(valid_sizes.values()), u95=len(seen), u95_le9=le9, model_nfe=model,
                   verifier_nfe=totals["verifier_nfe"], adjusted_cost=curve.spent["adjusted"][-1] / COSTS["adjusted"][0],
                   sampling_seconds=metrics["sampling_seconds"],
                   heavy_atom_histogram_valid_outputs=json.dumps(valid_sizes, sort_keys=True),
                   heavy_atom_histogram_distinct_pass95=json.dumps(pass_sizes, sort_keys=True))
    if tree:
        summary.update(totals)
        summary.update(heavy_atom_histogram_valid_scored_leaves=json.dumps(leaf_sizes, sort_keys=True),
                       valid_scored_leaves=sum(leaf_sizes.values()), valid_scored_leaves_1_or_2=leaf_sizes[1] + leaf_sizes[2],
                       mean_model_batch_size=model / totals["model_batches"] if totals["model_batches"] else None)
    return summary, curve


def matched_curve(arm, candidate, momentum, axis):
    scale = COSTS[axis][0]
    full = momentum.spent[axis][-1]
    overlap = min(full, candidate.spent[axis][-1])
    # Between Momentum completions its coverage is constant and the candidate's
    # can only increase. This grid detects every possible loss, including ties in cost.
    ceilings = sorted(set(momentum.spent[axis]) | {overlap})
    for cap in ceilings:
        used, u95, le9 = candidate.prefix(axis, cap)
        m_used, m_u95, m_le9 = momentum.prefix(axis, cap)
        yield dict(arm=arm, axis=axis, ceiling=cap / scale, candidate_used=used / scale,
                   momentum_used=m_used / scale, candidate_u95=u95, momentum_u95=m_u95,
                   candidate_u95_le9=le9, momentum_u95_le9=m_le9, margin=le9 - m_le9,
                   within_common_spend=cap <= overlap, common_endpoint=cap == overlap, momentum_endpoint=cap == full)


def evaluate_axis(points):
    common = next(p for p in points if p["common_endpoint"])
    end = points[-1]
    worst = min(p["margin"] for p in points)
    passed = worst >= 0 and common["margin"] > 0 and end["margin"] > 0
    detail = (f"had a minimum U95 ≤9 margin of {worst:+d}. At the common ceiling of {common['ceiling']}, "
              f"the counts were {common['candidate_u95_le9']} vs {common['momentum_u95_le9']}. "
              f"At Momentum's full ceiling of {end['ceiling']}, "
              f"they were {end['candidate_u95_le9']} vs {end['momentum_u95_le9']}.")
    if worst < 0:
        first = next(p for p in points if p["margin"] < 0)
        detail += f" The first deficit occurred at {first['ceiling']}."
    return passed, detail


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(protocol, directory):
    pilot = protocol == "pilot"
    if pilot:
        budgets, slots, seed = BUDGETS, 512, 1
    else:
        chosen = int((directory / "selected_budget.txt").read_text())
        if chosen not in BUDGETS:
            raise ValueError(f"Invalid pilot selection {chosen}")
        budgets, slots, seed = (chosen,), 6695, 0
    arms = {"momentum": None, "base": None, **{f"tree_b{b}": b for b in budgets}}
    summaries, matched, details, winners = [], [], [], []
    for arm, budget in arms.items():
        metrics = read_metrics(directory, arm)
        with (directory / f"{arm}.jsonl").open() as handle:
            summary, curve = summarize_run(arm, map(json.loads, handle), metrics, seed, slots, budget)
        summaries.append(summary)
        if arm == "momentum":
            momentum = curve
            continue
        passes = True
        for axis in COSTS:
            points = list(matched_curve(arm, curve, momentum, axis))
            matched.extend(points)
            ok, detail = evaluate_axis(points)
            details.append(f"{arm} on {axis} cost {detail}")
            passes = passes and ok
        if budget is not None and passes:
            winners.append(budget)
    write_csv(directory / "comparison.csv", summaries)
    write_csv(directory / "matched_prefixes.csv", matched)
    if pilot:
        selected = str(min(winners)) if winners else "none"
        verdict = f"Pilot selected B={selected}." if winners else "Pilot failed. Skip seed 0."
    else:
        verdict = f"Seed 0 {'passed' if winners else 'failed'} the dominance rule at B={chosen}."
    report = "\n".join([verdict, *details]) + "\n"
    (directory / "decision.txt").write_text(report)
    print(report, end="")
    if pilot:
        (directory / "selected_budget.txt").write_text(selected + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("pilot", "full"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    summarize(args.protocol, args.directory)
