"""Compare completed output prefixes at a common logged model-NFE budget.

This uses per-output stats.nfe, including failures and all best-of-N proposals.
It does not reconstruct wall-clock completion order or include verifier compute.
No model, RDKit, or Torch installation is needed to read the saved row metadata.
"""

import argparse
import csv
import json
import math
from pathlib import Path


def read_records(path, threshold):
    records = []
    with Path(path).open() as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            cost = float(row["stats"]["nfe"])
            if not math.isfinite(cost) or cost < 0:
                raise ValueError(f"{path}:{number}: nfe must be finite and nonnegative")
            canonical = row["canonical_smiles"]
            valid = bool(canonical and float(row["qed"]) > 0)
            passed = valid and float(row["qed"]) >= threshold
            records.append((cost, valid, canonical if passed else None))
    return records


def prefix_metrics(records, budget):
    cost = 0.0
    samples = valid = passed = 0
    distinct = set()
    for row_cost, row_valid, molecule in records:
        if cost + row_cost > budget:
            break
        cost += row_cost
        samples += 1
        valid += int(row_valid)
        passed += int(molecule is not None)
        if molecule is not None:
            distinct.add(molecule)
    return {"used_model_nfe": cost, "num_samples": samples, "valid": valid,
            "pass95_count": passed, "unique_valid_pass95": len(distinct)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=None,
                        help="Common model NFE; default is the smallest complete-run total.")
    parser.add_argument("--threshold", type=float, default=0.5614854131280362)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob("*.jsonl"))
    if not paths:
        parser.error("No inference JSONL files found in --input-dir")
    runs = {path.stem: read_records(path, args.threshold) for path in paths}
    common_limit = min(sum(row[0] for row in records) for records in runs.values())
    budget = common_limit if args.budget is None else args.budget
    if not math.isfinite(budget) or budget < 0 or budget > common_limit:
        parser.error(f"--budget must be in [0, {common_limit:g}] so every run covers it")
    output = args.output_dir or args.input_dir / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, records in runs.items():
        full = prefix_metrics(records, math.inf)
        rows.append({"method": method, "full_num_samples": full["num_samples"],
                     "full_model_nfe": full["used_model_nfe"],
                     "full_unique_valid_pass95": full["unique_valid_pass95"],
                     "budget_model_nfe": budget, **prefix_metrics(records, budget)})
    report = {"reward_threshold": args.threshold,
              "cost_scope": "Completed output prefix using logged model NFE; excludes verifier and GPU-time costs",
              "results": rows}
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Common logged model-NFE budget: {budget:g}")
    print("method\tused_NFE\tsamples\tunique_valid_pass95")
    for row in rows:
        print(f"{row['method']}\t{row['used_model_nfe']:g}\t{row['num_samples']}\t{row['unique_valid_pass95']}")
    print(f"Saved comparison.json and comparison.csv to {output}")


if __name__ == "__main__":
    main()
