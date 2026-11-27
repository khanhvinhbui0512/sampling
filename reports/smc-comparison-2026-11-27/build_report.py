"""Build the weekly addendum on CECS from completed JSONL and inference logs."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT.parent / "modal-comparison-2026-11-18"
historical = runpy.run_path(str(HISTORY / "build_report.py"))
prefix = historical["prefix"]
write_csv = historical["write_csv"]
THRESHOLD = historical["THRESHOLD"]
CASES = {"weighted_one": "SMC (one draw)", "population": "SMC (all particles)"}


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(run, mode, expected_hash, budget):
    name = CASES[mode]
    log = (run / f"{mode}.log").read_text()
    metric_lines = [line.split("metrics ", 1)[1] for line in log.splitlines()
                    if " | INFO | metrics {" in line]
    if len(metric_lines) != 1:
        raise ValueError(f"{name}: expected one completed inference log")
    metrics = json.loads(metric_lines[0])
    config = {"num_particles": 16, "steps": 32, "temperature": 1.0, "batch_size": 256,
              "resampling": "systematic", "ess_threshold": 0.5, "value_floor": 1e-6,
              "terminal_resample": False, "output_mode": mode}
    assert metrics["algorithm"] == "SMC" and metrics["seed"] == 0
    assert metrics["sampler_config"] == config and metrics["reward_threshold"] == THRESHOLD
    assert metrics["reward_mode"] == "quantile_indicator"
    path = run / f"{mode}.jsonl.gz"
    digest = hashlib.sha256()
    records, unique_valid = [], set()
    verifier = failures = 0
    with gzip.open(path, "rt") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            digest.update(json.dumps(row["example"], sort_keys=True).encode() + b"\n")
            canonical, qed, stats = row["canonical_smiles"], row["qed"], row["stats"]
            valid = bool(canonical and qed > 0)
            passed = valid and qed >= THRESHOLD
            assert row["valid"] == valid and row["pass95"] == passed
            if valid:
                unique_valid.add(canonical)
            group = index if mode == "weighted_one" else index // 16
            size = 16 if mode == "weighted_one" else min(16, 6695 - 16 * group)
            assert stats["smc_group"] == group and stats["smc_particles"] == size
            first = mode == "weighted_one" or index % 16 == 0
            cost = stats["nfe"]
            evaluations = stats["verifier_nfe"]
            if first:
                assert size <= cost <= 32 * size and size <= evaluations <= 32 * size
            else:
                assert cost == evaluations == 0
            records.append((cost, valid, canonical if passed else None))
            verifier += evaluations
            failures += stats.get("candidate_budget_failures", 0)
    full = prefix(records, math.inf)
    n = full["num_outputs"]
    passed, distinct = full["pass95_count"], full["unique_valid_pass95"]
    assert n == metrics["num_samples"] == 6695 and digest.hexdigest() == expected_hash
    assert full["valid"] == metrics["valid"] and len(unique_valid) == metrics["unique_valid"]
    assert distinct == metrics["unique_valid_pass95"] and math.isclose(passed/n, metrics["pass95"])
    assert verifier == metrics["verifier_evaluations"]
    total = full["used_model_nfe"]
    assert total == metrics["total_model_nfe"] and math.isclose(total/n, metrics["nfe_mean"])
    seconds = metrics["sampling_seconds"]
    assert math.isfinite(seconds) and seconds > 0
    row = dict(method=name, group="new", num_outputs=n, seed=0, valid=full["valid"],
               valid_pct=100*full["valid"]/n, pass95_count=passed, pass95_pct=100*passed/n,
               unique_valid=len(unique_valid), unique_valid_pass95=distinct,
               unique_fraction_of_pass95_pct=100*distinct/passed if passed else "",
               pass95_duplicates=passed-distinct, model_nfe_per_output=total/n,
               total_model_nfe=total, sampling_seconds=seconds, verifier_evaluations=verifier,
               candidate_budget_failures=failures, sampler_config=json.dumps(config, sort_keys=True),
               source_jsonl=os.path.relpath(path, ROOT))
    return row, dict(method=name, budget_model_nfe=budget, **prefix(records, budget))


def percent(value):
    value = float(value)
    return r"$<0.1$" if 0 < value < 0.1 else f"{value:.1f}"


def make_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import StrMethodFormatter

    plt.rcParams.update({"font.family": "DejaVu Serif", "text.color": "#162c45",
                         "xtick.color": "#344c65", "ytick.color": "#162c45"})
    colors = {"old": "#2166ac", "new": "#e76b18", "smc": "#168070"}
    fills = [colors["smc" if row["method"] in CASES.values() else row["group"]] for row in rows]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 5.8),
                             gridspec_kw={"width_ratios": [2.1, 1.5, 1.35]})
    fig.subplots_adjust(left=.19, right=.97, top=.78, bottom=.15, wspace=.23)
    for ax, key, title in zip(axes, ("unique_valid_pass95", "pass95_pct", "model_nfe_per_output"),
                              ("Distinct Pass95 molecules", "Valid and Pass95 rates", "Model NFE / output")):
        values = [float(r[key]) for r in rows]
        for y in range(0, len(rows), 2):
            ax.axhspan(y-.48, y+.48, color="#f6f8fb", zorder=0)
        ax.barh(range(len(rows)), values, color=fills, height=.53)
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e0e4e8", linewidth=.6)
        ax.tick_params(labelsize=8, length=0)
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#acb6c0")
        for y, value in enumerate(values):
            if key == "pass95_pct":
                label = ("<0.1" if 0 < value < .1 else f"{value:.1f}") + "%"
                ax.text(104, y, label, va="center", fontsize=8)
            else:
                label = f"{value:,.0f}" if key == "unique_valid_pass95" else f"{value:.1f}"
                ax.annotate(label, (value, y), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=8)
        ax.set_xlim(0, 134 if key == "pass95_pct" else max(values)*1.22)
    axes[0].set_yticks(range(len(rows)), [r["method"] for r in rows])
    axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[1].scatter([float(r["valid_pct"]) for r in rows], range(len(rows)),
                    color="#172b3b", s=12, zorder=3)
    axes[1].set_xticks([0, 50, 100], ["0", "50", "100%"])
    axes[2].set_xticks([0, 256, 512])
    fig.text(.025, .96, "QM9 sampling method comparison", fontsize=15, weight="bold")
    fig.text(.025, .92, "6,695 outputs per setting. Pass95 requires a valid molecule at the fixed QED cutoff.", fontsize=10)
    handles = [Patch(color=colors[k], label=s) for k, s in
               (("old", "Earlier runs"), ("new", "New historical runs"), ("smc", "SMC"))]
    handles.append(Line2D([], [], color="#172b3b", marker="o", linestyle="None", label="Valid rate", markersize=4))
    fig.legend(handles=handles, bbox_to_anchor=(.02, .905), loc="upper left", frameon=False,
               ncol=4, fontsize=9)
    fig.text(.025, .045, "One run per setting. Logged model NFE excludes verifier evaluations.", fontsize=9)
    fig.savefig(ROOT / "figure1.pdf")
    fig.savefig(ROOT / "figure1.png", dpi=180)
    plt.close(fig)


def main(run):
    rows = read_table(HISTORY / "comparison.csv")
    for row in rows:
        row["source_jsonl"] = os.path.relpath(HISTORY / row["source_jsonl"], ROOT)
    common = read_table(HISTORY / "common_budget.csv")
    budget = int(float(common[0]["budget_model_nfe"]))
    expected = json.loads((HISTORY / "comparison.json").read_text())["input_examples_sha256"]
    provenance = json.loads((run / "provenance.json").read_text())
    assert provenance["input_examples_sha256"] == expected and provenance["asset_sha256"]
    baseline_counts = [int(r["unique_valid_pass95"]) for r in rows]
    sentences = []
    for mode in CASES:
        row, limited = summarize(run, mode, expected, budget)
        rows.append(row)
        common.append(limited)
        count = row["unique_valid_pass95"]
        rank = 1 + sum(c > count for c in baseline_counts)
        tied = " (tied)" if count in baseline_counts else ""
        sentences.append(
            f'{row["method"]} produced {count:,} distinct Pass95 molecules '
            f'({row["pass95_pct"]:.2f}\\% of outputs passed), '
            f'ranking {rank}{tied} among 11 when compared separately with the ten historical methods. '
            f'It used {row["model_nfe_per_output"]:.1f} model NFE per output, '
            f'{row["verifier_evaluations"]:,} verifier evaluations and '
            f'{row["sampling_seconds"]:,.1f} sampling seconds. '
            f'At the published {budget:,}-NFE cap it returned '
            f'{limited["unique_valid_pass95"]:,} distinct Pass95 molecules '
            f'in {limited["num_outputs"]:,} completed outputs.')
    ranked = sorted(rows, key=lambda r: -int(r["unique_valid_pass95"]))
    make_figure(ranked)
    write_csv(ROOT / "comparison.csv", rows)
    write_csv(ROOT / "common_budget.csv", common)
    table = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Sampler & Pass95 (\%) & Distinct Pass95 & Model NFE/output \\", r"\midrule"]
    for r in ranked:
        table.append(f'{r["method"]} & {percent(r["pass95_pct"])} & '
                     f'{int(r["unique_valid_pass95"]):,} & {float(r["model_nfe_per_output"]):.0f} ' + r"\\")
    (ROOT / "table1.tex").write_text("\n".join([*table, r"\bottomrule", r"\end{tabular}", ""]))
    (ROOT / "smc-results.tex").write_text("\n\n".join(sentences) + "\n")
    print("\n".join(sentences))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    main(parser.parse_args().run_dir.resolve())
