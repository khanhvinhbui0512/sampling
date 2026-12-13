"""Summarize the complete grid and plot gain over plain plug-in by board size."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PLUGIN = "plugin"
METRICS = ("distinct", "coverage", "duplicate_share", "failure_share",
           "model_nfe", "value_calls", "terminal_checks", "spent", "valid", "failed",
           "collision_pairs", "collision_expected", "collision_p", "prefix_chi2", "prefix_chi2_df",
           "prefix_chi2_p", "prefix_min_expected", "tv", "tv_expected", "tv_relative")
ERROR_METRICS = ("epsilon", "sibling_auc", "child_false_zero_rate", "spearman", "validation_auc")


def load(inputs):
    manifest = None
    rows = {}
    for source in inputs:
        directory = source.parent.parent if source.is_file() else source
        candidate = json.loads((directory / "manifest.json").read_text())
        if manifest is not None and manifest != candidate:
            raise ValueError(f"Result manifest differs: {source}")
        manifest = candidate
        paths = [source] if source.is_file() else sorted((directory / "units").glob("*.json"))
        if not paths:
            raise ValueError(f"No completed units in {source}")
        for path in paths:
            result = json.loads(path.read_text())
            for row in result["rows"]:
                key = tuple(row[field] for field in ("potential", "arm", "board", "checkpoint", "draw"))
                if key in rows:
                    raise ValueError(f"Duplicate result {key} in {path}")
                rows[key] = row
    expected = {
        (spec["name"], arm, entry["board"], checkpoint, draw)
        for spec in manifest["potentials"] for arm in manifest["arms"] for entry in manifest["boards"]
        for checkpoint in manifest["checkpoints"] for draw in manifest["draws"]
    }
    missing, unexpected = expected - rows.keys(), rows.keys() - expected
    if missing or unexpected:
        raise ValueError(f"Grid mismatch: {len(missing)} missing, {len(unexpected)} unexpected. "
                         f"Examples: {sorted(missing | unexpected)[:4]}")
    return manifest, rows


def mean_present(values):
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def potential_table(manifest, rows):
    errors = defaultdict(list)
    for (potential, arm, _, _, draw), row in rows.items():
        if arm == PLUGIN and draw == manifest["draws"][0]:
            validation = row["value_validation"] or {}
            errors[row["side"], potential].append({**row["error"], "validation_auc": validation.get("validation_auc")})
    return [dict(side=side, potential=potential, board_checkpoints=len(values),
                 **{metric: mean_present([row[metric] for row in values]) for metric in ERROR_METRICS})
            for (side, potential), values in sorted(errors.items())]


def summarize(manifest, rows, weight, replicates, seed):
    budgets = manifest["budget_multipliers"]
    expected = {(cost, budget) for cost in manifest["verifier_weights"] for budget in budgets}
    curves, metrics = {}, defaultdict(lambda: defaultdict(list))
    for key, row in rows.items():
        points = {(point["verifier_weight"], point["budget_h"]): point for point in row["curve"]}
        if points.keys() != expected or len(points) != len(row["curve"]):
            raise ValueError(f"Incomplete or duplicate budget curve for {key}")
        curves[key] = tuple(points[weight, b]["distinct"] for b in budgets)
        for budget in budgets:
            group = metrics[(row["side"], *key[:2], budget)]
            for metric in METRICS:
                group[metric].append(points[weight, budget].get(metric))
    means = [dict(side=side, potential=potential, arm=arm, budget_h=budget, verifier_weight=weight,
                  **{metric: mean_present(values[metric]) for metric in METRICS})
             for (side, potential, arm, budget), values in sorted(metrics.items())]
    rng = np.random.default_rng(seed)
    output = []
    for side in sorted({entry["side"] for entry in manifest["boards"]}):
        boards = [entry["board"] for entry in manifest["boards"] if entry["side"] == side]
        repeated = [(c, d) for c in manifest["checkpoints"] for d in manifest["draws"]]
        indices = rng.integers(0, len(boards), size=(replicates, len(boards)))
        for spec in manifest["potentials"]:
            potential = spec["name"]
            plugin = np.array([[curves[(potential, PLUGIN, b, *rep)] for rep in repeated] for b in boards])
            error = np.mean([rows[potential, PLUGIN, b, c, manifest["draws"][0]]["error"]["epsilon"]
                             for b in boards for c in manifest["checkpoints"]])
            for arm in manifest["arms"]:
                if arm == PLUGIN:
                    continue
                outcomes = np.array([[curves[(potential, arm, b, *rep)] for rep in repeated] for b in boards])
                difference = (outcomes - plugin).mean(axis=1)
                for col, budget in enumerate(budgets):
                    delta = difference[:, col]
                    low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
                    output.append(dict(side=side, potential=potential, arm=arm, budget_h=budget,
                                       verifier_weight=weight, epsilon=float(error), gain=float(delta.mean()),
                                       ci95_low=float(low), ci95_high=float(high), paired_boards=len(boards)))
    return output, means


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path, summaries, manifest, side, weight):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(12, 8.6))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, squeeze=False).ravel()
    arms = manifest["arms"]
    markers = {"exact": "o", "lookahead": "^", "noisy": "s", "learned": "D"}
    for axis, budget in zip(axes, manifest["budget_multipliers"]):
        axis.axhline(0, color=arms[PLUGIN]["color"], linewidth=0.8)
        for arm, options in arms.items():
            points = sorted((row for row in summaries
                             if row["side"] == side and row["budget_h"] == budget and row["arm"] == arm),
                            key=lambda row: row["epsilon"])
            color = options["color"]
            if options["reference"] and points:
                axis.plot([row["epsilon"] for row in points], [row["gain"] for row in points],
                          color=color, linewidth=1, linestyle="--" if arm == "plugin_exclusion" else ":")
            for row in points:
                x, gain = row["epsilon"], row["gain"]
                family = row["potential"].split("-", 1)[0]
                axis.vlines(x, row["ci95_low"], row["ci95_high"], color=color, linewidth=1, alpha=0.60)
                marker = "x" if options["max_steps_h"] == 2 else markers[family]
                axis.scatter(x, gain, color=color, marker=marker, s=22, alpha=0.85)
        axis.set(title=f"Budget {budget}H", xlabel="Mean sibling TV (ε)", ylabel="Gain in distinct valid routes")
        axis.grid(axis="y", alpha=0.19)
    methods = [
        Line2D([], [], color=row["color"], label=row["label"],
               marker="x" if row["max_steps_h"] == 2 else "" if row["reference"] else "o",
               linestyle=("-" if arm == PLUGIN else "--" if arm == "plugin_exclusion" else ":")
               if row["reference"] else "")
        for arm, row in arms.items()
    ]
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.legend(handles=methods, loc="lower center", ncol=4, frameon=False)
    cost = f"adjusted cost (cᵥ={weight:g})" if weight else "model NFE"
    fig.suptitle(f"{side}×{side} boards · gain over plug-in at matched {cost} · paired 95% intervals")
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=722)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap replicates must be positive")
    manifest, rows = load(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "potential-errors.csv", potential_table(manifest, rows))
    sides = sorted({entry["side"] for entry in manifest["boards"]})
    for weight in manifest["verifier_weights"]:
        gain, means = summarize(manifest, rows, weight, args.bootstrap, args.seed)
        suffix = f"adjusted-cv{weight:g}" if weight else "model"
        write_csv(args.output_dir / f"gains-{suffix}.csv", gain)
        write_csv(args.output_dir / f"metrics-{suffix}.csv", means)
        for side in sides:
            plot(args.output_dir / f"gain-over-plugin-{side}-{suffix}.png", gain, manifest, side, weight)


if __name__ == "__main__":
    main()
