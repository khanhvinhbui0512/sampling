"""Plot coverage gains, fidelity and throughput for the complete revision-2 grid."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import PROTOCOL, unit_potentials


PLUGIN = "plugin"
METRICS = ("distinct", "coverage", "duplicate_share", "failure_share",
           "model_nfe", "value_calls", "lookahead_rows", "terminal_checks", "spent", "valid", "failed",
           "valid_per_nfe", "fidelity_n", "collision_pairs", "collision_expected", "collision_ratio", "collision_p",
           "prefix_chi2", "prefix_chi2_df", "prefix_chi2_p", "prefix_min_expected",
           "tv", "tv_expected", "tv_relative")
ERROR_METRICS = ("epsilon", "epsilon_mis", "epsilon_mis_parents", "sibling_auc",
                 "child_false_zero_rate", "spearman", "validation_auc")


def load(inputs):
    manifest = None
    rows = {}
    for source in inputs:
        directory = source.parent.parent if source.is_file() else source
        candidate = json.loads((directory / "manifest.json").read_text())
        if candidate.get("protocol") != PROTOCOL:
            raise ValueError(f"Expected a {PROTOCOL} result manifest in {directory}")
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
        (spec["name"], arm, board, checkpoint, draw)
        for board in (entry["board"] for entry in manifest["boards"]) for checkpoint in manifest["checkpoints"]
        for spec in unit_potentials(manifest, board, checkpoint) for arm in manifest["potential_arms"][spec["name"]]
        for draw in manifest["draws"]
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
    units = defaultdict(lambda: defaultdict(list))
    for key, row in rows.items():
        points = {(point["verifier_weight"], point["budget_h"]): point for point in row["curve"]}
        if points.keys() != expected or len(points) != len(row["curve"]):
            raise ValueError(f"Incomplete or duplicate budget curve for {key}")
        curves[key] = np.array([points[weight, b]["distinct"] for b in budgets])
        potential, arm, board, checkpoint, draw = key
        if arm == PLUGIN:
            units[row["side"], potential][board].append((checkpoint, draw))
        for budget in budgets:
            group = metrics[(row["side"], *key[:2], budget)]
            for metric in METRICS:
                group[metric].append(points[weight, budget].get(metric))
    means = [dict(side=side, potential=potential, arm=arm, budget_h=budget, verifier_weight=weight,
                  **{metric: mean_present(values[metric]) for metric in METRICS})
             for (side, potential, arm, budget), values in sorted(metrics.items())]
    rng = np.random.default_rng(seed)
    output, board_samples = [], {}
    errors = {(row["side"], row["potential"]): row for row in potential_table(manifest, rows)}
    for (side, potential), repeats in sorted(units.items()):
        boards = tuple(sorted(repeats))
        if boards not in board_samples:
            board_samples[boards] = rng.integers(0, len(boards), size=(replicates, len(boards)))
        indices = board_samples[boards]
        error = errors[side, potential]
        for arm in manifest["potential_arms"][potential]:
            def board_gain(spec, board):
                return np.mean([curves[(spec, arm, board, *rep)] - curves[(spec, PLUGIN, board, *rep)]
                                for rep in repeats[board]], axis=0)

            gain = np.array([board_gain(potential, board) for board in boards])
            change = gain - np.array([board_gain("exact", board) for board in boards])
            intervals = np.quantile(gain[indices].mean(axis=1), [0.025, 0.975], axis=0)
            change_intervals = np.quantile(change[indices].mean(axis=1), [0.025, 0.975], axis=0)
            for col, budget in enumerate(budgets):
                output.append(dict(side=side, potential=potential, arm=arm, budget_h=budget, verifier_weight=weight,
                                   epsilon=error["epsilon"], epsilon_mis=error["epsilon_mis"],
                                   gain=float(gain[:, col].mean()),
                                   ci95_low=float(intervals[0, col]), ci95_high=float(intervals[1, col]),
                                   gain_change=float(change[:, col].mean()),
                                   gain_change_ci95_low=float(change_intervals[0, col]),
                                   gain_change_ci95_high=float(change_intervals[1, col]), paired_boards=len(boards)))
    return output, means


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path, summaries, means, manifest, side, weight, *, flips):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    budgets, arms = manifest["budget_multipliers"], manifest["arms"]
    potentials = {spec["name"] for spec in manifest["potentials"] if (spec["q"] > 0) == flips}
    x_key = "epsilon_mis" if flips else "epsilon"
    points_by_arm = defaultdict(list)
    for row in summaries:
        if row["side"] == side and row["potential"] in potentials and row[x_key] is not None:
            points_by_arm[row["budget_h"], row["arm"]].append(row)
    metrics = {(row["budget_h"], row["arm"], row["potential"]): row for row in means if row["side"] == side}

    fig = Figure(figsize=(15, 11.5))
    FigureCanvasAgg(fig)
    panels = (
        ("Gain over plug-in", "gain", "ci95_low", "ci95_high", 0),
        ("Change in gain from ε = 0", "gain_change", "gain_change_ci95_low", "gain_change_ci95_high", 0),
        ("Collision ratio", "collision_ratio", None, None, 1),
        ("Valid outputs per model NFE", "valid_per_nfe", None, None, None),
    )
    axes = fig.subplots(len(budgets), len(panels), squeeze=False)
    families = {"exact": ("Exact", "o"), "const": ("Constant", "P"), "lookahead": ("Lookahead", "^"),
                "noisy": ("Noisy", "s"), "learned": ("Learned", "D")}
    reference_lines = {PLUGIN: "-", "plugin_exclusion": "--", "l2r_exclusion": ":"}
    shown_families = set()
    for row_axes, budget in zip(axes, budgets):
        masked = []
        for arm, options in arms.items():
            if budget < options["particles"]:
                masked.append(f"N={options['particles']}")
                continue
            points = sorted(points_by_arm[budget, arm], key=lambda row: row[x_key])
            color = options["color"]
            for axis, (_, metric, low, high, _) in zip(row_axes, panels):
                xs, ys = [], []
                for row in points:
                    potential = row["potential"]
                    value = row[metric] if low else metrics[budget, arm, potential][metric]
                    if value is None:
                        continue
                    x = row[x_key]
                    xs.append(x)
                    ys.append(value)
                    family = potential.split("-", 1)[0]
                    shown_families.add(family)
                    if low:
                        axis.vlines(x, row[low], row[high], color=color, linewidth=0.9, alpha=0.60)
                    axis.scatter(x, value, color=color, marker=families[family][1], s=22, alpha=0.85)
                if options["reference"] and xs:
                    axis.plot(xs, ys, color=color, linewidth=0.8, linestyle=reference_lines[arm], alpha=0.7)
        row_axes[0].set_ylabel(f"{budget}H · distinct routes")
        row_axes[1].set_ylabel("Distinct routes")
        if masked:
            label = f"SMC ({', '.join(masked)})\nno complete population"
            row_axes[0].text(0.02, 0.98, label, transform=row_axes[0].transAxes, va="top", fontsize=8,
                             bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
        for axis, (_, _, _, _, baseline) in zip(row_axes, panels):
            if baseline is not None:
                axis.axhline(baseline, color="#777777", linewidth=0.7, zorder=0)
            axis.grid(axis="y", alpha=0.19)
    for axis, (title, _, _, _, _) in zip(axes[0], panels):
        axis.set_title(title)
    for axis in axes[-1]:
        axis.set_xlabel(r"Conditional sibling TV ($\epsilon_{\mathrm{mis}}$)" if flips else "Mean sibling TV (ε)")
    methods = [
        Line2D([], [], color=row["color"], label=row["label"], linestyle=reference_lines.get(arm, "-"))
        for arm, row in arms.items()
    ]
    markers = [Line2D([], [], color="#555555", label=label, marker=marker, linestyle="")
               for family, (label, marker) in families.items() if family in shown_families]
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    fig.legend(handles=methods, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=5, frameon=False)
    fig.legend(handles=markers, loc="lower center", ncol=5, frameon=False)
    cost = f"adjusted cost (cᵥ={weight:g})" if weight else "model NFE"
    group = "q > 0" if flips else "q = 0"
    fig.suptitle(f"{side}×{side} boards · {group} · {cost} · paired 95% intervals for coverage gains")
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
            for flips, group in ((False, "q0"), (True, "q-positive")):
                plot(args.output_dir / f"gain-over-plugin-{side}-{suffix}-{group}.png",
                     gain, means, manifest, side, weight, flips=flips)


if __name__ == "__main__":
    main()
