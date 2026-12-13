"""Plot paired distinct-route gain over the plug-in sampler."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PLUGIN = "plugin_exclusion"
CEILING = "exact_sampler"
METRICS = ("distinct", "coverage", "duplicate_share", "failure_share", "tv_uniform", "tv_l2r",
           "model_nfe", "value_calls", "terminal_checks")
ERROR_METRICS = ("epsilon", "auc", "spearman", "false_zero_rate")
LABELS = {
    "base_exclusion": "Base + exclusion", "l2r_exclusion": "L2R + exclusion",
    "bon": "BoN", "vgb": "VGB", "vgb_momentum": "VGB-Momentum", "smc": "SMC",
    "cars_terminal": "CARS terminal-only", "cars_pruning": "CARS + pruning",
}


def input_shards(inputs):
    paths = set()
    for source in inputs:
        found = {source} if source.is_file() else {
            *source.glob("shard-*.jsonl"), *source.glob("task-*/shard-*.jsonl")
        }
        if not found:
            raise ValueError(f"No completed shard files in {source}")
        paths.update(path.resolve() for path in found)
    return sorted(paths)


def load(inputs, cost_mode):
    manifest = None
    rows = {}
    metrics = defaultdict(lambda: defaultdict(list))
    errors = defaultdict(list)
    for path in input_shards(inputs):
        suffix = path.stem.removeprefix("shard-")
        metadata = path.parent / f"manifest-{suffix}.json"
        candidate = json.loads(metadata.read_text())
        if manifest is not None and manifest != candidate:
            raise ValueError(f"Shard manifest differs: {path}")
        manifest = candidate
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row[field] for field in ("potential", "arm", "board", "checkpoint", "draw"))
                if key in rows:
                    raise ValueError(f"Duplicate result {key} in {path}")
                points = {point["budget"]: point for point in row["curve"] if point["cost_mode"] == cost_mode}
                if set(points) != set(manifest["budgets"]):
                    raise ValueError(f"Incomplete {cost_mode} budget curve for {key}")
                rows[key] = (row["error"]["epsilon"], tuple(points[b]["distinct"] for b in manifest["budgets"]))
                if row["arm"] == PLUGIN and row["draw"] == manifest["draws"][0]:
                    errors[row["potential"]].append(row["error"])
                for budget, point in points.items():
                    group = metrics[row["potential"], row["arm"], budget]
                    for metric in METRICS:
                        if point[metric] is not None:
                            group[metric].append(point[metric])
    expected = {
        (potential, arm, entry["board"], checkpoint, draw)
        for potential, arms in manifest["arms"].items() for arm in arms for entry in manifest["boards"]
        for checkpoint in manifest["checkpoints"] for draw in manifest["draws"]
    }
    missing, unexpected = expected - rows.keys(), rows.keys() - expected
    if missing or unexpected:
        raise ValueError(f"Grid mismatch: {len(missing)} missing, {len(unexpected)} unexpected. "
                         f"Examples: {sorted(missing | unexpected)[:4]}")
    return manifest, rows, metrics, errors


def paired_bootstrap(rows, manifest, replicates, seed):
    units = [(entry["board"], checkpoint) for entry in manifest["boards"]
             for checkpoint in manifest["checkpoints"]]
    draws = manifest["draws"]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(units), size=(replicates, len(units)))
    output = []
    for potential, arms in manifest["arms"].items():
        plugin = np.array([[rows[(potential, PLUGIN, *unit, draw)][1] for draw in draws] for unit in units])
        error = np.mean([rows[(potential, PLUGIN, *unit, draw)][0] for unit in units for draw in draws])
        for arm in arms:
            if arm == PLUGIN:
                continue
            outcomes = np.array([[rows[(potential, arm, *unit, draw)][1] for draw in draws] for unit in units])
            differences = (outcomes - plugin).mean(axis=1)
            for col, budget in enumerate(manifest["budgets"]):
                delta = differences[:, col]
                low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
                output.append(dict(potential=potential, arm=arm, budget=budget, epsilon=float(error),
                                   gain=float(delta.mean()), ci95_low=float(low), ci95_high=float(high),
                                   paired_board_checkpoints=len(units)))
    return output


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path, summaries, budgets, cost_mode):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(12, 8.6))
    FigureCanvasAgg(fig)
    grid = fig.subplots(2, 2, squeeze=False)
    axes = grid.ravel()
    palette = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
               "tab:brown", "tab:pink", "tab:cyan")
    colors = dict(zip(LABELS, palette))
    markers = {"exact": "o", "lookahead": "^", "noisy": "s", "learned": "D"}
    for axis, budget in zip(axes, budgets):
        axis.axhline(0, color="0.4", linewidth=0.8, zorder=0)
        for row in summaries:
            arm = row["arm"]
            if row["budget"] != budget or arm == CEILING:
                continue
            family = row["potential"].split("-", 1)[0]
            x, gain = row["epsilon"], row["gain"]
            color = colors[arm]
            axis.vlines(x, row["ci95_low"], row["ci95_high"], color=color, linewidth=1, alpha=0.60)
            axis.scatter(x, gain, color=color, marker=markers[family], s=22, zorder=3, alpha=0.85)
        axis.set(title=f"Budget {budget}", xlabel="Potential error (1 − Spearman ρ)",
                 ylabel="Gain in distinct valid routes")
        axis.grid(axis="y", alpha=0.19)
    for axis in axes[len(budgets):]:
        axis.set_axis_off()
    methods = [Line2D([], [], color=colors[arm], marker="o", linestyle="", label=label)
               for arm, label in LABELS.items()]
    families = {row["potential"].split("-", 1)[0] for row in summaries}
    markers_legend = [Line2D([], [], color="0.3", marker=marker, linestyle="", label=family.capitalize())
                      for family, marker in markers.items() if family in families]
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.legend(handles=methods + markers_legend, loc="lower center", ncol=4, frameon=False)
    budget_label = "adjusted cost" if cost_mode == "adjusted" else "model NFE"
    fig.suptitle(f"Gain over plug-in at matched {budget_label} with paired 95% bootstrap intervals")
    fig.savefig(path, dpi=180)


def mean_present(values):
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cost-mode", choices=("adjusted", "model"), default="adjusted")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=722)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap replicates must be positive")
    manifest, rows, metrics, errors = load(args.input, args.cost_mode)
    summaries = paired_bootstrap(rows, manifest, args.bootstrap, args.seed)
    means = [
        dict(potential=potential, arm=arm, budget=budget,
             **{metric: mean_present(values[metric]) for metric in METRICS})
        for (potential, arm, budget), values in sorted(metrics.items())
    ]
    diagnostics = [
        dict(potential=potential, board_checkpoints=len(values),
             **{metric: mean_present(row[metric] for row in values) for metric in ERROR_METRICS})
        for potential, values in errors.items()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = args.cost_mode
    write_csv(args.output_dir / f"gains-{suffix}.csv", summaries)
    write_csv(args.output_dir / f"metrics-{suffix}.csv", means)
    write_csv(args.output_dir / "potential-errors.csv", diagnostics)
    plot(args.output_dir / f"gain-over-plugin-{suffix}.png", summaries, manifest["budgets"], suffix)


if __name__ == "__main__":
    main()
