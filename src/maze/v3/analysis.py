"""Export the Maze v3 coverage, error, fidelity and compute summaries."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .artifacts import load_grid, paired_fidelity
from .tuning import BOOTSTRAPS, BOOTSTRAP_SEED, PRIMARY_BUDGET, mean_present


EARLY_STOP_THRESHOLD = 0.10
METRICS = ("distinct", "coverage", "duplicate_share", "failure_share", "reveals", "decisions",
           "model_nfe", "value_calls", "lookahead_rows", "terminal_checks", "spent", "valid", "failed",
           "budget_failures", "valid_per_nfe", "valid_per_reveal")
ERROR_METRICS = ("e", "w", "d", "m", "epsilon", "epsilon_mis", "epsilon_mis_parents", "sibling_auc",
                 "child_false_zero_rate", "spearman")
FIDELITY_METRICS = ("fidelity_n", "reveals_per_output", "decisions_per_output", "model_nfe_per_output",
                    "value_calls_per_output", "collision_pairs", "collision_expected", "collision_ratio", "collision_p",
                    "prefix_chi2", "prefix_chi2_df", "prefix_chi2_p", "prefix_min_expected",
                    "tv", "tv_expected", "tv_relative", "batch_collision_ratio", "batch_tv_relative")
FAMILIES = {"exact": ("Exact", "o"), "const": ("Constant", "P"), "lookahead": ("Lookahead", "^"),
            "noisy": ("Noisy", "s"), "learned": ("Learned", "D"), "miscal": ("Miscalibrated", "v")}


def potential_table(manifest, rows):
    errors = defaultdict(list)
    for (potential, arm, _, _, draw), row in rows.items():
        if arm == "plugin" and draw == manifest["draws"][0]:
            errors[row["side"], potential].append(row)
    return [dict(side=side, potential=potential, board_checkpoints=len(values),
                 dead_root_share=mean_present([row["error"]["dead_root"] for row in values]),
                 support_ceiling=mean_present([row["support_ceiling"] for row in values]),
                 **{metric: mean_present([row["error"][metric] for row in values]) for metric in ERROR_METRICS})
            for (side, potential), values in sorted(errors.items())]


def stopped_below_budget(row, mode, budget_h):
    counter, weight = mode
    counts = row["counts"]
    return row["stop"] != "budget" and counts[counter] + weight * counts["value_calls"] < budget_h * row["horizon"]


def early_stop_table(manifest, rows):
    streams, early_stops = Counter(), Counter()
    for (_, arm, _, _, _), row in rows.items():
        if row["reused_control"]:
            continue
        for budget in manifest["budget_multipliers"]:
            key = (arm, budget)
            streams[key] += 1
            early_stops[key] += stopped_below_budget(row, ("reveals", 0), budget)
    return [dict(arm=arm, budget_h=budget, streams=count, early_stops=early_stops[arm, budget],
                 early_stop_share=early_stops[arm, budget] / count,
                 early_stop_flag=early_stops[arm, budget] / count > EARLY_STOP_THRESHOLD)
            for (arm, budget), count in sorted(streams.items())]


def summarize(manifest, rows, mode, replicates, seed):
    budgets = manifest["budget_multipliers"]
    expected = {(counter, weight, budget) for counter, weight in manifest["cost_modes"] for budget in budgets}
    curves, metrics = {}, defaultdict(lambda: defaultdict(list))
    units = defaultdict(lambda: defaultdict(list))
    for key, row in rows.items():
        points = {(point["cost_mode"], point["verifier_weight"], point["budget_h"]): point for point in row["curve"]}
        if points.keys() != expected or len(points) != len(row["curve"]):
            raise ValueError(f"Incomplete or duplicate budget curve for {key}")
        curves[key] = np.array([points[(*mode, b)]["distinct"] for b in budgets])
        potential, arm, board, checkpoint, draw = key
        if arm == "plugin":
            units[row["side"], potential][board].append((checkpoint, draw))
        for budget in budgets:
            group = metrics[(row["side"], potential, arm, budget)]
            for metric in METRICS:
                group[metric].append(points[(*mode, budget)].get(metric))
            group["early_stop_share"].append(stopped_below_budget(row, mode, budget))
    means = [dict(side=side, potential=potential, arm=arm, budget_h=budget, cost_mode=mode[0],
                  verifier_weight=mode[1], early_stop_share=mean_present(values["early_stop_share"]),
                  **{metric: mean_present(values[metric]) for metric in METRICS})
             for (side, potential, arm, budget), values in sorted(metrics.items())]
    for row in means:
        row["early_stop_flag"] = row["early_stop_share"] > EARLY_STOP_THRESHOLD
    rng = np.random.default_rng(seed)
    output, board_samples = [], {}
    errors = {(row["side"], row["potential"]): row for row in potential_table(manifest, rows)}
    for (side, potential), repeats in sorted(units.items()):
        boards = tuple(sorted(repeats))
        if boards not in board_samples:
            board_samples[boards] = rng.integers(len(boards), size=(replicates, len(boards)))
        indices = board_samples[boards]
        error = errors[side, potential]
        exact = np.array([np.mean([curves[("exact", "plugin", board, *repeat)] for repeat in repeats[board]], axis=0)
                          for board in boards])
        den = exact[indices].sum(axis=1)
        for arm in manifest["potential_arms"][potential]:
            def board_gain(spec, board):
                return np.mean([curves[(spec, arm, board, *rep)] - curves[(spec, "plugin", board, *rep)]
                                for rep in repeats[board]], axis=0)

            gain = np.array([board_gain(potential, board) for board in boards])
            change = gain - np.array([board_gain("exact", board) for board in boards])
            gain_samples, change_samples = (values[indices].sum(axis=1) for values in (gain, change))
            for col, budget in enumerate(budgets):
                supports = den[:, col] > 0
                intervals = []
                for samples in (gain_samples, change_samples):
                    values = samples[supports, col] / den[supports, col]
                    intervals.append(np.quantile(values, [0.025, 0.975]).tolist() if len(values) else [None, None])
                total = exact[:, col].sum()
                output.append(dict(side=side, potential=potential, arm=arm, budget_h=budget, cost_mode=mode[0],
                                   verifier_weight=mode[1], e=error["e"], epsilon=error["epsilon"],
                                   epsilon_mis=error["epsilon_mis"], paired_boards=len(boards),
                                   gain=float(gain[:, col].sum() / total) if total else None,
                                   ci95_low=intervals[0][0], ci95_high=intervals[0][1],
                                   gain_change=float(change[:, col].sum() / total) if total else None,
                                   gain_change_ci95_low=intervals[1][0], gain_change_ci95_high=intervals[1][1]))
    return output, means


def fidelity_table(fidelity, errors):
    by_group = defaultdict(list)
    lookup = {(row["side"], row["potential"]): row["e"] for row in errors}
    paired, dropped = paired_fidelity(fidelity)
    complete_boards = len({key[2] for key in paired})
    for row in fidelity.values():
        batches = row.get("batch_means", {})
        by_group[row["side"], row["potential"], row["arm"]].append(
            dict(**row, batch_collision_ratio=batches.get("collision_ratio"), batch_tv_relative=batches.get("tv_relative"))
        )
    output = []
    for (side, potential, arm), rows in sorted(by_group.items()):
        included = [row for row in rows if row["board"] not in dropped]
        means = {metric: mean_present([row.get(metric) for row in included]) for metric in FIDELITY_METRICS}
        if means["collision_expected"]:
            means["collision_ratio"] = means["collision_pairs"] / means["collision_expected"]
        output.append(dict(side=side, potential=potential, arm=arm, e=lookup[side, potential],
                           streams=len(rows), matched_streams=sum(row["matched"] for row in rows),
                           included_streams=len(included), complete_boards=complete_boards,
                           dropped_boards=len(dropped), **means))
    return output


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure_and_legend(arms, families, nrows, ncols):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(5 * ncols, max(4.8, 2.5 * nrows + 1.8)))
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    methods = [Line2D([], [], color=row["color"], label=row["label"], marker="s", linestyle="")
               for row in arms.values()]
    markers = [Line2D([], [], color="#555555", label=label, marker=marker, linestyle="")
               for family, (label, marker) in FAMILIES.items() if family in families]
    markers.append(Line2D([], [], color="#555555", label=">10% stopped below budget", marker="o",
                          markerfacecolor="none", linestyle=""))
    fig.legend(handles=methods, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=5, frameon=False)
    fig.legend(handles=markers, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=7, frameon=False)
    return fig, axes


def draw_points(axis, rows, arms, metric, low=None, high=None, baseline=None, *, percent=False):
    from matplotlib.ticker import PercentFormatter

    for row in rows:
        value = row.get(metric)
        if value is None:
            continue
        color = arms[row["arm"]]["color"]
        family = row["potential"].split("-", 1)[0]
        if low and row[low] is not None:
            axis.vlines(row["e"], row[low], row[high], color=color, linewidth=0.9, alpha=0.65)
        axis.scatter(row["e"], value, marker=FAMILIES[family][1], edgecolors=color, s=26,
                     facecolors="none" if row.get("early_stop_flag") else color, alpha=0.88)
    if baseline is not None:
        axis.axhline(baseline, color="#777777", linewidth=0.7, zorder=0)
    if percent:
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.19)


def plot_coverage(path, summaries, means, manifest, side, mode, *, flips):
    budgets, arms = manifest["budget_multipliers"], manifest["arms"]
    potentials = {spec["name"] for spec in manifest["potentials"] if (spec["q"] > 0) == flips}
    families = {name.split("-", 1)[0] for name in potentials}
    fig, axes = figure_and_legend(arms, families, len(budgets), 3)
    metrics = {(row["budget_h"], row["arm"], row["potential"]): row for row in means if row["side"] == side}
    grouped = defaultdict(list)
    for row in summaries:
        if row["side"] == side and row["potential"] in potentials:
            grouped[row["budget_h"]].append({**metrics[row["budget_h"], row["arm"], row["potential"]], **row})
    for budget, row_axes in zip(budgets, axes):
        points = grouped[budget]
        draw_points(row_axes[0], points, arms, "gain", "ci95_low", "ci95_high", 0, percent=True)
        draw_points(row_axes[1], points, arms, "gain_change", "gain_change_ci95_low", "gain_change_ci95_high", 0, percent=True)
        draw_points(row_axes[2], points, arms, "valid_per_reveal")
        row_axes[0].set_ylabel(f"{budget}H")
    for axis, title in zip(axes[0], ("Gain over plug-in", "Change from exact-guide gain", "Valid routes per reveal")):
        axis.set_title(title)
    for axis in axes[-1]:
        axis.set_xlabel("Whole-law TV (e)")
    cost = f"reveals + {mode[1]:g} × value calls" if mode[1] else mode[0]
    group = "q > 0" if flips else "q = 0"
    fig.suptitle(f"{side}×{side} boards · {group} · {cost} · paired 95% board intervals", y=0.99)
    fig.tight_layout(rect=(0, 0.07, 1, 0.83))
    fig.savefig(path, dpi=180)


def plot_fidelity(path, fidelity, gain, manifest, side):
    rows = [row for row in fidelity if row["side"] == side]
    arms = {row["arm"]: manifest["arms"][row["arm"]] for row in rows}
    families = {row["potential"].split("-", 1)[0] for row in rows}
    cells = {(row["potential"], row["arm"]) for row in rows}
    coverage = [row for row in gain if row["side"] == side and row["budget_h"] == PRIMARY_BUDGET
                and (row["potential"], row["arm"]) in cells]
    fig, (axes,) = figure_and_legend(arms, families, 1, 3)
    draw_points(axes[0], coverage, arms, "gain", "ci95_low", "ci95_high", 0, percent=True)
    draw_points(axes[1], [row for row in rows if not row["arm"].startswith("vgb")], arms, "collision_ratio", baseline=1)
    draw_points(axes[2], rows, arms, "reveals_per_output")
    for axis, title in zip(axes, ("Gain at 128H", "Collision ratio", "Reveals per fidelity output")):
        axis.set_title(title)
        axis.set_xlabel("Whole-law TV (e)")
    fig.suptitle(f"{side}×{side} boards · {manifest['fidelity_outputs']} outputs per stream", y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.76))
    fig.savefig(path, dpi=180)


def analyze(output, manifest, rows, fidelity, *, replicates, seed):
    output.mkdir(parents=True, exist_ok=True)
    errors = potential_table(manifest, rows)
    matched_fidelity = fidelity_table(fidelity, errors)
    write_csv(output / "potential-errors.csv", errors)
    write_csv(output / "early-stops.csv", early_stop_table(manifest, rows))
    write_csv(output / "fidelity.csv", matched_fidelity)
    value_split = [dict(checkpoint=checkpoint, rollouts=size, **row)
                   for checkpoint, nets in manifest["tuning"]["value_split"].items()
                   for size, stats in nets.items() for row in stats["value_split"]]
    write_csv(output / "value-split.csv", value_split)
    sides = sorted({entry["side"] for entry in manifest["boards"]})
    for counter, weight in manifest["cost_modes"]:
        mode = (counter, weight)
        gain, means = summarize(manifest, rows, mode, replicates, seed)
        suffix = f"{counter}-cv{weight:g}" if weight else counter
        write_csv(output / f"gains-{suffix}.csv", gain)
        write_csv(output / f"metrics-{suffix}.csv", means)
        for side in sides:
            for flips, group in ((False, "q0"), (True, "q-positive")):
                plot_coverage(output / f"gain-over-plugin-{side}-{suffix}-{group}.png",
                              gain, means, manifest, side, mode, flips=flips)
            if mode == ("reveals", 0) and any(row["side"] == side for row in matched_fidelity):
                plot_fidelity(output / f"fidelity-{side}.png", matched_fidelity, gain, manifest, side)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("bootstrap replicates must be positive")
    manifest, rows = load_grid([args.input])
    _, fidelity = load_grid([args.input], fidelity=True)
    analyze(args.output_dir, manifest, rows, fidelity, replicates=args.bootstrap, seed=args.seed)


if __name__ == "__main__":
    main()
