"""Train one denoiser per grid and seed, then write paired held-out cost curves."""

import argparse
import json
import logging
from pathlib import Path

from .model import train
from .pilot import CASES, DEFAULT_BUDGETS, POLICIES, Cost, curve_summary, evaluate
from .task import make_boards


def grid_spec(text):
    try:
        side, density, max_len = text.split(":")
        return int(side), float(density), int(max_len)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected SIDE:DENSITY:MAX_LEN") from error


def write_curves(stream, rows, grid, seeds):
    side, density, max_len = grid
    records = [dict(side=side, density=density, max_len=max_len, seeds=seeds, **point)
               for point in curve_summary(rows)]
    for record in records:
        stream.write(json.dumps(record) + "\n")
    stream.flush()
    return records


def plot_curves(records, path):
    try:
        from matplotlib.figure import Figure
    except ImportError as error:
        data_path = Path(path).with_suffix(".json")
        with data_path.open("w", encoding="utf-8") as stream:
            json.dump(records, stream, indent=2)
            stream.write("\n")
        logging.getLogger(__name__).warning(
            "Skipping %s because matplotlib is unavailable (%s). Wrote curve data to %s.",
            path, error, data_path,
        )
        return

    weights = sorted({r["verifier_weight"] for r in records}, reverse=True)
    budgets = sorted({r["budget"] for r in records})
    figure = Figure(figsize=(12, 3 * len(weights)), constrained_layout=True)
    axes = figure.subplots(len(weights), len(CASES), sharey=True, squeeze=False)
    for axs, weight in zip(axes, weights):
        for ax, case in zip(axs, CASES):
            for policy, marker in zip(POLICIES, ("o", "s")):
                points = [r for r in records if (r["case"], r["policy"], r["verifier_weight"])
                          == (case, policy, weight)]
                ax.plot([p["budget"] for p in points], [p["goal_rate"] for p in points],
                        marker=marker, label=policy.replace("_", " "))
            ax.set(xscale="log", ylim=(-0.04, 1.04), title=case.replace("_", " "),
                   xlabel=f"Budget (NFE + {weight:g} × verifier calls)")
            ax.set_xticks(budgets, labels=[str(b) for b in budgets])
            ax.grid(axis="y", alpha=0.25)
        axs[0].set_ylabel("Goal rate")
    axes[0, 0].legend()
    side = records[0]["side"]
    figure.suptitle(f"{side} × {side} maze repair, {len(records[0]['seeds'])} seed(s)")
    figure.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grids", nargs="+", type=grid_spec, metavar="SIDE:DENSITY:MAX_LEN",
                        default=[(6, 0.30, 17), (8, 0.34, 23), (10, 0.38, 29)])
    parser.add_argument("--seeds", type=int, nargs="+", default=[461, 462, 463])
    parser.add_argument("--train-boards", type=int, default=3000)
    parser.add_argument("--eval-boards", type=int, default=216)
    parser.add_argument("--board-seed", type=int, default=1901)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--verifier-weight", type=float, default=0.25)
    parser.add_argument("--shortlist", type=int, default=3)
    parser.add_argument("--corrupt-fraction", type=float, default=0.30)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.grids)) != len(args.grids):
        parser.error("duplicate seeds or grids would duplicate observations")
    if args.shortlist < 1 or not 0 < args.corrupt_fraction < 1:
        parser.error("use a positive shortlist and a corruption fraction in (0, 1)")
    Cost(args.budgets, args.verifier_weight)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paths.jsonl").open("x") as paths, (out / "summary.jsonl").open("x") as summary:
        for grid in args.grids:
            side, density, max_len = grid
            boards = make_boards(args.eval_boards, side, density, args.board_seed, "eval", max_len)
            all_seeds = []
            for seed in args.seeds:
                checkpoint = out / f"maze-{side}-{density}-{max_len}-{seed}.pt"
                model = train(side, density, max_len, seed, args.train_boards, args.steps, checkpoint)
                rows = evaluate(model, boards, max_len, density, seed, args.board_seed, args.budgets,
                                args.verifier_weight, args.shortlist, args.corrupt_fraction, paths)
                records = write_curves(summary, rows, grid, [seed])
                all_seeds.extend(rows)
            if len(args.seeds) > 1:
                records = write_curves(summary, all_seeds, grid, args.seeds)
            plot_curves(records, out / f"goal-rate-{side}-{density}-{max_len}.png")


if __name__ == "__main__":
    main()
