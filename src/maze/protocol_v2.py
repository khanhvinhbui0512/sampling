"""Measure distinct suffix-preserving repairs at fixed model NFE."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from statistics import mean

import torch

from .model import MazeMDM, train
from .pilot import PathOracle, Proposal, any_position, decode, feasible_extensions
from .task import EOS, MASK, CompletionValue, Maze, make_boards


SIDE, DENSITY, HORIZON = 10, 0.38, 29
BOARD_SEED, POOL_SIZE, BOARD_LIMIT = 1901, 216, 64
SEEDS = (461, 462, 463)
TRAIN_BOARDS, TRAIN_STEPS = 3000, 1200
ARMS = ("l2r_regenerate", "l2r_constrained", "vgb")
CONTRASTS = (("vgb", "l2r_constrained"), ("vgb", "l2r_regenerate"),
             ("l2r_constrained", "l2r_regenerate"))
ARM_LABELS = {"vgb": "VGB", "vgb_tree": "VGB-Tree", "l2r_constrained": "constrained L2R",
              "l2r_constrained_excl": "constrained L2R with exclusion"}
BUDGETS, PRIMARY_BUDGET = (32, 128, 256), 128
BOOTSTRAPS = 2000


@dataclass(frozen=True)
class Repair:
    index: int
    maze: Maze
    draft: tuple
    cut: int
    compatible_routes: int


def eligible_repairs(boards, horizon, board_seed):
    for index, maze in enumerate(boards):
        rng = Random(f"maze-v2/input/{board_seed}/{index}")
        draft = maze.demonstration(horizon, rng)
        cut = draft.index(EOS) // 2
        value = CompletionValue(maze)
        compatible = value.count(maze.start, (MASK,) * cut + tuple(draft[cut:]))
        value.count.cache_clear()
        if compatible < 3:
            continue
        draft[0] = rng.choice([i for i, dest in enumerate(maze.moves[maze.start]) if dest is None])
        for pos in range(1, cut, 2):
            draft[pos] = MASK
        yield Repair(index, maze, tuple(draft), cut, compatible)


class Calls(Counter):
    def charge(self, kind):
        self[kind] += 1


def sample_extension(state, oracle, proposal):
    pos = state.index(MASK)
    candidates = feasible_extensions(state, pos, oracle, proposal)
    log_weights, tokens = zip(*candidates)
    weights = torch.tensor(log_weights, dtype=torch.float64).softmax(0)
    choice = torch.multinomial(weights, 1).item()
    child = state.copy()
    child[pos] = tokens[choice]
    return child


def curve_point(budget, calls, completed, raw_goals, accepted, first_hits, early_remasks):
    return dict(budget=budget, model_nfe=calls["model"], completed=completed,
                raw_goals=raw_goals, accepted=accepted, distinct=len(first_hits),
                any_accepted=bool(first_hits), early_remasks=early_remasks,
                value_calls=calls["value"], reward_calls=calls["reward"],
                grading_calls=calls["grade"],
                verifier_calls=calls["value"] + calls["reward"] + calls["grade"])


@torch.inference_mode()
def run_stream(model, repair, arm, draw_seed, budgets, *, report_cache_hits=False):
    if arm not in ARMS or not budgets or list(budgets) != sorted(set(budgets)) or budgets[0] < 1:
        raise ValueError("Expected a protocol arm and increasing positive NFE caps.")
    torch.manual_seed(draw_seed)
    draft, cut = repair.draft, repair.cut
    end = draft.index(EOS) if arm == "l2r_regenerate" else cut
    tail = draft[end:]
    start = list(draft[:end]) if arm == "vgb" else [MASK] * end
    calls = Calls()
    oracle = PathOracle(repair.maze, calls, fixed_tail=tail)
    proposal = Proposal(model, repair.maze, calls, fixed_tail=tail)
    state = start.copy()
    first_hits = {}
    curve = []
    raw_goals = accepted = early_remasks = 0
    for step in range(1, budgets[-1] + 1):
        if arm == "vgb":
            child, pos = any_position(state, oracle, proposal, shortlist=end)
            if pos == 0 and child[pos] == MASK and any(t < EOS for t in state[1:]):
                early_remasks += 1
            state = child
        else:
            state = sample_extension(state, oracle, proposal)
        if MASK not in state:
            output = tuple(state) + tail
            calls.charge("grade")
            goal = repair.maze.score(output)[1]
            raw_goals += goal
            if goal and output[cut:] == draft[cut:]:
                accepted += 1
                first_hits.setdefault(decode(output[:output.index(EOS)]), step)
            state = start.copy()
        if step in budgets:
            if calls["model"] != step:
                raise RuntimeError("Model-row count differs from the number of edit steps.")
            point = curve_point(step, calls, calls["grade"], raw_goals, accepted, first_hits, early_remasks)
            if report_cache_hits:
                point["verifier_cache_hits"] = oracle.requests - calls["value"] - calls["reward"]
            curve.append(point)
    oracle.completion.count.cache_clear()
    return dict(board_index=repair.index, arm=arm, draw_seed=draw_seed, curve=curve,
                first_hit_nfe=first_hits)


def summarize(rows, budgets, seeds, *, arms=ARMS, comparisons=CONTRASTS):
    """Average seeds within boards; use the same resampled boards in every contrast."""
    streams = {(r["board_index"], r["seed"], r["arm"]): r["curve"] for r in rows}
    boards = sorted({r["board_index"] for r in rows})
    if not boards or len(streams) != len(rows) or len(rows) != len(boards) * len(seeds) * len(arms):
        raise ValueError("Expected one complete set of paired streams per board.")
    resamples = torch.randint(len(boards), (BOOTSTRAPS, len(boards)),
                              generator=torch.Generator().manual_seed(BOARD_SEED))
    quantiles = torch.tensor([0.025, 0.975], dtype=torch.float64)
    means, contrasts = [], []
    for index, budget in enumerate(budgets):
        distinct = {}
        for arm in arms:
            points = [streams[b, s, arm][index] for b in boards for s in seeds]
            if any(p["budget"] != budget or not 0 <= p["model_nfe"] <= budget or
                   (p["model_nfe"] < budget and not (p.get("exhausted") or p.get("cache_stalled")))
                   for p in points):
                raise ValueError("Paired streams have mismatched NFE.")
            means.append(dict(arm=arm, budget=budget,
                              **{k: mean(p[k] for p in points) for k in points[0] if k != "budget"}))
            counts = torch.tensor([p["distinct"] for p in points], dtype=torch.float64)
            distinct[arm] = counts.reshape(len(boards), len(seeds))
        for arm, control in comparisons:
            paired = distinct[arm] - distinct[control]
            board_sums = paired.sum(dim=1)
            bootstrap_means = board_sums[resamples].mean(dim=1) / len(seeds)
            ci = torch.quantile(bootstrap_means, quantiles).tolist()
            contrasts.append(dict(budget=budget, arm=arm, control=control,
                                  mean_difference=paired.mean().item(), ci95=ci))
    return means, contrasts


def primary_decision(contrasts, arm="vgb", control="l2r_constrained"):
    primary = next(p for p in contrasts
                   if p["budget"] == PRIMARY_BUDGET and p["arm"] == arm and p["control"] == control)
    lo, hi = primary["ci95"]
    if lo > 0:
        return f"supports {ARM_LABELS[arm]}"
    if hi < 0:
        return f"favors {ARM_LABELS[control]}"
    return "inconclusive"


def format_table(summary):
    title = summary["protocol"].replace("maze-", "Maze ")
    width = max(16, max(len(p["arm"]) for p in summary["means"]))
    nfe_decimals = 1 if "primary_arm" in summary else 0
    lines = [f"{title} | {summary['evaluated_boards']} boards evaluated | "
             f"{summary['eligible_boards']}/{summary['pool_size']} eligible | seeds {summary['seeds']}",
             "Means per board and seed. Any = fraction with an accepted path.",
             f"  B  {'arm':{width}} distinct    any  complete  raw_goal  accepted    NFE   value  reward  grade  verifier  early_remasks"]
    for p in summary["means"]:
        lines.append(f"{p['budget']:3}  {p['arm']:{width}} {p['distinct']:7.2f} {p['any_accepted']:6.3f}"
                     f" {p['completed']:9.2f} {p['raw_goals']:9.2f} {p['accepted']:9.2f} {p['model_nfe']:6.{nfe_decimals}f}"
                     f" {p['value_calls']:7.1f} {p['reward_calls']:7.1f} {p['grading_calls']:6.1f}"
                     f" {p['verifier_calls']:9.1f} {p['early_remasks']:14.2f}")
    lines.extend(["", f"  B  {'arm':{width}}  {'control':{width}}  arm minus control (distinct paths), paired board 95% CI"])
    for p in summary["contrasts"]:
        lo, hi = p["ci95"]
        lines.append(f"{p['budget']:3}  {p['arm']:{width}}  {p['control']:{width}} "
                     f"{p['mean_difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if "duplicates_rejected" in summary["means"][0]:
        lines.extend(["", "  B  arm                    edits  model_hits  verifier_hits  duplicates  duplicate_remasks  exhausted  stalled"])
        for p in summary["means"]:
            lines.append(f"{p['budget']:3}  {p['arm']:21} {p['edit_steps']:6.1f} {p['model_cache_hits']:11.1f}"
                         f" {p['verifier_cache_hits']:14.1f} {p['duplicates_rejected']:11.1f}"
                         f" {p['duplicate_backtracks']:18.1f} {p['exhausted']:10.3f} {p['cache_stalled']:8.3f}")
    control = ARM_LABELS[summary["primary_control"]]
    lines.append(f"Primary at {summary['primary_budget']} NFE vs {control}: {summary['decision']}")
    return "\n".join(lines) + "\n"


def evaluate(out, device="cuda", *, arms=ARMS, comparisons=CONTRASTS, sampler=run_stream, protocol="maze-v2"):
    pool = make_boards(POOL_SIZE, SIDE, DENSITY, BOARD_SEED, "eval", HORIZON)
    eligible = list(eligible_repairs(pool, HORIZON, BOARD_SEED))
    repairs = eligible[:BOARD_LIMIT]
    if not repairs:
        raise RuntimeError("No boards have three suffix-compatible routes.")
    rows = []
    with (out / "boards.jsonl").open("x", encoding="utf-8") as stream:
        for seed in SEEDS:
            checkpoint = torch.load(out / f"maze-{seed}.pt", map_location="cpu", weights_only=True)
            spec = {key: checkpoint[key] for key in ("side", "density", "max_len", "seed", "boards", "steps")}
            if spec != dict(side=SIDE, density=DENSITY, max_len=HORIZON, seed=seed,
                            boards=TRAIN_BOARDS, steps=TRAIN_STEPS):
                raise ValueError(f"Checkpoint for seed {seed} does not match the protocol.")
            model = MazeMDM(SIDE, HORIZON)
            model.load_state_dict(checkpoint["weights"])
            model.to(device).eval()
            for repair in repairs:
                draw_seed = Random(f"maze-v2/draw/{seed}/{repair.index}").getrandbits(63)
                for arm in arms:
                    row = sampler(model, repair, arm, draw_seed, BUDGETS)
                    row.update(seed=seed, board=repair.maze.rows, draft=decode(repair.draft),
                               cut=repair.cut, compatible_routes=repair.compatible_routes)
                    stream.write(json.dumps(row) + "\n")
                    rows.append(row)
                stream.flush()
            print(f"Evaluated seed {seed} on {len(repairs)} paired boards.", flush=True)
    means, contrasts = summarize(rows, BUDGETS, SEEDS, arms=arms, comparisons=comparisons)
    primary_arm, primary_control = comparisons[0]
    summary = dict(protocol=protocol, side=SIDE, density=DENSITY, horizon=HORIZON,
                   board_seed=BOARD_SEED, pool_size=len(pool), eligible_boards=len(eligible),
                   evaluated_boards=len(repairs), seeds=SEEDS, train_boards=TRAIN_BOARDS,
                   train_steps=TRAIN_STEPS, budgets=BUDGETS, bootstrap_draws=BOOTSTRAPS,
                   bootstrap_seed=BOARD_SEED, means=means, contrasts=contrasts,
                   primary_budget=PRIMARY_BUDGET, primary_control=primary_control,
                   decision=primary_decision(contrasts, primary_arm, primary_control))
    if protocol != "maze-v2":
        summary["primary_arm"] = primary_arm
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    table = format_table(summary)
    (out / "table.txt").write_text(table, encoding="utf-8")
    print(table, end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        for seed in SEEDS:
            train(SIDE, DENSITY, HORIZON, seed, TRAIN_BOARDS, TRAIN_STEPS, args.output_dir / f"maze-{seed}.pt")
    else:
        evaluate(args.output_dir)


if __name__ == "__main__":
    main()
