"""Measure distinct maze repairs with a per-stream path archive and exact-state caches."""

import argparse
import os
from pathlib import Path
from shutil import copyfile

import torch

from . import protocol_v2 as v2
from .pilot import PathOracle, Proposal, any_position, decode
from .task import EOS, MASK


ARMS = v2.ARMS + ("vgb_tree", "l2r_constrained_excl")
CONTRASTS = (("vgb_tree", "l2r_constrained_excl"), ("vgb_tree", "l2r_constrained"),
             ("vgb_tree", "vgb")) + v2.CONTRASTS
MAX_CONSECUTIVE_HITS = 256


class CachedProposal(Proposal):
    def __init__(self, model, maze, cost, fixed_tail):
        super().__init__(model, maze, cost, fixed_tail)
        self.cache = {}

    def has_logits(self, state):
        return (tuple(state) + self.fixed_tail) in self.cache

    def logits(self, state):
        key = tuple(state) + self.fixed_tail
        if key not in self.cache:
            self.cache[key] = super().logits(state)
        return self.cache[key]


class NoveltyOracle(PathOracle):
    def __init__(self, maze, cost, fixed_tail, archive):
        super().__init__(maze, cost, fixed_tail)
        self.archive = archive

    def query(self, state):
        raw = super().query(state)
        if not raw or not self.archive or MASK not in state:
            return raw
        # CompletionValue divides the integer route count by six per open slot.
        total = round(raw * MASK ** state.count(MASK))
        if total > len(self.archive):
            return raw
        fixed = [(i, token) for i, token in enumerate(state) if token != MASK]
        visited = sum(all(prefix[i] == token for i, token in fixed) for prefix in self.archive)
        return raw / (1 + visited) if visited == total else raw


@torch.inference_mode()
def run_stream(model, repair, arm, draw_seed, budgets, *, memory=True):
    if arm in v2.ARMS:
        row = v2.run_stream(model, repair, arm, draw_seed, budgets, report_cache_hits=True)
        for p in row["curve"]:
            p.update(edit_steps=p["model_nfe"], model_cache_hits=0, duplicates_rejected=0,
                     duplicate_backtracks=0, exhausted=False, cache_stalled=False)
        return row
    if arm not in ARMS or not budgets or list(budgets) != sorted(set(budgets)) or budgets[0] < 1:
        raise ValueError("Expected a protocol arm and increasing positive NFE caps.")

    torch.manual_seed(draw_seed)
    tree = arm == "vgb_tree"
    cut = repair.cut
    tail = repair.draft[cut:]
    start = list(repair.draft[:cut]) if tree else [MASK] * cut
    calls = v2.Calls()
    archive = set()
    if tree and memory:
        oracle = NoveltyOracle(repair.maze, calls, tail, archive)
    else:
        oracle = PathOracle(repair.maze, calls, tail)
    proposal_type = CachedProposal if memory else Proposal
    proposal = proposal_type(model, repair.maze, calls, tail)
    state = start.copy()
    first_hits = {}
    curve = []
    consecutive_hits = 0
    rejected_leaf = exhausted = False
    for budget in budgets:
        while not exhausted and consecutive_hits < MAX_CONSECUTIVE_HITS:
            hit = memory and proposal.has_logits(state)
            if not hit and calls["model"] == budget:
                break
            if tree:
                child, pos = any_position(state, oracle, proposal, shortlist=cut)
                if pos == 0 and child[pos] == MASK and any(t < EOS for t in state[1:]):
                    calls["early_remasks"] += 1
                if rejected_leaf:
                    # A complete mutable prefix has only backward candidates.
                    calls["duplicate_backtracks"] += 1
                    rejected_leaf = False
                state = child
            else:
                state = v2.sample_extension(state, oracle, proposal)
            consecutive_hits = consecutive_hits + 1 if hit else 0
            calls["edit"] += 1
            if MASK in state:
                continue

            calls["completed"] += 1
            prefix = tuple(state)
            output = prefix + tail
            if memory:
                goal = bool(oracle.query(state))  # Exact terminal reward, shared with candidate scoring.
            else:
                calls.charge("grade")
                goal = repair.maze.score(output)[1]
            if goal:
                calls["raw_goals"] += 1
                if memory and prefix in archive:
                    calls["duplicates_rejected"] += 1
                    rejected_leaf = tree
                else:
                    calls["accepted"] += 1
                    first_hits.setdefault(decode(output[:output.index(EOS)]), calls["model"])
                    if memory:
                        archive.add(prefix)
                        exhausted = len(archive) == repair.compatible_routes
            if not rejected_leaf:
                state = start.copy()

        point = v2.curve_point(budget, calls, calls["completed"], calls["raw_goals"],
                               calls["accepted"], first_hits, calls["early_remasks"])
        point.update(edit_steps=calls["edit"], model_cache_hits=calls["edit"] - calls["model"],
                     verifier_cache_hits=oracle.requests - calls["value"] - calls["reward"],
                     duplicates_rejected=calls["duplicates_rejected"],
                     duplicate_backtracks=calls["duplicate_backtracks"], exhausted=exhausted,
                     cache_stalled=consecutive_hits == MAX_CONSECUTIVE_HITS and not exhausted)
        curve.append(point)
    oracle.completion.count.cache_clear()
    return dict(board_index=repair.index, arm=arm, draw_seed=draw_seed, curve=curve,
                first_hit_nfe=first_hits)


def prepare_checkpoints(out, v2_dir):
    for seed in v2.SEEDS:
        name = f"maze-{seed}.pt"
        source = v2_dir / name
        if source.is_file():
            print(f"Reusing seed {seed} from {source}", flush=True)
            copyfile(source, out / name)
        else:
            print(f"Training seed {seed} for {out / name}", flush=True)
            v2.train(v2.SIDE, v2.DENSITY, v2.HORIZON, seed, v2.TRAIN_BOARDS, v2.TRAIN_STEPS, out / name)


def evaluate(out, device="cuda"):
    v2.evaluate(out, device, arms=ARMS, comparisons=CONTRASTS, sampler=run_stream, protocol="maze-v2.1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--v2-dir", type=Path,
                        default=Path(os.environ.get("MAZE_V2_DIR") or "outputs/cecs/maze_v2/1677"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare_checkpoints(args.output_dir, args.v2_dir)
    else:
        evaluate(args.output_dir)


if __name__ == "__main__":
    main()
