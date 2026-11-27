"""Paired any-position VGB and left-to-right repair under joint inference costs."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

from ._kernels.algorithm_utils import sample_grouped_choices
from ._kernels.vgb_candidates import build_state_value_candidates
from .model import MazeMDM
from .task import ACTIONS, EOS, MASK, SYMBOLS, CompletionValue, make_boards


CASES = ("masked", "corrupt_prefix", "corrupt_early")
POLICIES = ("any_position", "left_to_right")
DEFAULT_BUDGETS = (32, 64, 128, 256, 512, 1024)


def decode(tokens):
    return "".join(SYMBOLS[t] for t in tokens)


def initial_path(maze, max_len, case, seed, fraction):
    if not 0 < fraction < 1:
        raise ValueError("Early corruption fraction must be between zero and one.")
    if case == "masked":
        return [MASK] * max_len, None, 0
    rng = random.Random(seed)
    good = maze.demonstration(max_len, rng)
    length = good.index(EOS)
    if case == "corrupt_prefix":
        end = min(length, max(2, length // 2))
        state = good[:end] + [MASK] * (max_len - end)
        state[0] = ACTIONS.index("U")
        return state, good, 1
    if case != "corrupt_early":
        raise ValueError(case)
    state = good.copy()
    end = max(1, min(length - 1, math.ceil(fraction * length)))
    # Keep the entire suffix visible. The first edit guarantees a failed draft.
    state[0] = rng.choice([i for i, dest in enumerate(maze.moves[maze.start]) if dest is None])
    for pos in range(1, end):
        state[pos] = rng.choice([i for i in range(len(ACTIONS)) if i != good[pos]])
    return state, good, end


class BudgetExhausted(Exception):
    pass


class Cost:
    """Reserve one final grade. Authorize each physical call before it runs."""

    def __init__(self, budgets, verifier_weight):
        self.budgets = sorted(set(budgets))
        if not math.isfinite(verifier_weight) or verifier_weight <= 0:
            raise ValueError("Verifier weight must be finite and positive.")
        self.weights = sorted({1.0, verifier_weight})
        if not self.budgets or self.budgets[0] < self.weights[-1]:
            raise ValueError("Every budget must cover the final grade at both weights.")
        self.counts = Counter()
        # Index i is the count of model rows after the first i search calls.
        self.nfe_prefix = [0]
        self.edit_at = {kind: [] for kind in
                        ("backward_edits", "backward_action_edits", "distinct_suffix_actions_removed")}

    def charge(self, kind):
        nfe = self.nfe_prefix[-1] + int(kind == "model")
        search_calls = len(self.nfe_prefix)  # next prefix index
        verifier = 1 + search_calls - nfe
        if nfe + self.weights[0] * verifier > self.budgets[-1]:
            raise BudgetExhausted
        self.counts[kind] += 1
        self.nfe_prefix.append(nfe)

    def record_edit(self, kind):
        self.edit_at[kind].append(len(self.nfe_prefix) - 1)

    def curve(self, success, excess):
        points = []
        for weight in self.weights:
            costs = [nfe + weight * (i - nfe + 1) for i, nfe in enumerate(self.nfe_prefix)]
            for budget in self.budgets:
                i = bisect_right(costs, budget) - 1
                reached = success and i == len(costs) - 1
                nfe = self.nfe_prefix[i]
                points.append(dict(verifier_weight=weight, budget=budget, success=reached,
                                   excess_path_length=excess if reached else None,
                                   model_nfe=nfe, verifier_calls=i - nfe + 1, spent=costs[i],
                                   **{k: bisect_right(events, i) for k, events in self.edit_at.items()}))
        return points


class PathOracle:
    """Grade the editable tokens plus their fixed tail. Cache search calls only."""

    # Preserve exact completion probabilities until the sampler computes log weights.
    VERIFIER_VALUE_FLOOR = 0.0

    def __init__(self, maze, cost, fixed_tail=()):
        self.maze = maze
        self.cost = cost
        self.fixed_tail = tuple(fixed_tail)
        self.completion = CompletionValue(maze)
        self.cache = {}
        self.requests = 0

    def query(self, state):
        key = tuple(state) + self.fixed_tail
        if key not in self.cache:
            partial = MASK in key
            self.cost.charge("value" if partial else "reward")
            self.cache[key] = self.completion(key) if partial else float(self.maze.score(key)[1])
        self.requests += 1
        return self.cache[key]

    def values(self, examples, states, harness):
        return [self.query(state) for state in states]

    def reward_state(self, example, state, harness):
        return self.query(state)


class Proposal:
    """Condition on the full board and path, returning logits for editable slots."""

    mask_id = MASK

    def __init__(self, model, maze, cost, fixed_tail=()):
        self.model = model
        self.fixed_tail = tuple(fixed_tail)
        self.device = next(model.parameters()).device
        self.board = torch.tensor([maze.features()], device=self.device)
        self.cost = cost

    def logits(self, state):
        self.cost.charge("model")
        tokens = torch.tensor([tuple(state) + self.fixed_tail], device=self.device)
        return self.model(self.board, tokens)[:, :len(state)].cpu()

    decode_state = staticmethod(decode)


def any_position(state, oracle, proposal, shortlist):
    # At gamma=lambda=1 the current-state value multiplies every edge by
    # the same constant. It cancels in the categorical draw.
    config = {"B": 1, "K": "all", "L_f": shortlist, "L_b": shortlist,
              "lambda": 1.0, "gamma": 1.0, "up_prob": 0.25,
              "value_eps": 1e-300, "stop_on_eos": False}
    forward, _, backward, _ = build_state_value_candidates(
        oracle, proposal, oracle, [None], [state], proposal.logits(state), [1.0], config)
    choice, = sample_grouped_choices([forward[0] + backward[0]])
    return choice["state"], choice["pos"][0]


def feasible_extensions(state, frontier, oracle, proposal):
    """Return (log proposal + log completion value, token) for feasible children."""
    logits = proposal.logits(state)[0, frontier].log_softmax(-1).tolist()
    candidates = []
    for token, logp in enumerate(logits):
        child = state.copy()
        child[frontier] = token
        value = oracle.query(child)
        if value > 0:
            candidates.append((logp + math.log(value), token))
    return candidates


def left_to_right(state, oracle, proposal):
    """Only pop the rightmost token or reveal the first mask of a viable prefix."""
    frontier = state.index(MASK) if MASK in state else len(state)
    if not oracle.query(state):
        if not frontier:
            raise RuntimeError("No solution within the horizon of an eligible board.")
        parent = state.copy()
        parent[frontier - 1] = MASK
        return parent, frontier - 1

    _, token = max(feasible_extensions(state, frontier, oracle, proposal))
    child = state.copy()
    child[frontier] = token
    return child, frontier


@torch.inference_mode()
def run_case(model, maze, start, policy, seed, budgets, verifier_weight, shortlist, corrupt_end):
    if policy not in POLICIES or shortlist < 1:
        raise ValueError("Invalid policy or position shortlist.")
    state = start.copy()
    torch.manual_seed(seed)
    cost = Cost(budgets, verifier_weight)
    oracle = PathOracle(maze, cost)
    proposal = Proposal(model, maze, cost)
    suffix_removed = set()
    started = time.perf_counter()
    try:
        while MASK in state or not oracle.query(state):
            if policy == "any_position":
                child, pos = any_position(state, oracle, proposal, shortlist)
            else:
                child, pos = left_to_right(state, oracle, proposal)
            if child[pos] == MASK:
                cost.record_edit("backward_edits")
                if state[pos] < EOS:
                    cost.record_edit("backward_action_edits")
                if pos >= corrupt_end and start[pos] < EOS and pos not in suffix_removed:
                    cost.record_edit("distinct_suffix_actions_removed")
                    suffix_removed.add(pos)
            state = child
    except BudgetExhausted:
        pass  # An incompletely scored shortlist cannot select an edit.
    valid, success, excess = maze.score(state)
    seconds = time.perf_counter() - started
    value_calls = cost.counts["value"]
    reward_calls = cost.counts["reward"]
    oracle.completion.count.cache_clear()
    return dict(policy=policy, draw_seed=seed, budget=cost.budgets[-1], verifier_weight=cost.weights[0],
                output=decode(state), valid=valid, success=success,
                excess_path_length=excess, model_nfe=cost.counts["model"], value_calls=value_calls,
                reward_calls=reward_calls, grading_calls=1, verifier_calls=value_calls + reward_calls + 1,
                verifier_requests=oracle.requests, cache_hits=oracle.requests - value_calls - reward_calls,
                **{k: len(events) for k, events in cost.edit_at.items()}, sampling_seconds=seconds,
                curve=cost.curve(success, excess))


def evaluate(model, boards, max_len, density, seed, board_seed, budgets, weight, shortlist, fraction, stream):
    rows = []
    for index, maze in enumerate(boards):
        draw_seed = random.Random(f"{seed}/{index}").getrandbits(63)
        metadata = dict(side=len(maze.rows), density=density, max_len=max_len, seed=seed,
                        board_seed=board_seed, board_index=index, board=maze.rows,
                        shortest=maze.distance[maze.start], shortest_routes=maze.shortest_routes[maze.start],
                        dead_ends=maze.dead_ends(), shortlist=shortlist, corrupt_fraction=fraction)
        for case in CASES:
            start, good, end = initial_path(maze, max_len, case, draw_seed, fraction)
            for policy in POLICIES:
                row = run_case(model, maze, start, policy, draw_seed, budgets, weight, shortlist, end)
                row.update(metadata, case=case, initial=decode(start), corrupt_end=end,
                           demonstration=decode(good) if good is not None else None)
                stream.write(json.dumps(row) + "\n")
                rows.append(row)
        stream.flush()
    return rows


def curve_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        for point in row["curve"]:
            key = row["case"], row["policy"], point["verifier_weight"], point["budget"]
            groups[key].append(point)
    for (case, policy, weight, budget), points in sorted(groups.items()):
        excess = [p["excess_path_length"] for p in points if p["success"]]
        yield dict(case=case, policy=policy, verifier_weight=weight, budget=budget, n=len(points),
                   successes=len(excess), goal_rate=len(excess) / len(points),
                   mean_excess_on_success=statistics.mean(excess) if excess else None,
                   **{"mean_" + k: statistics.mean(p[k] for p in points)
                      for k in ("spent", "model_nfe", "verifier_calls", "backward_edits",
                                "backward_action_edits", "distinct_suffix_actions_removed")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--boards", type=int, default=216)
    parser.add_argument("--board-seed", type=int, default=1901)
    parser.add_argument("--seed", type=int, default=461)
    parser.add_argument("--budgets", "--budget", nargs="+", type=int, default=DEFAULT_BUDGETS)
    parser.add_argument("--verifier-weight", type=float, default=0.25)
    parser.add_argument("--shortlist", type=int, default=3)
    parser.add_argument("--corrupt-fraction", type=float, default=0.30)
    args = parser.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "max_len" not in ckpt:
        parser.error("The four-action pilot checkpoint needs retraining for EOS/PAD.")
    side, density, max_len = ckpt["side"], ckpt["density"], ckpt["max_len"]
    model = MazeMDM(side, max_len)
    model.load_state_dict(ckpt["weights"])
    boards = make_boards(args.boards, side, density, args.board_seed, "eval", max_len)
    with args.output.open("x") as stream:
        rows = evaluate(model.cuda().eval(), boards, max_len, density, args.seed, args.board_seed,
                        args.budgets, args.verifier_weight, args.shortlist, args.corrupt_fraction, stream)
    for point in curve_summary(rows):
        print(json.dumps(dict(side=side, density=density, max_len=max_len, seed=args.seed, **point)))


if __name__ == "__main__":
    main()
