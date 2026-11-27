"""Compare a VGB walk and model-ranked left-to-right backtracking on held-out boards."""

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

from src.algorithms.vgb import sample_vgb
from .model import MazeMDM
from .task import ACTIONS, MASK, make_boards


class Proposal:
    mask_id = MASK

    def __init__(self, model, maze):
        self.model = model
        self.device = next(model.parameters()).device
        self.board = torch.tensor([maze.features()], device=self.device)
        self.evaluations = 0

    def logits_batch(self, prompts, states):
        self.evaluations += len(states)
        tokens = torch.tensor(states, device=self.device)
        return self.model(self.board.expand(len(states), -1), tokens).cpu()

    @staticmethod
    def decode_state(state):
        return "".join((ACTIONS + "?")[token] for token in state)


class PathTask:
    def __init__(self, maze, initial):
        self.maze = maze
        self.initial = initial
        self.value_calls = 0
        self.reward_calls = 0

    def initial_state(self, example, harness):
        return self.initial.copy()

    def default_length(self, example):
        return len(self.initial)

    def make_prompt(self, example):
        return "\n".join(self.maze.rows)

    def state_value(self, example, state, harness):
        self.value_calls += 1
        return self.maze.value(state)

    def reward_state(self, example, state, harness):
        self.reward_calls += 1
        return float(self.maze.score(state)[1])


def left_to_right(task, harness, budget):
    """Depth-first search. A pop can only remove the last revealed token."""
    state = task.initial.copy()
    horizon = len(state)
    frontier = next((i for i, t in enumerate(state) if t == MASK), horizon)
    if any(t != MASK for t in state[frontier:]):
        raise ValueError("The left-to-right control requires an initial prefix.")
    alternatives = {}
    pops = 0
    while True:
        if frontier == horizon and task.reward_state(None, state, harness):
            break
        prefix = tuple(state[:frontier])
        if frontier < horizon and prefix not in alternatives:
            if task.state_value(None, state, harness) > 0:
                if harness.evaluations == budget:
                    break
                logits = harness.logits_batch([None], [state])[0, frontier].log_softmax(-1)
                scored = []
                for token in range(4):
                    state[frontier] = token
                    if frontier + 1 == horizon:
                        value = task.reward_state(None, state, harness)
                    else:
                        value = task.state_value(None, state, harness)
                    if value > 0:
                        scored.append((float(logits[token]) + math.log(value), token))
                state[frontier] = MASK
                alternatives[prefix] = [token for _, token in sorted(scored)]
            else:
                alternatives[prefix] = []
        if alternatives.get(prefix):
            state[frontier] = alternatives[prefix].pop()
            frontier += 1
        elif frontier:
            frontier -= 1
            state[frontier] = MASK
            pops += 1
        else:
            break
    return state, pops


@torch.inference_mode()
def run_case(model, maze, horizon, case, policy, seed, budget):
    random.seed(seed)
    torch.manual_seed(seed)
    initial = [MASK] * horizon
    if case == "corrupt_prefix":
        length = max(2, maze.distance[maze.start] // 2)
        initial[:length] = maze.demonstration(horizon, random.Random(seed))[:length]
        initial[0] = ACTIONS.index("U")
    harness = Proposal(model, maze)
    task = PathTask(maze, initial)
    started = time.perf_counter()
    if policy == "any_position":
        config = {"max_steps": budget, "terminal_keep_best": True, "terminal_force_complete": False,
                  "stop_on_eos": False, "K": 4, "B": 1, "L_f": horizon, "L_b": horizon,
                  "lambda": 1.0, "gamma": 1.0, "up_prob": 0.25, "value_eps": 1e-10}
        sample, = sample_vgb(harness, task, [{}], config=config)
        state = sample["state"]
        backward = sample["stats"]["backward"]
        if sample["stats"]["nfe"] != harness.evaluations:
            raise RuntimeError("VGB NFE disagrees with the denoiser counter.")
    elif policy == "left_to_right":
        state, backward = left_to_right(task, harness, budget)
    else:
        raise ValueError(policy)
    seconds = time.perf_counter() - started
    if harness.evaluations > budget:
        raise RuntimeError("Model budget exceeded.")
    valid, success, excess = maze.score(state)
    return dict(seed=seed, board=maze.rows, policy=policy, case=case,
                initial=harness.decode_state(initial), output=harness.decode_state(state), budget=budget,
                valid=valid, success=success, excess_path_length=excess, shortest=maze.distance[maze.start],
                model_nfe=harness.evaluations, value_calls=task.value_calls, reward_calls=task.reward_calls,
                grading_calls=1, verifier_calls=task.value_calls + task.reward_calls + 1,
                backward_edits=backward, sampling_seconds=seconds)


def summarize(rows):
    successes = [r["excess_path_length"] for r in rows if r["success"]]
    return dict(n=len(rows), successes=len(successes), goal_rate=len(successes) / len(rows),
                valid_rate=statistics.mean(r["valid"] for r in rows),
                mean_excess_on_success=statistics.mean(successes) if successes else None,
                **{"mean_" + k: statistics.mean(r[k] for r in rows) for k in
                   ("model_nfe", "verifier_calls", "value_calls", "reward_calls", "backward_edits",
                    "sampling_seconds")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--boards", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1901)
    parser.add_argument("--budget", type=int, default=64)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = MazeMDM(ckpt["side"], ckpt["horizon"])
    model.load_state_dict(ckpt["weights"])
    model.cuda().eval()
    boards = make_boards(args.boards, ckpt["side"], ckpt["density"], args.seed, "eval")
    with args.output.open("x") as stream:
        for case in ("masked", "corrupt_prefix"):
            for policy in ("any_position", "left_to_right"):
                group = []
                for index, maze in enumerate(boards):
                    row = run_case(model, maze, ckpt["horizon"], case, policy, args.seed + index, args.budget)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    group.append(row)
                print(json.dumps(dict(case=case, policy=policy, **summarize(group))), flush=True)


if __name__ == "__main__":
    main()
