"""Run the repository's actual MDM-VGB sampler on four-action maze states.

Requires PyTorch. The four-action denoiser is a fixed local policy so this
experiment isolates sampler behavior without a training run.
"""

import argparse
import json
import math
import random
from pathlib import Path

from .benchmark import (LETTERS, MASK, FourActionDenoiser, MazeVerifier,
                        _row, make_cases, run_left_to_right, summarize)


class MazeTask:
    def __init__(self, max_queries):
        self.exact_checks = 0
        self.query_count = 0
        self.max_queries = max_queries

    def _charge(self):
        if self.query_count >= self.max_queries:
            return False
        self.query_count += 1
        self.exact_checks += 1
        return True

    def make_prompt(self, example):
        return example["id"]

    def default_length(self, example):
        return len(example["initial"])

    def initial_state(self, example, harness):
        del harness
        return list(example["initial"])

    def reward_state(self, example, state, harness):
        del harness
        if not self._charge():
            return 0.0
        return float(example["maze"].assess(state)["goal_reached"])

    def reward(self, example, output):
        if not self._charge():
            return 0.0
        try:
            state = [LETTERS.index(char) if char in LETTERS else MASK for char in output]
        except TypeError:
            return 0.0
        return float(example["maze"].assess(state)["goal_reached"])

    def terminal_accept(self, example, output):
        return bool(self.reward(example, output))


class MazeHarness:
    mask_id = MASK
    eos_id = None

    def __init__(self, cases):
        self.mazes = {case["id"]: case["maze"] for case in cases}
        self.models = {case["id"]: FourActionDenoiser(case["maze"]) for case in cases}
        self.model_rows = 0

    def decode_state(self, state):
        return "".join(LETTERS[token] if token in range(4) else "?" for token in state)

    def logits_batch(self, prompts, states):
        import torch

        rows = []
        for prompt, state in zip(prompts, states):
            probabilities = self.models[prompt].probabilities(state)
            rows.append([[math.log(max(1e-12, probability)) for probability in row] + [-1e9]
                         for row in probabilities])
        self.model_rows += len(rows)
        return torch.tensor(rows, dtype=torch.float32)


class CappedMazeVerifier:
    def __init__(self, maze, max_calls, task):
        self.oracle = MazeVerifier(maze, max_calls)
        self.task = task
        self.num_model_nfe = 0
        self.num_rollouts = 0

    @property
    def num_calls(self):
        return self.oracle.calls

    def values(self, examples, states, harness):
        del examples, harness
        values = []
        for state in states:
            if self.task.query_count >= self.task.max_queries:
                values.append(1e-8)
            else:
                self.task.query_count += 1
                values.append(max(1e-8, self.oracle.value(state)))
        return values


def run_mdm_vgb(case, *, max_nfe=128, max_verifier_calls=2000, seed=42):
    import torch
    from src.algorithms.vgb import sample_vgb

    random.seed(seed)
    torch.manual_seed(seed)
    harness = MazeHarness([case])
    task = MazeTask(max_verifier_calls)
    verifier = CappedMazeVerifier(case["maze"], max_verifier_calls, task)
    sample = sample_vgb(harness, task, [case], verifier=verifier, config={
        "terminal_keep_best": True, "terminal_force_complete": False,
        "stop_on_eos": False, "max_steps": max_nfe, "L_f": min(8, len(case["initial"])),
        "L_b": min(8, len(case["initial"])), "B": 1, "K": 4,
        "forward_selection": "high_conf", "backward_selection": "low_conf",
        "terminal_value": "exact", "terminal_candidate_value": "exact",
        "gamma": 1.0, "lambda": 1.0, "value_eps": 1e-8,
    })[0]
    return _row(case, "mdm_vgb", tuple(sample["state"]), harness.model_rows,
                verifier.num_calls, forward=sample["stats"]["forward"],
                backward=sample["stats"]["backward"],
                terminal_checks=task.exact_checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/maze/mdm_vgb")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--obstacle-rate", type=float, default=0.2)
    parser.add_argument("--masks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-nfe", type=int, default=128)
    parser.add_argument("--max-verifier-calls", type=int, default=2000)
    args = parser.parse_args()
    if args.max_nfe <= 0 or args.max_verifier_calls <= 0:
        parser.error("Budgets must be positive")
    cases = make_cases(count=args.count, size=args.size, obstacle_rate=args.obstacle_rate,
                       masks=args.masks, seed=args.seed)
    rows = {"mdm_vgb": [], "left_to_right": []}
    for index, case in enumerate(cases):
        rows["mdm_vgb"].append(run_mdm_vgb(case, max_nfe=args.max_nfe,
                                           max_verifier_calls=args.max_verifier_calls,
                                           seed=args.seed + index))
        rows["left_to_right"].append(run_left_to_right(case, max_nfe=args.max_nfe,
                                                       max_verifier_calls=args.max_verifier_calls))
    report = {"protocol": "maze_mdm_vgb_v1", "model": "shared_heuristic_four_action_denoiser",
              "settings": vars(args), "methods": {key: summarize(value) for key, value in rows.items()}}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "cases.jsonl").open("w") as file:
        for case in cases:
            file.write(json.dumps({"id": case["id"], "maze": case["maze"].render(),
                                   "initial": case["initial"],
                                   "shortest_length": case["shortest_length"],
                                   "corrupted_position": case["corrupted_position"]}) + "\n")
    for method, method_rows in rows.items():
        with (output / f"{method}.jsonl").open("w") as file:
            for row in method_rows:
                file.write(json.dumps(row) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
