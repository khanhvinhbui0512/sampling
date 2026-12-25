"""Small, reproducible maze study of any-position edits versus left-to-right repair.

The denoiser is an explicit four-action heuristic, not a trained MDM. This
controlled pilot isolates search behavior; results are not text-model results.
"""

import argparse
import json
import math
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path


ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
LETTERS = "UDLR"
MASK = 4


@dataclass(frozen=True)
class Maze:
    size: int
    walls: frozenset
    start: tuple = (0, 0)
    goal: tuple | None = None

    def __post_init__(self):
        if self.goal is None:
            object.__setattr__(self, "goal", (self.size - 1, self.size - 1))
        if self.size < 2 or self.start in self.walls or self.goal in self.walls:
            raise ValueError("Invalid maze")

    def move(self, point, action):
        row = point[0] + ACTIONS[action][0]
        col = point[1] + ACTIONS[action][1]
        if not (0 <= row < self.size and 0 <= col < self.size) or (row, col) in self.walls:
            return None
        return (row, col)

    def shortest(self):
        frontier = deque([(self.start, ())])
        seen = {self.start}
        while frontier:
            point, path = frontier.popleft()
            if point == self.goal:
                return tuple(path)
            for action in range(4):
                next_point = self.move(point, action)
                if next_point is not None and next_point not in seen:
                    seen.add(next_point)
                    frontier.append((next_point, path + (action,)))
        return None

    def assess(self, state):
        point = self.start
        for index, action in enumerate(state):
            if action == MASK or action not in range(4):
                return {"goal_reached": False, "path_valid": False, "path_length": None}
            point = self.move(point, action)
            if point is None:
                return {"goal_reached": False, "path_valid": False, "path_length": None}
            if point == self.goal:
                return {"goal_reached": True, "path_valid": True, "path_length": index + 1}
        return {"goal_reached": False, "path_valid": True, "path_length": len(state)}

    def render(self):
        return ["".join("S" if (r, c) == self.start else "G" if (r, c) == self.goal
                        else "#" if (r, c) in self.walls else "." for c in range(self.size))
                for r in range(self.size)]


def make_cases(*, count=20, size=5, obstacle_rate=0.2, masks=2, seed=42):
    if count <= 0 or size < 2 or not 0 <= obstacle_rate < 1 or masks < 0:
        raise ValueError("Invalid case generation settings")
    rng = random.Random(seed)
    cases = []
    attempts = 0
    while len(cases) < count:
        attempts += 1
        if attempts > 1000 * count:
            raise RuntimeError("Could not sample enough connected mazes")
        walls = frozenset((r, c) for r in range(size) for c in range(size)
                          if (r, c) not in {(0, 0), (size - 1, size - 1)}
                          and rng.random() < obstacle_rate)
        maze = Maze(size, walls)
        shortest = maze.shortest()
        if shortest is None or len(shortest) < 3:
            continue
        horizon = min(size * size, len(shortest) + max(2, size // 2))
        state = list(shortest) + [rng.randrange(4) for _ in range(horizon - len(shortest))]
        error_position = rng.randrange(max(1, len(shortest) // 2))
        choices = [a for a in range(4) if a != state[error_position]]
        state[error_position] = rng.choice(choices)
        possible_masks = [index for index in range(1, horizon) if index != error_position]
        for position in rng.sample(possible_masks, min(masks, len(possible_masks))):
            state[position] = MASK
        cases.append({"id": f"maze-{size}-{len(cases)}", "maze": maze,
                      "initial": tuple(state), "shortest_length": len(shortest),
                      "corrupted_position": error_position})
    return cases


class BudgetReached(Exception):
    pass


class MazeVerifier:
    """Exact partial-path reach probability under uniform masked actions."""

    def __init__(self, maze, max_calls):
        self.maze = maze
        self.max_calls = int(max_calls)
        self.calls = 0

    def value(self, state):
        if self.calls >= self.max_calls:
            raise BudgetReached
        self.calls += 1
        positions = {self.maze.start: 1.0}
        reached = 0.0
        for token in state:
            updated = {}
            actions = range(4) if token == MASK else (token,)
            scale = 0.25 if token == MASK else 1.0
            for point, mass in positions.items():
                for action in actions:
                    next_point = self.maze.move(point, action)
                    if next_point is None:
                        continue
                    if next_point == self.maze.goal:
                        reached += mass * scale
                    else:
                        updated[next_point] = updated.get(next_point, 0.0) + mass * scale
            positions = updated
            if not positions:
                break
        return min(1.0, reached)


class FourActionDenoiser:
    """One call returns positionwise probabilities from local maze geometry."""

    def __init__(self, maze):
        self.maze = maze
        self.nfe = 0

    def probabilities(self, state):
        self.nfe += 1
        point = self.maze.start
        output = []
        for index, token in enumerate(state):
            scores = []
            for action in range(4):
                next_point = self.maze.move(point, action)
                if next_point is None:
                    scores.append(-5.0)
                else:
                    distance = abs(next_point[0] - self.maze.goal[0]) + abs(next_point[1] - self.maze.goal[1])
                    scores.append(-0.8 * distance + (0.1 if action == index % 4 else 0.0))
            peak = max(scores)
            weights = [math.exp(score - peak) for score in scores]
            total = sum(weights)
            output.append([weight / total for weight in weights])
            if token != MASK:
                moved = self.maze.move(point, token)
                if moved is not None:
                    point = moved
        return output


def run_any_position(case, *, max_nfe=128, max_verifier_calls=2000):
    """Greedy any-position candidate walk with forward and backward edges."""
    state = case["initial"]
    model = FourActionDenoiser(case["maze"])
    verifier = MazeVerifier(case["maze"], max_verifier_calls)
    seen = {state}
    best = state
    best_value = -1.0
    forward = backward = 0
    terminal_checks = 0
    while model.nfe < max_nfe:
        if verifier.calls + terminal_checks >= max_verifier_calls:
            break
        terminal_checks += 1
        verifier.max_calls = max_verifier_calls - terminal_checks
        result = case["maze"].assess(state)
        if result["goal_reached"]:
            break
        probabilities = model.probabilities(state)
        candidates = []
        try:
            for position, token in enumerate(state):
                if token == MASK:
                    for action in range(4):
                        child = state[:position] + (action,) + state[position + 1:]
                        if child in seen:
                            continue
                        value = verifier.value(child)
                        candidates.append((value * probabilities[position][action], value, "forward", child))
                else:
                    child = state[:position] + (MASK,) + state[position + 1:]
                    if child in seen:
                        continue
                    value = verifier.value(child)
                    candidates.append((value * 0.24, value, "backward", child))
        except BudgetReached:
            break
        if not candidates:
            break
        _, value, kind, state = max(candidates, key=lambda item: (item[0], item[1], item[2] == "forward"))
        seen.add(state)
        forward += int(kind == "forward")
        backward += int(kind == "backward")
        if value > best_value:
            best, best_value = state, value
    return _row(case, "any_position_guided", best, model.nfe, verifier.calls,
                forward=forward, backward=backward, terminal_checks=terminal_checks)


def run_left_to_right(case, *, max_nfe=128, max_verifier_calls=2000):
    """Fill the first mask; on failure erase the latest prior decision and suffix."""
    state = case["initial"]
    model = FourActionDenoiser(case["maze"])
    verifier = MazeVerifier(case["maze"], max_verifier_calls)
    tried = set()
    forward = backward = 0
    terminal_checks = 0
    while model.nfe < max_nfe:
        if verifier.calls + terminal_checks >= max_verifier_calls:
            break
        terminal_checks += 1
        verifier.max_calls = max_verifier_calls - terminal_checks
        result = case["maze"].assess(state)
        if result["goal_reached"]:
            break
        probabilities = model.probabilities(state)
        position = next((index for index, token in enumerate(state) if token == MASK), len(state))
        candidates = []
        try:
            if position < len(state):
                for action in range(4):
                    child = state[:position] + (action,) + state[position + 1:]
                    key = (state[:position], position, action)
                    if key in tried:
                        continue
                    value = verifier.value(child)
                    candidates.append((value * probabilities[position][action], value, action, child, key))
        except BudgetReached:
            break
        if candidates and max(item[1] for item in candidates) > 0:
            _, _, _, state, key = max(candidates, key=lambda item: (item[0], item[1]))
            tried.add(key)
            forward += 1
            continue
        previous = max((index for index in range(position) if state[index] != MASK), default=None)
        if previous is None:
            break
        state = state[:previous] + (MASK,) * (len(state) - previous)
        backward += 1
    return _row(case, "left_to_right", state, model.nfe, verifier.calls,
                forward=forward, backward=backward, terminal_checks=terminal_checks)


def _row(case, method, state, nfe, calls, **stats):
    assessment = case["maze"].assess(state)
    length = assessment["path_length"]
    terminal_checks = int(stats.get("terminal_checks", 0))
    return {"id": case["id"], "method": method,
            "initial": "".join("?" if x == MASK else LETTERS[x] for x in case["initial"]),
            "output": "".join("?" if x == MASK else LETTERS[x] for x in state),
            "goal_reached": assessment["goal_reached"], "path_valid": assessment["path_valid"],
            "path_length": length,
            "excess_path_length": length - case["shortest_length"] if assessment["goal_reached"] else None,
            "shortest_length": case["shortest_length"],
            "model_nfe": nfe, "value_queries": calls,
            "verifier_calls": calls + terminal_checks, **stats}


def summarize(rows):
    count = len(rows)
    successes = [row for row in rows if row["goal_reached"]]
    return {"cases": count, "goal_reaching_rate": len(successes) / count,
            "path_validity_rate": sum(row["path_valid"] for row in rows) / count,
            "mean_excess_path_length_on_success":
                sum(row["excess_path_length"] for row in successes) / len(successes) if successes else None,
            "total_model_nfe": sum(row["model_nfe"] for row in rows),
            "model_nfe_per_case": sum(row["model_nfe"] for row in rows) / count,
            "total_verifier_calls": sum(row["verifier_calls"] for row in rows),
            "verifier_calls_per_case": sum(row["verifier_calls"] for row in rows) / count,
            "total_value_queries": sum(row["value_queries"] for row in rows),
            "total_terminal_checks": sum(row.get("terminal_checks", 0) for row in rows)}


def run_suite(*, count=20, size=5, obstacle_rate=0.2, masks=2, seed=42,
              max_nfe=128, max_verifier_calls=2000):
    cases = make_cases(count=count, size=size, obstacle_rate=obstacle_rate, masks=masks, seed=seed)
    rows = {"any_position_guided": [], "left_to_right": []}
    started = time.perf_counter()
    for case in cases:
        rows["any_position_guided"].append(run_any_position(case, max_nfe=max_nfe,
                                                         max_verifier_calls=max_verifier_calls))
        rows["left_to_right"].append(run_left_to_right(case, max_nfe=max_nfe,
                                                      max_verifier_calls=max_verifier_calls))
    report = {"protocol": "maze_four_action_controlled_v1", "model": "heuristic_four_action_denoiser",
              "settings": {"count": count, "size": size, "obstacle_rate": obstacle_rate,
                           "masks": masks, "seed": seed, "max_nfe": max_nfe,
                           "max_verifier_calls": max_verifier_calls},
              "seconds": time.perf_counter() - started,
              "methods": {key: summarize(value) for key, value in rows.items()}}
    return report, cases, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/maze/controlled")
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
    report, cases, rows = run_suite(count=args.count, size=args.size,
                                    obstacle_rate=args.obstacle_rate, masks=args.masks,
                                    seed=args.seed, max_nfe=args.max_nfe,
                                    max_verifier_calls=args.max_verifier_calls)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with (output / "cases.jsonl").open("w") as file:
        for case in cases:
            file.write(json.dumps({"id": case["id"], "maze": case["maze"].render(),
                                   "initial": case["initial"], "shortest_length": case["shortest_length"],
                                   "corrupted_position": case["corrupted_position"]}) + "\n")
    for method, method_rows in rows.items():
        with (output / f"{method}.jsonl").open("w") as file:
            for row in method_rows:
                file.write(json.dumps(row) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
