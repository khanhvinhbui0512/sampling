from importlib import import_module
from io import StringIO
from itertools import product
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ._kernels.algorithm_utils import values_for_states
from .model import MazeMDM, masked_loss
from .pilot import BudgetExhausted, Cost, PathOracle, Proposal, any_position, evaluate, initial_path, run_case
from .sweep import grid_spec, plot_curves, write_curves
from .task import ACTIONS, EOS, MASK, PAD, CompletionValue, Maze, make_boards


U, D, L, R = range(len(ACTIONS))


class FlatModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(MASK))
        self.rows = 0

    def forward(self, boards, states):
        self.rows += len(states)
        return self.bias.expand(*states.shape, -1)


class MazeTests(unittest.TestCase):
    def test_first_arrival_termination_and_bfs_excess(self):
        maze = Maze(["S.G", ".#."])
        self.assertEqual(maze.score([R, R, EOS, PAD]), (True, True, 0))
        self.assertEqual(maze.score([D, U, R, R, EOS]), (True, True, 2))
        self.assertEqual(maze.score([R, EOS, PAD]), (True, False, None))
        for invalid in ([U, EOS], [R, R], [R, PAD, EOS], [R, R, L, EOS],
                        [R, R, EOS, R], [R, R, EOS, MASK], [R, R, EOS, EOS]):
            self.assertEqual(maze.score(invalid), (False, False, None))

    def test_exact_partial_value_including_eos_and_pad(self):
        maze = Maze(["S.", ".G"])
        value = CompletionValue(maze)
        for state in ([MASK, MASK, EOS, PAD], [R, MASK, MASK, MASK], [R, D, MASK, PAD],
                      [MASK, U, EOS, MASK], [R, D, EOS, PAD], [U, EOS, PAD, PAD]):
            positions = [i for i, t in enumerate(state) if t == MASK]
            hits = 0
            for fill in product(range(MASK), repeat=len(positions)):
                path = state.copy()
                for i, token in zip(positions, fill):
                    path[i] = token
                hits += maze.score(path)[1]
            self.assertEqual(value(state), hits / MASK ** len(positions))

    def test_grid_split_topology_and_training(self):
        open_grid = Maze(["S..", "...", "..G"])
        self.assertEqual(open_grid.shortest_routes[open_grid.start], 6)
        self.assertEqual(open_grid.dead_ends(), 0)
        args = (12, 6, 0.30, 1)
        train = make_boards(*args, "train", 17)
        held_out = make_boards(*args, "eval", 17)
        layouts = {m.rows for m in train}
        self.assertEqual(len(layouts), len(train))
        self.assertTrue(layouts.isdisjoint(m.rows for m in held_out))
        self.assertEqual([m.rows for m in held_out], [m.rows for m in make_boards(*args, "eval", 17)])
        rng = random.Random(3)
        paths = []
        for maze in train + held_out:
            self.assertEqual(sum(maze.features()), round(0.30 * 36))
            self.assertGreaterEqual(maze.shortest_routes[maze.start], 3)
            self.assertGreaterEqual(maze.dead_ends(), 2)
            path = maze.demonstration(17, rng)
            self.assertEqual(len(path), 17)
            self.assertEqual(maze.score(path), (True, True, 0))
            paths.append(path)
        model = MazeMDM(6, 17)
        loss = masked_loss(model, torch.tensor([m.features() for m in train + held_out]), torch.tensor(paths))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            make_boards(1, 6, 0.30, 1, "eval", 10)

    def test_early_damage_preserves_visible_suffix_and_stops_at_actions(self):
        maze = Maze(["S....", ".....", ".....", ".....", "....G"])
        state, good, end = initial_path(maze, 14, "corrupt_early", 3, 0.3)
        self.assertEqual(end, math.ceil(0.3 * good.index(EOS)))
        self.assertTrue(all(x != y for x, y in zip(state[:end], good[:end])))
        self.assertEqual(state[end:], good[end:])
        self.assertNotIn(MASK, state)
        self.assertEqual(maze.score(good), (True, True, 0))
        self.assertFalse(maze.score(state)[0])
        local_repair = [MASK] * end + state[end:]
        self.assertGreater(CompletionValue(maze)(local_repair), 0)
        row = run_case(FlatModel(), maze, state, "left_to_right", 3, [512], 1, 3, end)
        self.assertTrue(row["success"])
        self.assertEqual(row["distinct_suffix_actions_removed"], good.index(EOS) - end)
        self.assertEqual(row["backward_action_edits"], good.index(EOS))

    def test_any_position_removes_bad_first_action_with_suffix_intact(self):
        maze = Maze(["S.G"])
        state = [U, R, EOS, PAD]
        cost = Cost([100], 1)
        oracle = PathOracle(maze, cost)
        proposal = Proposal(FlatModel(), maze, cost)
        child, pos = any_position(state, oracle, proposal, 4)
        self.assertEqual(pos, 0)
        self.assertEqual(child, [MASK, R, EOS, PAD])
        self.assertGreater(oracle.query(child), 0)
        self.assertEqual(cost.counts["model"], 1)
        self.assertEqual(cost.counts["value"], 4)

    def test_uncached_verifier_accounting_and_small_positive_values(self):
        maze = Maze(["S.G"])
        cost = Cost([3], 1)
        oracle = PathOracle(maze, cost)
        proposal = Proposal(FlatModel(), maze, cost)
        state = [R, R, EOS] + [MASK] * 15
        config = {"stop_on_eos": False}
        value, = values_for_states(oracle, proposal, oracle, [None], [state], config)
        self.assertEqual(value, 1 / MASK ** 15)
        self.assertEqual(oracle.query(state), value)
        self.assertEqual(cost.counts["value"], 1)
        self.assertEqual(oracle.query([R, R, EOS]), 1)
        self.assertEqual(oracle.requests, 3)
        with self.assertRaises(BudgetExhausted):
            oracle.query([U, R, EOS])
        self.assertEqual(cost.counts["reward"], 1)

        # A verifier using the shared default still gets the original floor.
        default_verifier = SimpleNamespace(values=oracle.values)
        self.assertEqual(values_for_states(oracle, proposal, default_verifier, [None], [state], config), [1e-8])

    def test_curves_equal_independent_hard_stops(self):
        maze = Maze(["S.", ".G"])
        start = [MASK] * 4
        budgets = [1, 2, 5, 16, 32, 64, 128]
        for policy in ("left_to_right", "any_position"):
            model = FlatModel()
            full = run_case(model, maze, start, policy, 23, budgets, 0.25, 2, 0)
            self.assertEqual(full["model_nfe"], model.rows)
            self.assertEqual(full["verifier_calls"], 1 + full["value_calls"] + full["reward_calls"])
            for point in full["curve"]:
                weight, cap = point["verifier_weight"], point["budget"]
                single = run_case(model, maze, start, policy, 23, [cap], weight, 2, 0)
                for key in ("model_nfe", "verifier_calls", "success", "excess_path_length",
                            "backward_edits", "backward_action_edits", "distinct_suffix_actions_removed"):
                    self.assertEqual(point[key], single[key], (policy, weight, cap, key))
                self.assertEqual(point["spent"], single["model_nfe"] + weight * single["verifier_calls"])
                self.assertLessEqual(point["spent"], cap)
        # The cap expires after the model row, during a candidate batch.
        row = run_case(FlatModel(), maze, start, "any_position", 1, [3], 1, 2, 0)
        self.assertEqual(row["output"], "????")
        self.assertEqual((row["model_nfe"], row["value_calls"], row["grading_calls"]), (1, 1, 1))

    def test_paired_eval_and_curve_denominators(self):
        boards = [Maze(["S.", ".G"]), Maze(["S.", "#G"])]
        raw = StringIO()
        rows = evaluate(FlatModel(), boards, 4, 0.3, 11, 19, [1, 64], 0.25, 2, 0.30, raw)
        parsed = map(json.loads, raw.getvalue().splitlines())
        self.assertEqual(rows, [dict(r, board=tuple(r["board"])) for r in parsed])
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertNotEqual(a["policy"], b["policy"])
            for key in ("draw_seed", "case", "board_index", "initial", "demonstration"):
                self.assertEqual(a[key], b[key])
        curves = StringIO()
        write_curves(curves, rows, grid_spec("2:0.3:4"), [11])
        points = list(map(json.loads, curves.getvalue().splitlines()))
        self.assertEqual(len(points), 3 * 2 * 2 * 2)
        for point in points:
            self.assertEqual(point["n"], len(boards))
            if point["budget"] == 1:
                self.assertEqual(point["goal_rate"], 0)
                self.assertIsNone(point["mean_excess_on_success"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "curves.png"
            data_path = path.with_suffix(".json")
            with patch.dict("sys.modules", {"matplotlib": None, "matplotlib.figure": None}):
                with self.assertLogs(plot_curves.__module__, level="WARNING") as notice:
                    plot_curves(points, path)
            self.assertFalse(path.exists())
            self.assertEqual(json.loads(data_path.read_text(encoding="utf-8")), points)
            self.assertIn(str(data_path), notice.output[0])

            try:
                import_module("matplotlib.figure")
            except ImportError:
                return
            plot_curves(points, path)
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
