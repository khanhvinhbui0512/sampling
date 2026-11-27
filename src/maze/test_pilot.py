from itertools import product
import random
import unittest

import torch

from .model import MazeMDM, masked_loss
from src.algorithms.vgb_candidates import build_state_value_candidates
from .pilot import PathTask, Proposal, run_case, summarize
from .task import ACTIONS, MASK, Maze, make_boards


class MazeTests(unittest.TestCase):
    def test_goal_absorption_collision_and_excess(self):
        maze = Maze(["S.G", ".#."])
        right, down, up = map(ACTIONS.index, "RDU")
        self.assertEqual(maze.score([right, right, up]), (True, True, 0))
        self.assertEqual(maze.score([down, up, right, right]), (True, True, 2))
        self.assertEqual(maze.score([right]), (True, False, None))
        self.assertEqual(maze.score([up]), (False, False, None))
        self.assertEqual(maze.score([right, right, MASK]), (False, False, None))

    def test_partial_value_agrees_with_enumeration(self):
        maze = Maze(["S.", ".G"])
        paths = ((a, 1, b) for a, b in product(range(4), repeat=2))
        self.assertEqual(maze.value([MASK, 1, MASK]), sum(maze.score(p)[1] for p in paths) / 16)

    def test_split_and_training(self):
        train = make_boards(8, 4, 0.22, 1, "train")
        test = make_boards(8, 4, 0.22, 1, "eval")
        self.assertTrue({m.rows for m in train}.isdisjoint(m.rows for m in test))
        rng = random.Random(3)
        paths = [m.demonstration(10, rng) for m in train]
        self.assertTrue(all(m.score(p)[1] for m, p in zip(train, paths)))
        model = MazeMDM(4, 10)
        loss = masked_loss(model, torch.tensor([m.features() for m in train]), torch.tensor(paths))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)

    def test_backtracking_and_actual_costs(self):
        maze = Maze(["S.", ".G"])
        model = MazeMDM(2, 6).eval()
        row = run_case(model, maze, 6, "corrupt_prefix", "left_to_right", seed=3, budget=6)
        self.assertTrue(row["success"])
        self.assertGreaterEqual(row["backward_edits"], 2)
        for policy in ("any_position", "left_to_right"):
            row = run_case(model, maze, 6, "masked", policy, seed=3, budget=1)
            self.assertEqual(row["model_nfe"], 1)
            self.assertEqual(row["verifier_calls"], row["value_calls"] + row["reward_calls"] + 1)
            self.assertIsNone(summarize([row])["mean_excess_on_success"])

    def test_vgb_can_remove_first_action_and_keep_later_action(self):
        maze = Maze(["S.", ".G"])
        state = [ACTIONS.index("U"), ACTIONS.index("R"), MASK, MASK]
        harness = Proposal(MazeMDM(2, 4).eval(), maze)
        task = PathTask(maze, state)
        _, _, backward, _ = build_state_value_candidates(
            task, harness, None, [{}], [state], torch.zeros(1, 4, 4), [maze.value(state)],
            {"B": 1, "K": 4, "L_f": 4, "L_b": 4, "lambda": 1.0})
        early_edit, = [move for move in backward[0] if move["pos"] == [0]]
        self.assertEqual(early_edit["state"], [MASK, state[1], MASK, MASK])
        self.assertGreater(maze.value(early_edit["state"]), maze.value(state))
