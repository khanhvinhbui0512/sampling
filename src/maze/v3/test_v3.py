"""CPU checks for the v3 invariants (run on CECS)."""

import math
import unittest
from collections import Counter
from random import Random

import torch
from torch import nn

from ..task import EOS, MASK, CompletionValue, Maze
from .accounting import Accounting, BudgetExhausted
from .boards import Board, enumerate_routes
from .potentials import EXACT, Lookahead, Noisy, potential_error
from .samplers import ExactSampler, Proposal, Task, draw_plugin, run_stream


class ToyProposal(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.rows = 0

    def forward(self, boards, states):
        self.rows += len(states)
        return self.anchor + torch.zeros((*states.shape, MASK), device=states.device)


class MazeV3Tests(unittest.TestCase):
    def setUp(self):
        self.board = Board.build(Maze(("S.", ".G")), 3)
        self.routes = enumerate_routes(self.board)

    @torch.inference_mode()
    def test_exact_plugin_valid_and_uniform_with_uniform_proposal(self):
        model = ToyProposal()
        calls = Accounting((4000,), 0.1)
        task = Task(self.board, calls, EXACT.bind(self.board, {}))
        proposal = Proposal(model, self.board, calls)
        rng = Random(20261214)
        observed = Counter(draw_plugin(task, proposal, rng, set()) for _ in range(1024))
        self.assertEqual(set(observed), set(self.routes))
        expected = 1024 / len(self.routes)
        statistic = sum((observed[route] - expected) ** 2 / expected for route in self.routes)
        self.assertLess(statistic, 10.828)  # Chi-square critical value, df=1, alpha=0.001.
        self.assertEqual(calls.counts, dict(model_nfe=3072, value_calls=12288, terminal_checks=6144))
        self.assertEqual(calls.counts["model_nfe"], model.rows)

    def test_exact_ceiling_excludes_previously_drawn_routes(self):
        task = Task(self.board, Accounting((128,), 0.1, oracle_only=True), None)
        sampler = ExactSampler(task)
        rng = Random(16)
        self.assertEqual({sampler.draw(rng), sampler.draw(rng)}, set(self.routes))
        self.assertIsNone(sampler.draw(rng))

    def test_infinite_lookahead_equals_exact(self):
        exact = CompletionValue(self.board.maze)
        lookahead = Lookahead(self.board.maze, math.inf)
        partials = [(MASK,) * 3, (0, MASK, EOS), (MASK, 3, MASK), (1, 3, EOS)]
        for state in partials:
            self.assertEqual(lookahead(state), exact(state))
        error = potential_error(EXACT.bind(self.board, {}), partials, [exact(s) for s in partials])
        self.assertEqual((error["auc"], error["spearman"], error["false_zero_rate"]), (1.0, 1.0, 0.0))

    def test_noisy_is_deterministic_across_instances_and_query_order(self):
        states = [(MASK,) * 3, (0, MASK, EOS), (MASK, 3, EOS), (1, MASK, MASK)]
        first = Noisy(self.board, sigma=1, q=0.2)
        second = Noisy(self.board, sigma=1, q=0.2)
        predicted = {state: first(state) for state in states}
        self.assertEqual(predicted, {state: second(state) for state in reversed(states)})
        flip = Noisy(self.board, sigma=0, q=1)
        self.assertEqual(flip(states[0]), 0.0)
        self.assertEqual(flip(states[1]), 1 / MASK)

    def test_accounting_freezes_at_adjusted_and_row_boundaries(self):
        calls = Accounting((1, 2, 3), 0.5)
        calls.charge("model_nfe")
        calls.charge("value_calls", 2)
        calls.charge("terminal_checks")
        calls.record(self.routes[0])
        calls.charge("model_nfe")
        with self.assertRaises(BudgetExhausted):
            calls.charge("model_nfe", 2)
        points = {(point["cost_mode"], point["budget"]): point
                  for point in calls.curves(self.board, None)}
        self.assertEqual(points["adjusted", 1]["value_calls"], 0)
        self.assertEqual(points["adjusted", 1]["distinct"], 0)
        self.assertEqual(points["adjusted", 2]["terminal_checks"], 1)
        self.assertEqual(points["model", 1]["distinct"], 1)
        self.assertEqual(points["model", 3]["model_nfe"], 2)

    def test_terminal_only_cars_never_uses_value(self):
        model = ToyProposal()

        def fail(states):
            self.fail("CARS terminal-only queried the intermediate potential.")

        row = run_stream(model, self.board, fail, "cars_terminal", 128, (8, 64), 0.1)
        self.assertEqual(row["counts"]["value_calls"], 0)
        self.assertEqual(row["counts"]["model_nfe"], model.rows)
        self.assertGreater(row["counts"]["terminal_checks"], 0)


if __name__ == "__main__":
    unittest.main()
