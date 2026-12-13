"""CPU checks for the Maze v3 revision."""

import math
import unittest
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn

from ..task import EOS, MASK, Maze
from . import __main__ as cli
from .accounting import Accounting, BudgetExhausted
from .boards import Board, enumerate_routes
from .evaluation import Fidelity, Proposal, l2r_target
from .potentials import Lookahead, Noisy, potential_error
from .samplers import Task, diagnostic_families, draw_plugin, draw_smc, run_stream, weighted_family


class ToyModel(nn.Module):
    """Actions have relative mass 1:2:1:4 and the two endings have equal prior."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.register_buffer("scores", torch.tensor([1, 2, 1, 4, 1, 1], dtype=torch.float32).log())
        self.rows = 0

    def forward(self, boards, states):
        self.rows += len(states)
        return self.anchor + self.scores.expand(*states.shape, MASK)


class MazeV3Tests(unittest.TestCase):
    def setUp(self):
        self.board = Board.build(Maze(("S.", ".G")), 5)
        self.routes = enumerate_routes(self.board)
        self.model = ToyModel()
        self.endings, self.exact, self.target = l2r_target(self.model, self.board, self.routes)
        self.model.rows = 0

    @torch.inference_mode()
    def test_exact_plugin_law_equals_conditioned_base_analytically(self):
        self.assertEqual([end for end, _ in self.endings], [2, 4])
        self.assertEqual(len(self.routes), 6)
        task = Task(self.board, Accounting((4000,)), self.exact.values)
        proposal = Proposal(self.model, self.board, task.calls)
        law = {}

        def multiply(state, probability):
            if MASK not in state:
                law[state] = probability
                return
            children, _, weights = weighted_family(task, proposal, self.endings, state)
            for child, weight in zip(children, weights):
                if weight > 0:
                    multiply(child, probability * weight / sum(weights))

        multiply(task.root, 1.0)
        action_mass = (1 / 8, 2 / 8, 1 / 8, 4 / 8)
        joint = {route: 0.5 * math.prod(action_mass[t] for t in route[:route.index(EOS)])
                 for route in self.routes}
        self.assertEqual(law.keys(), joint.keys())
        self.assertAlmostEqual(math.fsum(law.values()), 1.0, places=14)
        for route in self.routes:
            self.assertAlmostEqual(law[route], joint[route] / sum(joint.values()), places=7)
            self.assertAlmostEqual(law[route], self.target[route], places=14)

    @torch.inference_mode()
    def test_exact_smc_matches_independent_plugin_draws(self):
        for size in (4, 16):
            with self.subTest(size=size):
                task = Task(self.board, Accounting((4000,)), self.exact.values)
                proposal = Proposal(self.model, self.board, task.calls)
                expected = Counter(draw_plugin(task, proposal, self.endings, Random(i)) for i in range(size))
                with patch("src.maze.v3.samplers.resampling_indices") as resample:
                    actual, failures = draw_smc(task, proposal, self.endings, Random(99), size,
                                                particle_rngs=[Random(i) for i in range(size)])
                resample.assert_not_called()
                self.assertEqual(failures, 0)
                self.assertEqual(sum(actual.values()), size)
                self.assertEqual(actual, expected)

    @torch.inference_mode()
    def test_epsilon_exact_and_noisy(self):
        proposal = Proposal(self.model, self.board)
        families = list(diagnostic_families(self.board, proposal, self.endings, self.exact, draws=16))
        error = potential_error(self.exact.values, families)
        self.assertEqual(error["epsilon"], 0.0)
        self.assertEqual((error["sibling_auc"], error["spearman"], error["child_false_zero_rate"]), (1, 1, 0))
        noisy = Noisy(self.board, self.exact, sigma=1, q=0)
        self.assertGreater(potential_error(noisy, families)["epsilon"], 0.0)
        children = families[0][1]
        self.assertEqual(noisy(children), list(reversed(noisy(tuple(reversed(children))))))

    @torch.inference_mode()
    def test_full_depth_lookahead_equals_exact_on_tiny_board(self):
        proposal = Proposal(self.model, self.board)
        guide = Lookahead(self.board, proposal, self.endings, self.board.horizon)
        families = list(diagnostic_families(self.board, proposal, self.endings, self.exact, draws=8))
        for _, states, exact, _ in families:
            for observed, expected in zip(guide(states), exact):
                self.assertAlmostEqual(observed, expected, places=14)

    def test_accounting_freezes_at_fixed_cost_and_row_boundaries(self):
        calls = Accounting((1, 2, 3))
        calls.charge("model_nfe")
        calls.charge("value_calls", 2)
        calls.charge("terminal_checks")
        calls.record(self.routes[0])
        calls.charge("model_nfe")
        with self.assertRaises(BudgetExhausted):
            calls.charge("model_nfe", 2)
        points = {(point["verifier_weight"], point["budget"]): point for point in calls.curves(self.board)}
        self.assertEqual(points[0.1, 1]["value_calls"], 0)
        self.assertEqual(points[0.1, 1]["distinct"], 0)
        self.assertEqual(points[0.1, 2]["terminal_checks"], 1)
        self.assertEqual(points[1.0, 2]["terminal_checks"], 0)
        self.assertEqual(points[0.0, 1]["distinct"], 1)
        self.assertEqual(points[0.0, 3]["model_nfe"], 2)

    def test_fidelity_exact_null_tv_for_one_draw(self):
        fidelity = Fidelity(self.target)
        route = self.routes[0]
        point = fidelity.metrics(Counter({route: 1}), 1)
        self.assertAlmostEqual(point["tv_expected"], 1 - sum(p * p for p in self.target.values()))
        self.assertAlmostEqual(point["tv"], 1 - self.target[route])
        self.assertEqual(point["collision_expected"], 0)

    def test_terminal_only_cars_never_uses_value_and_bills_final_failure(self):
        row = run_stream(self.model, self.board, None, "cars_terminal", 128, (1,), self.endings, self.exact, {})
        self.assertEqual(row["counts"]["value_calls"], 0)
        self.assertEqual(row["counts"]["model_nfe"], 1)
        self.assertEqual([point["failed"] for point in row["curve"]], [1, 1, 1])
        self.assertEqual(row["stop"], "budget")

        class UnusablePotential:
            def bind(self, *args):
                raise AssertionError("CARS terminal-only requested V-hat")

        row = run_stream(self.model, self.board, UnusablePotential(), "cars_terminal", 128, (8, 64),
                         self.endings, self.exact, {})
        self.assertEqual(row["counts"]["value_calls"], 0)
        self.assertEqual(row["counts"]["model_nfe"], self.model.rows + 1)
        self.assertGreater(row["counts"]["terminal_checks"], 0)

    def test_resume_skips_completed_units_and_retries_interrupted_unit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, out = root / "prepared", root / "results"
            prepared.mkdir()
            manifest = dict(protocol=cli.PROTOCOL, mode="pilot", code_hash="toy-code",
                            checkpoints=[461], boards=[{"board": b, "side": 10} for b in ("a", "b")])
            cli.write_json(prepared / "manifest.json", manifest)
            with (patch.object(cli, "source_code_hash", return_value="toy-code"),
                  patch.object(cli, "load_checkpoint", return_value=None),
                  patch.object(cli, "evaluate_unit", side_effect=[[{"toy": "a"}], RuntimeError("interrupted")])):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    cli.evaluate(prepared, out, True, 0, 1, "cpu")
            finished = out / "units" / "a-461.json"
            self.assertTrue(finished.is_file())
            self.assertFalse((out / "units" / "b-461.json").exists())
            original = finished.read_bytes()
            with (patch.object(cli, "source_code_hash", return_value="toy-code"),
                  patch.object(cli, "load_checkpoint", return_value=None),
                  patch.object(cli, "evaluate_unit", return_value=[{"toy": "b"}]) as unit):
                cli.evaluate(prepared, out, True, 0, 1, "cpu")
                cli.evaluate(prepared, out, True, 0, 1, "cpu")
            unit.assert_called_once()
            self.assertEqual(unit.call_args.args[2]["board"], "b")
            self.assertEqual(finished.read_bytes(), original)
            self.assertEqual(cli.read_json(out / "units" / "b-461.json")["rows"], [{"toy": "b"}])


if __name__ == "__main__":
    unittest.main()
