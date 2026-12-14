"""CPU checks for the Maze v3 revision."""

import math
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from torch import nn

from ..task import EOS, MASK, PAD, Maze
from . import __main__ as cli
from .accounting import Accounting, BudgetExhausted
from .analysis import early_stop_table
from .boards import Board, enumerate_routes
from .evaluation import Fidelity, Proposal, l2r_target
from .potentials import CONST, EXACT, Lookahead, Noisy, PotentialSpec, potential_error
from .samplers import (
    CACHE_ONLY_LIMIT, CONTROL_ARMS, GUIDED_ARMS, CarsStream, Task, VGBChain, diagnostic_families, draw_plugin,
    draw_smc, run_stream, weighted_family,
)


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
                    actual, failures, fidelity = draw_smc(task, proposal, self.endings, Random(99), size,
                                                          particle_rngs=[Random(i) for i in range(size)])
                resample.assert_not_called()
                self.assertEqual(failures, 0)
                self.assertEqual(sum(actual.values()), size)
                self.assertEqual(actual, expected)
                self.assertEqual(fidelity, expected)

    @torch.inference_mode()
    def test_smc_keeps_coverage_before_the_final_resample(self):
        calls = Accounting((100,))
        proposal = Proposal(self.model, self.board, calls)
        task = Task(self.board, calls, CONST.bind(self.board, proposal, self.endings, self.exact, {}))
        rngs = [Mock() for _ in range(2)]
        rngs[0].choices.side_effect = [[0], [1], [3]]
        rngs[1].choices.side_effect = [[0], [3], [1]]
        with patch("src.maze.v3.samplers.resampling_indices", return_value=torch.tensor([0, 0])) as resample:
            particles, failed, fidelity = draw_smc(task, proposal, self.endings, Random(99), 2, particle_rngs=rngs)
        resample.assert_called_once()
        log_weights, scheme = resample.call_args.args
        self.assertEqual(scheme, "systematic")
        self.assertAlmostEqual(float((log_weights[0] - log_weights[1]).exp()), 2.0, places=6)
        self.assertEqual((len(particles), failed, len(fidelity)), (2, 0, 1))
        calls.record_population(particles, failed, fidelity)
        point = calls.curves(self.board, Fidelity(self.target))[0]
        self.assertEqual((point["distinct"], point["fidelity_n"], point["collision_pairs"]), (2, 2, 1))
        self.assertEqual((point["valid"], point["duplicate_share"]), (2, 0))

    @torch.inference_mode()
    def test_smc_keeps_completions_and_deaths_before_intermediate_resampling(self):
        calls = Accounting((100,))
        proposal = Proposal(self.model, self.board, calls)
        task = Task(self.board, calls, CONST.bind(self.board, proposal, self.endings, self.exact, {}))
        rngs = [Mock() for _ in range(4)]
        # One short particle finishes, two die, and the remaining long particle fills the population.
        for rng, choices in zip(rngs, [(0, 1, 3, 3, 1), (1, 1, 0, 3, 1), (0, 0, 3, 1), (0, 2, 3, 1)]):
            rng.choices.side_effect = [[choice] for choice in choices]
        with patch("src.maze.v3.samplers.resampling_indices", return_value=torch.tensor([1, 1, 1, 1])) as resample:
            particles, failed, fidelity = draw_smc(task, proposal, self.endings, Random(99), 4, particle_rngs=rngs)
        resample.assert_called_once()
        short, long = (1, 3, EOS, PAD, PAD), (1, 0, 3, 1, EOS)
        self.assertEqual(particles, Counter({short: 1, long: 4}))
        self.assertEqual(failed, 2)
        self.assertEqual(fidelity, Counter({long: 4}))
        calls.record_population(particles, failed, fidelity)
        point = calls.curves(self.board, Fidelity(self.target))[0]
        self.assertEqual((point["distinct"], point["valid"], point["failed"], point["fidelity_n"]), (2, 5, 2, 4))

    @torch.inference_mode()
    def test_root_flip_is_ignored(self):
        queried = set()

        def flipped(states):
            queried.update(states)
            return [0.0 if state == self.exact.root else self.exact(state) for state in states]

        spec = Mock()
        spec.bind.return_value = flipped
        for arm in ("vgb", "vgb_momentum", "smc4", "smc16"):
            with self.subTest(arm=arm):
                result = run_stream(self.model, self.board, spec, arm, 5, (100,), self.endings, self.exact, {})
                self.assertGreater(result["curve"][0]["valid"], 0)
        self.assertTrue(queried)
        self.assertNotIn(self.exact.root, queried)

    @torch.inference_mode()
    def test_vgb_stationary_leaf_entry_law(self):
        # Enumerate the implemented transition kernel and solve for its stationary
        # distribution. The emitted law is the stationary flow into each leaf.
        for momentum in (False, True):
            with self.subTest(momentum=momentum):
                calls = Accounting((100,))
                task = Task(self.board, calls, Noisy(self.board, self.exact, sigma=1, q=0))
                chain = VGBChain(task, Proposal(self.model, self.board, calls), self.endings, momentum)
                start = (tuple(chain.path), chain.direction)
                nodes, indices, edges = [start], {start: 0}, []
                with patch("src.maze.v3.samplers.sample_grouped_choices") as sample:
                    for node in nodes:
                        path, direction = node
                        chain.path, chain.direction = list(path), direction
                        sample.return_value = [None]
                        chain.step()
                        choices, = sample.call_args.args[0]
                        weights = [choice["weight"] for choice in choices] or [1.0]
                        for choice, weight in zip(choices or [None], weights):
                            chain.path, chain.direction = list(path), direction
                            sample.return_value = [choice]
                            leaf = chain.step()
                            destination = (tuple(chain.path), chain.direction)
                            if destination not in indices:
                                indices[destination] = len(nodes)
                                nodes.append(destination)
                            edges.append((indices[node], indices[destination], weight / sum(weights), leaf))
                kernel = torch.zeros((len(nodes), len(nodes)), dtype=torch.float64)
                for i, j, p, _ in edges:
                    kernel[i, j] += p
                system = kernel.T - torch.eye(len(nodes), dtype=kernel.dtype)
                system[-1] = 1
                constraint = torch.zeros(len(nodes), dtype=kernel.dtype)
                constraint[-1] = 1
                stationary = torch.linalg.solve(system, constraint)
                law = Counter()
                for i, _, probability, leaf in edges:
                    if leaf is not None:
                        law[leaf] += float(stationary[i]) * probability
                self.assertEqual(law.keys(), self.target.keys())
                for leaf, probability in self.target.items():
                    self.assertAlmostEqual(law[leaf] / law.total(), probability, places=12)

    @torch.inference_mode()
    def test_cars_exact_acceptance_law_before_and_after_rejection(self):
        class NeedChoice(Exception):
            pass

        def attempt_law(cars, root):
            law, rejected_root = Counter(), None
            pending = [((), 1.0)]
            for picks, probability in pending:
                cars.root = deepcopy(root)
                remaining = iter(picks)

                def choose(weights, _rng):
                    choice = next(remaining, None)
                    if choice is None:
                        raise NeedChoice(weights)
                    return choice

                try:
                    with patch("src.maze.v3.samplers.categorical", side_effect=choose):
                        route, status = cars.draw(Random(0), 4 * self.board.horizon)
                except NeedChoice as request:
                    weights, = request.args
                    pending.extend((picks + (i,), probability * weight / sum(weights))
                                   for i, weight in enumerate(weights) if weight > 0)
                    continue
                self.assertIsNone(status)
                law[route] += probability
                if route is None and rejected_root is None:
                    rejected_root = cars.root
            self.assertAlmostEqual(law.total(), 1.0, places=14)
            law.pop(None, None)
            self.assertEqual(law.keys(), self.target.keys())
            for route, probability in self.target.items():
                self.assertAlmostEqual(law[route] / law.total(), probability, places=14)
            return rejected_root

        for prune in (False, True):
            with self.subTest(prune=prune):
                calls = Accounting((100,))
                task = Task(self.board, calls, self.exact.values)
                cars = CarsStream(task, Proposal(self.model, self.board, calls), self.endings, prune)
                rejected = attempt_law(cars, cars.root)
                self.assertIsNotNone(rejected)
                attempt_law(cars, rejected)

    @torch.inference_mode()
    def test_epsilon_exact_and_noisy(self):
        proposal = Proposal(self.model, self.board)
        families = list(diagnostic_families(self.board, proposal, self.endings, self.exact, draws=16))
        error = potential_error(self.exact.values, families)
        self.assertEqual(error["epsilon"], 0.0)
        self.assertAlmostEqual(error["epsilon_mis"], 0.0, places=14)
        self.assertEqual((error["sibling_auc"], error["spearman"], error["child_false_zero_rate"]), (1, 1, 0))
        noisy = Noisy(self.board, self.exact, sigma=1, q=0)
        self.assertGreater(potential_error(noisy, families)["epsilon"], 0.0)
        children = families[0][1]
        self.assertEqual(noisy(children), list(reversed(noisy(tuple(reversed(children))))))

    def test_epsilon_mis_conditions_away_missing_true_mass(self):
        family = ((0.25, 0.25, 0.5), ((0,), (1,), (2,)), (1, 1, 0), False)
        error = potential_error(lambda states: (0, 1, 0.125), [family])
        self.assertAlmostEqual(error["epsilon"], 0.5)
        self.assertAlmostEqual(error["epsilon_mis"], 0.2)

    @torch.inference_mode()
    def test_shared_row_cache_and_unbilled_lookahead(self):
        calls = Accounting((5,))
        proposal = Proposal(self.model, self.board, calls)
        state = (MASK, MASK, EOS, PAD, PAD)
        predict = PotentialSpec("lookahead-2", depth=2).bind(self.board, proposal, self.endings, self.exact, {})
        task = Task(self.board, calls, predict)
        self.assertGreater(task.values([state])[0], 0)
        lookahead_rows = calls.counts["lookahead_rows"]
        self.assertGreater(lookahead_rows, 0)
        self.assertEqual(calls.counts["model_nfe"], 0)
        self.assertEqual(calls.counts["value_calls"], 1)
        row, repeated = proposal.action_probs([state, state])
        self.assertEqual(row, repeated)
        self.assertEqual(proposal.action_probs([state]), [row])
        self.assertEqual(calls.counts["model_nfe"], 1)
        self.assertEqual(self.model.rows, lookahead_rows + 1)

    def test_value_and_terminal_caches_bill_once_per_distinct_state(self):
        calls = Accounting((100,))
        predict = Mock(wraps=self.exact.values)
        task = Task(self.board, calls, predict)
        ending = (MASK, MASK, EOS, PAD, PAD)
        first, second = (1, MASK, EOS, PAD, PAD), (3, MASK, EOS, PAD, PAD)
        terminal = (1, 3, EOS, PAD, PAD)

        initial = [ending, first, terminal, ending, first]
        self.assertEqual(task.values(initial), self.exact.values(initial))
        self.assertEqual(task.reward_state(None, list(terminal), None), 1.0)
        later = [first, second, terminal, ending, second]
        self.assertEqual(task.values(later), self.exact.values(later))
        self.assertEqual([call.args[0] for call in predict.call_args_list], [[ending, first], [second]])
        self.assertEqual(calls.counts["value_calls"], 3)
        self.assertEqual(calls.counts["terminal_checks"], 1)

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

    def test_all_arms_bill_the_interrupted_attempt(self):
        for arm in (*CONTROL_ARMS, *GUIDED_ARMS):
            with self.subTest(arm=arm):
                row = run_stream(self.model, self.board, EXACT, arm, 128, (1,), self.endings, self.exact, {})
                self.assertEqual(row["counts"]["model_nfe"], 1)
                failures = int(arm[3:]) if arm.startswith("smc") else 1
                self.assertEqual([point["failed"] for point in row["curve"]], [failures] * 3)
                self.assertEqual(row["stop"], "budget")

    @torch.inference_mode()
    def test_cache_only_stop_counts_the_same_work_across_arms(self):
        board = Board.build(Maze(("SG", "##")), 2)
        routes = enumerate_routes(board)
        model = ToyModel()
        model.scores[:3] = -math.inf  # Only Right has positive model mass.
        endings, exact, _ = l2r_target(model, board, routes)
        proposal = Proposal(model, board)
        proposal.action_probs([(MASK, EOS)])
        model.rows = 0
        cases = [(arm, True) for arm in (*CONTROL_ARMS, *GUIDED_ARMS)] + [("plugin", False)]
        for arm, precovered in cases:
            with self.subTest(arm=arm, precovered=precovered):
                calls = Accounting((100,))
                if precovered:
                    calls.record(routes[0])
                task = Task(board, calls, exact.values)
                # Prefer the forward edge in plain VGB when both directions are available.
                with (patch("src.maze.v3.samplers.Accounting", return_value=calls),
                      patch("src.maze.v3.samplers.Proposal", return_value=proposal),
                      patch("src.maze.v3.samplers.Task", return_value=task),
                      patch("src.maze.v3.samplers.sample_grouped_choices",
                            side_effect=lambda groups: [choices[0] for choices in groups])):
                    row = run_stream(model, board, EXACT, arm, 5, (100,), endings, exact, {})
                discovery_work = 0 if precovered else board.horizon
                self.assertEqual(task.decisions, CACHE_ONLY_LIMIT * board.horizon + discovery_work)
                self.assertEqual(row["stop"], "cache_only_limit")
                self.assertEqual(row["counts"]["model_nfe"], 1)
                self.assertEqual(model.rows, 0)

    def test_early_stop_report_uses_final_model_rows_and_counts_reused_controls_once(self):
        rows = {}
        statuses = [("cache_only_limit", 9), ("support_exhausted", 10), ("budget", 9)] + [("budget", 40)] * 7
        for draw, (stop, nfe) in enumerate(statuses):
            rows["exact", "cars_terminal", "board", 461, draw] = dict(
                horizon=5, stop=stop, counts=dict(model_nfe=nfe), reused_control=False,
            )
        rows["const", "cars_terminal", "board", 461, 0] = {
            **rows["exact", "cars_terminal", "board", 461, 0], "reused_control": True,
        }
        small, large = early_stop_table(dict(budget_multipliers=(2, 8)), rows)
        self.assertEqual((small["streams"], small["early_stop_share"], small["early_stop_flag"]), (10, 0.1, False))
        self.assertEqual((large["streams"], large["early_stop_share"], large["early_stop_flag"]), (10, 0.2, True))

    def test_terminal_only_cars_never_uses_value(self):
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
                            checkpoints=[461], boards=[dict(board="a", side=10), dict(board="b", side=15)],
                            timing_unit=dict(board="b", checkpoint=461, potential="lookahead-8"),
                            potentials=[dict(name=spec.name) for spec in cli.PILOT_POTENTIALS])
            self.assertEqual(next(cli.unit_potentials(manifest, "b", 461))["name"], "lookahead-8")
            cli.write_json(prepared / "manifest.json", manifest)
            with (patch.object(cli, "source_code_hash", return_value="toy-code"),
                  patch.object(cli, "load_checkpoint", return_value=None),
                  patch.object(cli, "evaluate_unit", side_effect=[[{"toy": "b"}], RuntimeError("interrupted")]) as unit):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    cli.evaluate(prepared, out, True, 0, 1, "cpu")
            self.assertEqual([call.args[2]["board"] for call in unit.call_args_list], ["b", "a"])
            finished = out / "units" / "b-461.json"
            self.assertTrue(finished.is_file())
            self.assertFalse((out / "units" / "a-461.json").exists())
            original = finished.read_bytes()
            with (patch.object(cli, "source_code_hash", return_value="toy-code"),
                  patch.object(cli, "load_checkpoint", return_value=None),
                  patch.object(cli, "evaluate_unit", return_value=[{"toy": "a"}]) as unit):
                cli.evaluate(prepared, out, True, 0, 1, "cpu")
                cli.evaluate(prepared, out, True, 0, 1, "cpu")
            unit.assert_called_once()
            self.assertEqual(unit.call_args.args[2]["board"], "a")
            self.assertEqual(finished.read_bytes(), original)
            self.assertEqual(cli.read_json(out / "units" / "a-461.json")["rows"], [{"toy": "a"}])


if __name__ == "__main__":
    unittest.main()
