"""CPU checks for the Maze v3 revision."""

import json
import math
import unittest
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from ..task import EOS, MASK, PAD, Maze
from . import __main__ as cli
from .accounting import Accounting, BudgetExhausted, fidelity_budget
from .analysis import early_stop_table
from .artifacts import fidelity_arms, paired_fidelity
from .boards import BOARD_SEED, ENUM_LIMIT, MIN_ROUTES, MODEL_HORIZON, MODEL_SIDE, Board, enumerate_routes, make_boards
from .evaluation import Fidelity, Proposal, l2r_target
from .potentials import (
    CONST, EXACT, Lookahead, Noisy, PotentialSpec, law_diagnostics, potential_error, spatial_planes, support_ceiling,
)
from .prereg import holm, hypothesis_fidelity, hypothesis_h1, hypothesis_h2, isotonic_crossing, preregistered_results
from .samplers import (
    CONTROL_ARMS, GUIDED_ARMS, SMC_ARMS, CarsStream, Task, VGBChain, diagnostic_families, draw_plugin,
    draw_smc, run_stream, weighted_family,
)
from .training import board_tensors, prefix_batch
from .tuning import choose_config, freeze_tuning, learned_gate, ratio_interval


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
                    fidelity = draw_smc(task, proposal, self.endings, Random(99), size, fidelity_rng=Random(99),
                                        particle_rngs=[Random(i) for i in range(size)])
                resample.assert_not_called()
                self.assertEqual(task.calls.failed, 0)
                self.assertEqual(task.calls.valid, size)
                self.assertEqual(task.calls.routes, expected)
                self.assertIn(fidelity, expected)
                self.assertFalse(task.calls.fidelity_routes)

    @torch.inference_mode()
    def test_smc_fidelity_draws_one_leaf_using_final_weights(self):
        calls = Accounting((100,))
        proposal = Proposal(self.model, self.board, calls)
        task = Task(self.board, calls, CONST.bind(self.board, proposal, self.endings, self.exact, {}))
        rngs = [Mock() for _ in range(2)]
        rngs[0].choices.side_effect = [[0], [1], [3]]
        rngs[1].choices.side_effect = [[0], [3], [1]]
        output = Mock()
        output.choices.return_value = [1]
        with patch("src.maze.v3.samplers.resampling_indices") as resample:
            fidelity = draw_smc(task, proposal, self.endings, Random(99), 2, fidelity_rng=output, particle_rngs=rngs)
        resample.assert_not_called()
        weights = output.choices.call_args.kwargs["weights"]
        self.assertAlmostEqual(weights[0] / weights[1], 2.0, places=6)
        self.assertEqual(fidelity, (3, 1, EOS, PAD, PAD))
        point = calls.curves(self.board)[0]
        self.assertEqual((point["distinct"], point["failed"]), (2, 0))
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
            fidelity = draw_smc(task, proposal, self.endings, Random(99), 4, fidelity_rng=Random(1), particle_rngs=rngs)
        resample.assert_called_once()
        short, long = (1, 3, EOS, PAD, PAD), (1, 0, 3, 1, EOS)
        self.assertEqual(calls.routes, Counter({short: 1, long: 4}))
        self.assertEqual(calls.failed, 2)
        self.assertEqual(calls.counts["reveals"], 18)
        self.assertEqual(fidelity, long)
        self.assertFalse(calls.fidelity_routes)

    @torch.inference_mode()
    def test_smc_clone_uses_only_unfinished_donors(self):
        calls = Accounting((100,))
        proposal = Proposal(self.model, self.board, calls)
        task = Task(self.board, calls, CONST.bind(self.board, proposal, self.endings, self.exact, {}))
        rngs = [Mock() for _ in range(4)]
        for rng, choices in zip(rngs, [(0, 1, 3), (1, 1, 0, 3, 1), (0, 0, 3, 1), (0, 2, 3, 1)]):
            rng.choices.side_effect = [[choice] for choice in choices]
        rng = Mock()
        rng.choice.side_effect = lambda donors: donors[0]
        draw_smc(task, proposal, self.endings, rng, 4, particle_rngs=rngs, clone=True)
        self.assertEqual([call.args[0] for call in rng.choice.call_args_list], [[1], [1]])
        self.assertEqual(calls.routes, Counter({(1, 3, EOS, PAD, PAD): 1, (1, 0, 3, 1, EOS): 3}))

    @torch.inference_mode()
    def test_smc_keeps_completed_particles_when_the_budget_interrupts_the_population(self):
        calls = Accounting((12,))
        proposal = Proposal(self.model, self.board, calls)
        task = Task(self.board, calls, self.exact.values)
        rngs = [Mock() for _ in range(4)]
        for rng, choices in zip(rngs, [(0, 1, 3), (0, 3, 1), (1, 1, 0), (1, 3, 2)]):
            rng.choices.side_effect = [[choice] for choice in choices]
        with self.assertRaises(BudgetExhausted):
            draw_smc(task, proposal, self.endings, Random(99), 4, particle_rngs=rngs)
        point = calls.curves(self.board)[0]
        self.assertEqual((point["reveals"], point["valid"], point["distinct"], point["budget_failures"]),
                         (12, 2, 2, 2))
        self.assertFalse(calls.fidelity_routes)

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
                calls = Accounting()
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
                calls = Accounting()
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
        family = ((0.25, 0.25, 0.5), ((0,), (1,), (2,)), (1, 1, 0), False, 0, 0)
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
        for _, states, exact, _, _, _ in families:
            for observed, expected in zip(guide(states), exact):
                self.assertAlmostEqual(observed, expected, places=14)

    def test_fidelity_exact_null_tv_for_one_draw(self):
        fidelity = Fidelity(self.target)
        route = self.routes[0]
        point = fidelity.metrics(Counter({route: 1}), 1)
        self.assertAlmostEqual(point["tv_expected"], 1 - sum(p * p for p in self.target.values()))
        self.assertAlmostEqual(point["tv"], 1 - self.target[route])
        self.assertEqual(point["collision_expected"], 0)

    def test_fidelity_chi_square_pools_rare_prefixes(self):
        routes = [(i, i, i, EOS) for i in range(4)]
        target = dict(zip(routes, (0.6, 0.3, 0.06, 0.04)))
        observed = Counter(dict(zip(routes, (27, 18, 1, 4))))
        result = Fidelity(target).metrics(observed, 50)
        self.assertEqual(result["prefix_chi2_df"], 2)
        self.assertEqual(result["prefix_min_expected"], 5)
        self.assertAlmostEqual(result["prefix_chi2"], 0.9)

    def test_early_stop_report_uses_final_reveals_and_counts_reused_controls_once(self):
        rows = {}
        statuses = [("zero_mass", 39), ("support_exhausted", 40), ("budget", 39)] + [("budget", 160)] * 7
        for draw, (stop, reveals) in enumerate(statuses):
            rows["exact", "cars_terminal", "board", 461, draw] = dict(
                horizon=5, stop=stop, counts=dict(reveals=reveals, model_nfe=999, value_calls=0), reused_control=False,
            )
        rows["const", "cars_terminal", "board", 461, 0] = {
            **rows["exact", "cars_terminal", "board", 461, 0], "reused_control": True,
        }
        small, large = early_stop_table(dict(budget_multipliers=(8, 32)), rows)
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
            with (patch.object(cli, "evaluation_manifest", return_value=manifest),
                  patch.object(cli, "load_checkpoint", return_value=None),
                  patch.object(cli, "evaluate_unit", side_effect=[[{"toy": "b"}], RuntimeError("interrupted")]) as unit):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    cli.evaluate(prepared, out, True, 0, 1, "cpu")
            self.assertEqual([call.args[2]["board"] for call in unit.call_args_list], ["b", "a"])
            finished = out / "units" / "b-461.json"
            self.assertTrue(finished.is_file())
            self.assertFalse((out / "units" / "a-461.json").exists())
            original = finished.read_bytes()
            with (patch.object(cli, "evaluation_manifest", return_value=manifest),
                  patch.object(cli, "load_checkpoint", return_value=None),
                  patch.object(cli, "evaluate_unit", return_value=[{"toy": "a"}]) as unit):
                cli.evaluate(prepared, out, True, 0, 1, "cpu")
                cli.evaluate(prepared, out, True, 0, 1, "cpu")
            unit.assert_called_once()
            self.assertEqual(unit.call_args.args[2]["board"], "a")
            self.assertEqual(finished.read_bytes(), original)
            self.assertEqual(cli.read_json(out / "units" / "a-461.json")["rows"], [{"toy": "a"}])


    def test_accounting_freezes_each_cost_mode_and_ignores_model_rows(self):
        calls = Accounting((1, 2, 3))
        calls.charge("model_nfe", 45)
        calls.reveal()
        calls.charge("value_calls", 2)
        calls.record_completion(self.routes[0])
        calls.charge("decisions", 3)
        calls.reveal()
        with self.assertRaises(BudgetExhausted):
            calls.reveal(2)
        points = {(point["cost_mode"], point["verifier_weight"], point["budget"]): point
                  for point in calls.curves(self.board)}
        self.assertEqual(points["reveals", 0.1, 1]["value_calls"], 0)
        self.assertEqual(points["reveals", 1, 2]["value_calls"], 0)
        self.assertEqual(points["reveals", 0, 1]["distinct"], 1)
        self.assertEqual(points["reveals", 0, 3]["reveals"], 2)
        self.assertEqual(points["decisions", 0, 3]["decisions"], 1)
        self.assertEqual(points["reveals", 0, 3]["model_nfe"], 45)

    def test_every_arm_reaches_the_reveal_budget(self):
        budget = 192
        for arm in (*CONTROL_ARMS, *GUIDED_ARMS):
            with self.subTest(arm=arm):
                size = int(arm[3:]) if arm in SMC_ARMS else 4 if arm == "smc_clone" else 1
                row = run_stream(self.model, self.board, EXACT, arm, 128, (budget,), self.endings, self.exact, {},
                                 particles=size if arm == "smc_clone" else 0)
                self.assertEqual(row["stop"], "budget")
                point = row["curve"][0]
                self.assertLessEqual(point["reveals"], budget)
                self.assertGreater(point["reveals"] + point["budget_failures"], budget)
                self.assertLessEqual(point["budget_failures"], size)
                self.assertLess(row["counts"]["model_nfe"], budget)

    def test_vgb_backward_moves_spend_decisions_without_reveals(self):
        calls = Accounting((100,))
        task = Task(self.board, calls, self.exact.values)
        chain = VGBChain(task, Proposal(self.model, self.board, calls), self.endings, momentum=0)
        with patch("src.maze.v3.samplers.sample_grouped_choices", side_effect=lambda groups: [groups[0][-1]]):
            chain.step()
            self.assertEqual((calls.counts["decisions"], calls.counts["reveals"]), (1, 1))
            chain.step()
            self.assertEqual(chain.path, [(task.root, 1.0)])
            self.assertEqual((calls.counts["decisions"], calls.counts["reveals"]), (2, 1))

    def test_vgb_switch_spends_a_decision_without_a_reveal(self):
        calls = Accounting((100,))
        task = Task(self.board, calls, self.exact.values)
        chain = VGBChain(task, Proposal(self.model, self.board, calls), self.endings, momentum=0.5)
        with patch("src.maze.v3.samplers.sample_grouped_choices", return_value=[dict(kind="switch_up")]):
            chain.step()
        self.assertEqual(chain.direction, "up")
        self.assertEqual((calls.counts["decisions"], calls.counts["reveals"]), (1, 0))

    @torch.inference_mode()
    def test_exact_plugin_spends_one_reveal_per_route_token_through_eos(self):
        calls = Accounting((1000,))
        task = Task(self.board, calls, self.exact.values)
        proposal = Proposal(self.model, self.board, calls)
        rng = Random(3)
        total = 0
        for _ in range(32):
            route = draw_plugin(task, proposal, self.endings, rng)
            self.assertIn(route, self.target)
            total += route.index(EOS) + 1
            self.assertEqual(calls.counts["reveals"], total)
        self.assertEqual(calls.counts["decisions"], total)
        self.assertLess(calls.counts["model_nfe"], total)

    @torch.inference_mode()
    def test_matched_smc_fidelity_pass_emits_one_output_per_population(self):
        outputs = 8
        row = run_stream(self.model, self.board, EXACT, "smc4", 21, (), self.endings, self.exact, {},
                         fidelity=Fidelity(self.target), outputs=outputs)
        self.assertEqual((row["stop"], row["fidelity_n"], row["valid"]), ("outputs", outputs, 4 * outputs))
        self.assertTrue(row["matched"])
        self.assertEqual(row["reveals_per_output"], row["counts"]["reveals"] / outputs)

    @torch.inference_mode()
    def test_fidelity_cap_marks_even_the_last_output_unmatched(self):
        for cap, produced in ((2, 0), (3, 1)):
            with self.subTest(cap=cap):
                row = run_stream(self.model, self.board, EXACT, "plugin", 21, (cap,), self.endings[:1], self.exact, {},
                                 fidelity=Fidelity(self.target), outputs=1)
                self.assertEqual((row["stop"], row["fidelity_n"], row["matched"]), ("budget", produced, False))

    def test_fidelity_cap_leaves_room_for_the_largest_smc_population_at_exact(self):
        horizon, outputs = 19, 512
        self.assertGreater(fidelity_budget(horizon, outputs), max(int(arm[3:]) for arm in SMC_ARMS) * outputs * horizon)

    def test_fidelity_grid_and_paired_board_threshold(self):
        tuning = dict(fidelity_potentials=["exact", "lookahead-2"], smc_primary="smc16")
        manifest = dict(tuning=tuning)
        self.assertEqual(fidelity_arms(manifest, "lookahead-2"), ("plugin", "smc16"))
        self.assertEqual(fidelity_arms(manifest, "const"), ())
        self.assertEqual(fidelity_arms(manifest, "exact"), ("plugin", *SMC_ARMS, "vgb", "vgb_momentum"))
        ids = list("abcd")
        board = Mock()
        board.board_ids.return_value = ids
        rows = {(potential, arm, key, 461, 0): dict(
            board=key, reused_control=False, matched=(arm, key) not in {("smc64", "d"), ("vgb", "a")},
            collision_pairs=20 if arm == "plugin" and potential != "exact" else 10, collision_expected=10,
        ) for potential in tuning["fidelity_potentials"] for arm in fidelity_arms(manifest, potential) for key in ids}
        paired, dropped = paired_fidelity(rows)
        self.assertEqual(dropped, {"d"})
        self.assertTrue(all(key[2] != "d" for key in paired))
        result = hypothesis_fidelity(board, rows, paired, dropped, tuning["fidelity_potentials"], 512, "smc16")
        self.assertTrue(result["evaluable"])
        self.assertTrue(result["supported"])
        self.assertEqual((result["complete_boards"], result["dropped_boards"], result["p"]), (3, 1, 0))
        self.assertTrue(result["exact_in_band"])
        out_of_band = {key: dict(row, collision_pairs=20) if key[0] == "exact" and key[1] == "plugin" else row
                       for key, row in rows.items()}
        paired_oob, dropped_oob = paired_fidelity(out_of_band)
        result = hypothesis_fidelity(board, out_of_band, paired_oob, dropped_oob,
                                     tuning["fidelity_potentials"], 512, "smc16")
        self.assertFalse(result["exact_in_band"])
        self.assertFalse(result["supported"])
        rows["exact", "smc4", "c", 461, 0]["matched"] = False
        paired, dropped = paired_fidelity(rows)
        result = hypothesis_fidelity(board, rows, paired, dropped, tuning["fidelity_potentials"], 512, "smc16")
        self.assertFalse(result["evaluable"])
        self.assertIsNone(result["p"])

    @torch.inference_mode()
    def test_exact_whole_law_diagnostics_and_false_zero_support(self):
        proposal = Proposal(self.model, self.board)
        families = list(diagnostic_families(self.board, proposal, self.endings, self.exact, draws=16))
        error = law_diagnostics(self.board, proposal, self.endings, self.exact, {}, EXACT, families, draws=16)
        self.assertEqual((error["e"], error["w"], error["d"], error["m"]), (0, 0, 0, 0))
        noisy = PotentialSpec("all-flips", q=1)
        error = law_diagnostics(self.board, proposal, self.endings, self.exact, {}, noisy, families, draws=16)
        self.assertEqual((error["e"], error["w"], error["d"], error["m"]), (1, 1, None, 1))
        self.assertFalse(error["dead_root"])
        self.assertEqual(support_ceiling(self.board, self.exact, self.routes, 1.0), 0)
        self.assertEqual(support_ceiling(self.board, self.exact, self.routes, 0), len(self.routes))

    @torch.inference_mode()
    def test_law_diagnostics_are_json_and_weights_only_compatible(self):
        proposal = Proposal(self.model, self.board)
        families = list(diagnostic_families(self.board, proposal, self.endings, self.exact, draws=8))
        zero = Mock()
        zero.bind.return_value = lambda states: [0.0] * len(states)
        for spec, dead_root in ((EXACT, False), (zero, True)):
            diagnostics = law_diagnostics(self.board, proposal, self.endings, self.exact, {}, spec, families, draws=8)
            self.assertIs(diagnostics["dead_root"], dead_root)
            self.assertEqual(json.loads(json.dumps(diagnostics, allow_nan=False)), diagnostics)
            checkpoint = dict(weights=self.model.state_dict(), value_labels={16: {"value_split": [diagnostics]}})
            buffer = BytesIO()
            torch.save(checkpoint, buffer)
            buffer.seek(0)
            loaded = torch.load(buffer, weights_only=True)
            self.assertEqual(loaded["value_labels"], checkpoint["value_labels"])
            torch.testing.assert_close(loaded["weights"], checkpoint["weights"])

    def test_prereg_uses_ratio_of_pooled_board_totals_and_holm(self):
        result = ratio_interval(np.array([2, 0]), np.array([10, 30]), np.array([[0, 0], [1, 1], [0, 1]]))
        self.assertEqual(result["estimate"], 0.05)
        self.assertAlmostEqual(result["p"], 1 / 3)
        adjusted = holm({"smc4": 0.01, "vgb": 0.04, "vgb_momentum": 0.03})
        self.assertEqual(adjusted, {"smc4": 0.03, "vgb_momentum": 0.06, "vgb": 0.06})
        with self.assertRaisesRegex(ValueError, "zero denominator"):
            ratio_interval(np.array([1, 0]), np.array([0, 0]), np.array([[0, 1]]))
        with self.assertRaisesRegex(ValueError, "zero denominator"):
            ratio_interval(np.array([1, 0]), np.array([5, 0]), np.array([[1, 1]]))

    def test_prereg_rejects_a_runtime_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, "evaluation manifest code hash"):
            preregistered_results(dict(code_hash="outdated"), {}, {})

    def test_h1_uses_only_the_tuned_test_arms(self):
        board = Mock()
        board.interval.return_value = dict(upper95=0.01)
        result = hypothesis_h1(board, "smc16")
        self.assertTrue(result["supported"])
        self.assertEqual(set(result["by_side"]), {"10", "15"})
        self.assertEqual(set(result["by_side"]["10"]["128"]), {"smc16", "vgb", "vgb_momentum"})

    def test_tuning_config_prefers_equivalence_then_falls_back_to_closest(self):
        scores = dict(best=0.10, eligible=0.05, closest=0.01)
        exact = dict(best=dict(estimate=0.04, admissible=False), eligible=dict(estimate=-0.01, admissible=True),
                     closest=dict(estimate=0.005, admissible=False))
        self.assertEqual(choose_config(list(scores), scores, exact), ("eligible", False))
        exact["eligible"]["admissible"] = False
        self.assertEqual(choose_config(list(scores), scores, exact), ("closest", True))

    def test_learned_gate_allows_overlapping_learned_intervals(self):
        errors = {"lookahead-4": 0.1, "small": 0.3, "large": 0.4, "const": 0.8}
        intervals = {"lookahead-4": (0, 0.2), "small": (0.25, 0.45), "large": (0.3, 0.5), "const": (0.7, 0.9)}
        specs = [dict(name="small", samples=16), dict(name="large", samples=32)]
        result = learned_gate({name: {"e": e} for name, e in errors.items()}, intervals, specs)
        self.assertTrue(result["supported"])
        self.assertEqual(result["between"], ["small", "large"])

    def test_freeze_rejects_empty_m(self):
        names = ("lookahead-4", "const")
        specs = [dict(name=name, samples=0, q=0, beta=1) for name in names]
        error = dict(e=0, w=0, d=0, m=0, epsilon=0, epsilon_mis=0, sibling_auc=1, dead_root=False)
        unit = dict(board="board", side=10, diagnostics={name: error for name in names})
        with self.assertRaisesRegex(ValueError, "M is empty"):
            freeze_tuning(dict(mode="full", potentials=specs), {}, [], [unit], {})

    def test_h2_requires_replication_and_all_checkpoint_signs(self):
        board = Mock(checkpoints=[461, 462, 463])
        board.has_potential.return_value = True
        board.interval.side_effect = [dict(estimate=0.05, lower95=0.01), dict(estimate=0.03, lower95=0.02)]
        board.gain.side_effect = [(np.array([1]), np.array([10])), (np.array([2]), np.array([10])),
                                  (np.array([0]), np.array([10]))]
        result = hypothesis_h2(board, "smc4", ["lookahead-2"])
        self.assertTrue(result["primary_pass"])
        self.assertTrue(result["replication_pass"])
        self.assertFalse(result["supported"])
        self.assertEqual(result["checkpoint_signs"], {"461": 1, "462": 1, "463": 0})

    def test_value_training_expands_every_prefix_with_equal_rollout_weight(self):
        route = (1, 3, EOS, PAD, PAD)
        board = board_tensors([self.board], "cpu")
        padded_route = (*route, *([PAD] * (MODEL_HORIZON - len(route))))
        data = (torch.tensor([0]), torch.tensor([padded_route]), torch.tensor([True]))
        _, states, _, _, _, _, labels, weights = prefix_batch(board, data, torch.tensor([0]), "cpu")
        self.assertEqual(states[:, :5].tolist(), [[MASK] * 5, [MASK, MASK, EOS, PAD, PAD],
                                                 [1, MASK, EOS, PAD, PAD], list(route)])
        self.assertEqual(labels.tolist(), [1] * 4)
        self.assertEqual(weights.tolist(), [0.25] * 4)

    def test_spatial_planes_replay_maze_moves(self):
        maze = Maze(("S#.", "...", "..G"))
        board = Board(maze, 7, 1)
        cases = [((), 7), ((1, 3), 2), ((1, 0), 2), ((3,), 3), ((0,), 3),
                 ((1, 3, 1, 3), 0), ((1, 3, 1, 3), 1), ((1, 3, 1, 3, 0), 0), ((1, 3), 0)]
        states, expected = [], []
        walls = torch.tensor(board.features()).reshape(MODEL_SIDE, MODEL_SIDE).float()
        for actions, left in cases:
            state = (*actions, *((MASK,) * left))
            if len(state) < board.horizon:
                state += (EOS,) + (PAD,) * (board.horizon - len(state) - 1)
            states.append(state)
            current, alive = maze.start, True
            planes = torch.zeros((6, MODEL_SIDE, MODEL_SIDE), dtype=torch.float32)
            planes[0] = walls
            planes[2][current] = float(True)
            for action in actions:
                dest = maze.moves[current][action] if current != maze.goal else None
                if dest is None:
                    alive = False
                    break
                current = dest
                planes[2][current] = float(True)
            planes[1][current] = float(True)
            planes[3][maze.goal] = float(True)
            planes[4].fill_(float(left) / MODEL_HORIZON)
            planes[5].fill_(float(alive and ((current == maze.goal) == (left == 0))))
            expected.append(planes)
        count = len(states)
        got = spatial_planes(walls.expand(count, -1, -1), torch.tensor(states),
                             torch.tensor([maze.start] * count), torch.tensor([maze.goal] * count))
        torch.testing.assert_close(got, torch.stack(expected), rtol=0, atol=1e-7)

    def test_side_15_generates_128_eval_boards(self):
        boards = make_boards(15, 128, "eval", BOARD_SEED)
        self.assertEqual(len(boards), 128)
        self.assertEqual(len({tuple(board.maze.rows) for board in boards}), 128)
        self.assertTrue(all(board.side == 15 and MIN_ROUTES <= board.n_valid <= ENUM_LIMIT for board in boards))

    def test_isotonic_threshold_merges_violations(self):
        x = np.array([0.0, 0.2, 0.4, 0.6])
        y = np.array([0.0, 0.08, 0.02, 0.10])
        self.assertAlmostEqual(isotonic_crossing(x, y, 0.05), 0.2)
        self.assertIsNone(isotonic_crossing(x, y, 0.2))

    def test_eval_requires_frozen_tuning(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "run --tune"):
                cli.frozen_tuning(Path(tmp), dict(preparation_key="pilot"))


if __name__ == "__main__":
    unittest.main()
