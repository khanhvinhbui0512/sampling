import importlib
import math
import sys
import unittest
from unittest.mock import patch

import torch

from src.algorithms.config import smc_config
from src.algorithms.smc import resampling_indices, sample_smc
from src.qm9.compare_results import prefix_metrics


class Harness:
    mask_id = 0
    device = torch.device("cpu")

    def __init__(self):
        self.rows = 0

    def denoise_logits(self, state, time=None):
        self.rows += len(state)
        return torch.tensor([-math.inf, math.log(0.75), math.log(0.25)]).expand(*state.shape, 3)

    def decode_state(self, state):
        return "".join("_AB"[int(token)] for token in state)


class Task:
    @staticmethod
    def initial_state(example, harness):
        return example.get("state", [0])

    @staticmethod
    def default_length(example):
        return len(example.get("state", [0]))

    @staticmethod
    def make_prompt(example):
        return ""

    @staticmethod
    def smc_context_key(example, harness):
        return example.get("prefer_B", True)

    @staticmethod
    def reward(example, output):
        preferred = "B" if example.get("prefer_B", True) else "A"
        return 4.0 if output.endswith(preferred) else 1.0


class Verifier:
    def __init__(self):
        self.rows = 0

    def values(self, examples, states, harness):
        self.rows += len(states)
        return [1.0] * len(states)


def settings(**options):
    return smc_config(
        {"generation": {"steps": 4, "batch_size": 4096}, "algorithms": {"SMC": options}}
    )


class SMCTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        torch.set_num_threads(2)

    def test_resampling_preserves_normalized_weights(self):
        weights = torch.tensor([0.1, 0.2, 0.7], dtype=torch.float64)
        for scheme in ("systematic", "multinomial"):
            counts = torch.zeros(3)
            for _ in range(1000):
                selected = resampling_indices(weights.log(), scheme)
                counts += torch.bincount(selected, minlength=3)
            torch.testing.assert_close(counts / counts.sum(), weights.float(), atol=0.025, rtol=0)

    def test_one_step_terminal_weighting_matches_analytic_target(self):
        # Base P(B)=1/4 and rewards tau(A)=1,tau(B)=4 imply tilted P(B)=4/7.
        harness, verifier = Harness(), Verifier()
        count = 4096
        rows = sample_smc(
            harness,
            Task,
            [{}] * count,
            verifier,
            settings(num_particles=count, steps=1, terminal_resample=True),
        )
        fraction = sum(row["output"] == "B" for row in rows) / count
        self.assertAlmostEqual(fraction, 4 / 7, delta=0.04)
        self.assertEqual(sum(row["stats"]["nfe"] for row in rows), harness.rows)
        self.assertEqual(sum(row["stats"]["verifier_nfe"] for row in rows), verifier.rows)

    def test_contexts_are_isolated_and_output_order_is_preserved(self):
        examples = [{"prefer_B": value} for _ in range(512) for value in (True, False)]
        rows = sample_smc(
            Harness(),
            Task,
            examples,
            Verifier(),
            settings(num_particles=512, steps=1, terminal_resample=True),
        )
        positive = sum(row["output"] == "B" for row in rows[::2]) / 512
        negative = sum(row["output"] == "B" for row in rows[1::2]) / 512
        self.assertAlmostEqual(positive, 4 / 7, delta=0.08)
        self.assertAlmostEqual(negative, 1 / 13, delta=0.05)
        self.assertEqual(rows[0]["stats"]["smc_group"], 0)
        self.assertEqual(rows[1]["stats"]["smc_group"], 1)

    def test_shared_population_is_fully_charged_before_any_output(self):
        rows = sample_smc(Harness(), Task, [{}] * 8, Verifier(), settings(steps=1))
        costs = [row["stats"]["nfe"] for row in rows]
        self.assertEqual(costs, [8, 0, 0, 0, 0, 0, 0, 0])
        records = [(cost, True, row["output"]) for cost, row in zip(costs, rows)]
        self.assertEqual(prefix_metrics(records, 7)["num_samples"], 0)
        self.assertEqual(prefix_metrics(records, 8)["num_samples"], 8)

    def test_partial_population_and_locked_positions(self):
        examples = [{"state": [1, 0]}] * 10
        rows = sample_smc(Harness(), Task, examples, Verifier(), settings())
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(row["state"][0] == 1 for row in rows))
        self.assertEqual([rows[index]["stats"]["smc_particles"] for index in (0, 8)], [8, 2])
        self.assertEqual(sum(row["stats"]["nfe"] > 0 for row in rows), 2)

    def test_weighted_one_charges_a_whole_population_to_each_example(self):
        harness, verifier = Harness(), Verifier()
        examples = [{"state": [token, 0]} for token in (1, 2, 1)]

        def half_a_half_b(probs):
            tokens = probs.argmax(-1)
            tokens[:, -1] = 1 + (torch.arange(len(tokens)) % 16 >= 8).long()
            return tokens

        def choose_last(weights, count):
            self.assertEqual(count, 1)
            # Eight A particles have reward 1 and eight B particles have reward 4.
            torch.testing.assert_close(weights, weights.new_tensor([1/40]*8 + [4/40]*8))
            return torch.tensor([len(weights) - 1])

        with patch("src.algorithms.smc.torch.multinomial", side_effect=choose_last) as draw:
            with patch("src.algorithms.smc._draw", side_effect=half_a_half_b):
                rows = sample_smc(harness, Task, examples, verifier,
                                  settings(steps=1, num_particles=16, batch_size=32,
                                           output_mode="weighted_one"))
        self.assertEqual(draw.call_count, len(examples))
        self.assertEqual([row["state"][0] for row in rows], [1, 2, 1])
        self.assertTrue(all(row["state"][-1] == 2 for row in rows))
        self.assertEqual([row["stats"]["smc_group"] for row in rows], [0, 1, 2])
        for row in rows:
            self.assertEqual(row["stats"]["smc_particles"], 16)
            self.assertEqual(row["stats"]["nfe"], 16)
            self.assertEqual(row["stats"]["verifier_nfe"], 16)
        self.assertEqual(harness.rows, 48)
        self.assertEqual(verifier.rows, 48)

    def test_different_lengths_keep_unique_group_ids(self):
        examples = [{"state": [0]}, {"state": [0, 0]}, {"state": [1]}]
        rows = sample_smc(Harness(), Task, examples, Verifier(), settings())
        self.assertEqual([row["stats"]["smc_group"] for row in rows], [0, 1, 2])
        self.assertEqual([len(row["state"]) for row in rows], [1, 2, 1])

    def test_unfinished_states_are_censored_and_all_work_is_charged(self):
        harness, verifier = Harness(), Verifier()
        with patch(
            "src.algorithms.smc._draw",
            side_effect=lambda probs: torch.zeros(probs.shape[:-1], dtype=torch.long),
        ):
            rows = sample_smc(harness, Task, [{}] * 4, verifier, settings(num_particles=4, steps=3))
        self.assertTrue(
            all(row["output"] == "" and row["stats"]["budget_exhausted"] for row in rows)
        )
        self.assertEqual(harness.rows, 12)
        self.assertEqual(
            verifier.rows, 12
        )  # Initial + two partial-state rounds; no final learned value.
        self.assertEqual(sum(row["stats"]["nfe"] for row in rows), 12)
        self.assertEqual(sum(row["stats"]["verifier_nfe"] for row in rows), 12)

    def test_invalid_values_fail_instead_of_becoming_sampling_weights(self):
        verifier = Verifier()
        verifier.values = lambda examples, states, harness: [math.nan] * len(states)
        with self.assertRaisesRegex(ValueError, "finite"):
            sample_smc(Harness(), Task, [{}] * 8, verifier, settings())

    def test_missing_context_declaration_is_rejected(self):
        class UnknownTask(Task):
            smc_context_key = None

        with self.assertRaisesRegex(ValueError, "context"):
            sample_smc(Harness(), UnknownTask, [{}], Verifier(), settings())

    def test_empty_inputs_and_missing_verifier(self):
        self.assertEqual(sample_smc(Harness(), Task, [], Verifier(), settings()), [])
        with self.assertRaisesRegex(ValueError, "verifier"):
            sample_smc(Harness(), Task, [{}], None, settings())

    def test_invalid_configuration_is_rejected(self):
        for options in (
            {"num_particles": 0},
            {"steps": False},
            {"ess_threshold": 1.1},
            {"value_floor": 0},
            {"temperature": math.nan},
            {"resampling": "bad"},
            {"output_mode": "bad"},
            {"terminal_resample": "false"},
            {"batch_size": 2},
            {"N": 16},
        ):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                settings(**options)

    def test_same_seed_repeats_the_population(self):
        kwargs = settings(terminal_resample=True)
        first = sample_smc(Harness(), Task, [{}] * 16, Verifier(), kwargs)
        torch.manual_seed(73)
        second = sample_smc(Harness(), Task, [{}] * 16, Verifier(), kwargs)
        self.assertEqual(first, second)

    def test_intermediate_ess_resampling_clones_ancestry_and_bills_discarded_work(self):
        class SelectiveVerifier(Verifier):
            def values(self, examples, states, harness):
                self.rows += len(states)
                return [1e6 if 2 in state else 1.0 for state in states]

        harness, verifier = Harness(), SelectiveVerifier()
        count = 128
        rows = sample_smc(
            harness,
            Task,
            [{"state": [0, 0, 0, 0]}] * count,
            verifier,
            settings(num_particles=count, steps=8, ess_threshold=0.9),
        )
        self.assertGreater(sum(row["stats"]["smc_resampling_events"] for row in rows), 0)
        self.assertLess(len({row["stats"]["smc_ancestor"] for row in rows}), count)
        self.assertEqual(sum(row["stats"]["nfe"] for row in rows), harness.rows)
        self.assertEqual(sum(row["stats"]["verifier_nfe"] for row in rows), verifier.rows)

    def test_runner_uses_the_existing_jsonl_row_schema(self):
        from src.qm9 import utils

        with patch.dict(sys.modules, {"utils": utils}):
            inference = importlib.import_module("src.qm9.inference")
        rows = inference.run_smc(
            Task, Harness(), Verifier(), [{}] * 8, {"generation": {"steps": 1}}, rank=1
        )
        self.assertEqual(len(rows), 8)
        self.assertTrue(
            all({"output", "sample", "result", "stats", "state_ids"} <= set(row) for row in rows)
        )


if __name__ == "__main__":
    unittest.main()
