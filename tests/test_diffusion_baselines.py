import importlib
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.algorithms.config import apply_budget_overrides, diffusion_baseline_config
from src.algorithms.diffusion_baselines import (
    remdm_posterior, remdm_sigma, sample_remdm, sample_remdm_loop, sample_two_temperatures,
    tct_positions, tlc_positions,
)


class ToyHarness:
    mask_id = 0
    device = torch.device("cpu")

    def __init__(self):
        self.evaluations = 0

    def denoise_logits(self, states, time=None):
        self.evaluations += len(states)
        return torch.tensor([-math.inf, math.log(0.7), math.log(0.3)]).expand(*states.shape, 3)

    def decode_state(self, state):
        return "".join("_AB"[int(token)] for token in state)


class ToyTask:
    @staticmethod
    def default_length(example):
        return len(example.get("initial_state", [0] * 4))

    @staticmethod
    def initial_state(example, harness):
        return example.get("initial_state", [0] * 4)

    @staticmethod
    def make_prompt(example):
        return ""

    @staticmethod
    def reward(example, output):
        return float(output.count("B"))


def config(method, **options):
    return diffusion_baseline_config({"generation": {"steps": 4},
                                      "algorithms": {method: options}}, method)


class PosteriorTests(unittest.TestCase):
    def test_remdm_preserves_the_analytic_marginal(self):
        # Enumerate z_t = mask/A/B. Marginalizing the conditional must give alpha_s.
        state = torch.tensor([[0], [1], [2]])
        clean = torch.tensor([[[0.0, 0.25, 0.75]]], dtype=torch.float64).expand(3, -1, -1)
        for eta in (0.0, 0.3, 1.0):
            posterior = remdm_posterior(clean, state, 0, 0.4, 0.7, remdm_sigma(0.4, 0.7, eta))
            prior = torch.tensor([0.6, 0.4 * 0.25, 0.4 * 0.75], dtype=torch.float64)
            marginal = (prior[:, None] * posterior[:, 0]).sum(0)
            expected = torch.tensor([0.3, 0.7 * 0.25, 0.7 * 0.75], dtype=torch.float64)
            torch.testing.assert_close(marginal, expected)
            torch.testing.assert_close(posterior.sum(-1), torch.ones((3, 1), dtype=torch.float64))
            self.assertTrue((posterior >= 0).all())

    def test_zero_remasking_matches_absorbing_mdlm(self):
        from src.qm9.harness import absorbing_posterior

        clean = torch.tensor([[[0.0, 0.4, 0.6], [0.0, 0.8, 0.2]]], dtype=torch.float64)
        state = torch.tensor([[0, 1]])
        expected = absorbing_posterior(clean, state, 0, torch.tensor([[[0.6]]]), torch.tensor([[[0.3]]]))
        actual = remdm_posterior(clean, state, 0, 0.4, 0.7, 0.0)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)

    def test_sigma_bounds_and_endpoints(self):
        for at, ass in ((0.0, 0.1), (0.4, 0.7), (0.9, 1.0)):
            bound = min(1, (1 - ass) / at) if at else 1
            for schedule in ("cap", "rescale"):
                for eta in (0, 0.1, 1):
                    value = remdm_sigma(at, ass, eta, schedule)
                    self.assertGreaterEqual(value, 0)
                    self.assertLessEqual(value, bound)
        self.assertEqual(remdm_sigma(0.9, 1.0, 1), 0)
        with self.assertRaises(ValueError):
            remdm_sigma(0.7, 0.4, 0.1)


class PositionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def test_tlc_greedy_limit_and_frozen_positions(self):
        confidence = torch.tensor([[0.2, 0.7, 0.1], [0.9, 0.1, 0.5]])
        masked = torch.tensor([[True, True, True], [False, True, True]])
        selected = tlc_positions(confidence, masked, torch.tensor([1, 2]), 0)
        self.assertEqual(selected.tolist(), [[False, True, False], [False, True, True]])

    def test_tlc_samples_the_confidence_distribution(self):
        n = 16000
        confidence = torch.tensor([[0.1, 0.3, 0.6]]).expand(n, -1)
        selected = tlc_positions(confidence, torch.ones((n, 3), dtype=torch.bool), torch.ones(n, dtype=torch.long), 1)
        frequency = selected.double().mean(0)
        torch.testing.assert_close(frequency, torch.tensor([0.1, 0.3, 0.6], dtype=torch.float64), atol=0.02, rtol=0)
        self.assertTrue((selected.sum(-1) == 1).all())

    def test_tct_fallback_applies_per_row(self):
        confidence = torch.tensor([[0.1, 0.8, 0.2], [0.9, 0.3, 0.7], [0.5, 0.5, 0.5]])
        masked = torch.tensor([[True, True, True], [False, True, True], [False, False, False]])
        selected = tct_positions(confidence, masked, 1.0, 0.0)
        self.assertEqual(selected.tolist(), [[False, True, False], [False, False, True], [False, False, False]])

    def test_tct_uses_bernoulli_inclusion(self):
        n = 16000
        confidence = torch.full((n, 2), 0.6, dtype=torch.float64)
        selected = tct_positions(confidence, torch.ones((n, 2), dtype=torch.bool), 0.6, 0.1)
        # Equal confidence gives p=.5; argmax fallback affects column 0 only.
        self.assertAlmostEqual(float(selected[:, 1].double().mean()), 0.5, delta=0.02)
        self.assertTrue(selected.any(-1).all())


class SamplingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_remdm_really_remasks_and_preserves_fixed_tokens(self):
        harness = ToyHarness()
        examples = [{"initial_state": [1, 0, 0, 0]} for _ in range(64)]
        samples = sample_remdm(harness, ToyTask, examples, config("ReMDM", steps=12, eta=1.0))
        self.assertGreater(sum(s["stats"]["remasked_tokens"] for s in samples), 0)
        self.assertTrue(all(s["state"][0] == 1 and 0 not in s["state"] for s in samples))
        self.assertEqual(sum(s["stats"]["nfe"] for s in samples), harness.evaluations)
        self.assertTrue(all(s["stats"]["nfe"] == 12 for s in samples))

    def test_remdm_confidence_and_switch_are_supported(self):
        for options in ({"confidence": True}, {"schedule": "cap"}, {"switch_time": 0}):
            with self.subTest(options=options):
                samples = sample_remdm(ToyHarness(), ToyTask, [{}] * 12, config("ReMDM", **options))
                self.assertTrue(all(0 not in sample["state"] for sample in samples))
                if options.get("switch_time") == 0:
                    self.assertTrue(all(sample["stats"]["remasked_tokens"] == 0 for sample in samples))

    def test_paper_remdm_loop_matches_published_step_counts(self):
        for remask_count in (1, 4):
            harness = ToyHarness()
            sample = sample_remdm_loop(
                harness, ToyTask, [{"initial_state": [0] * 32}],
                {"initial_tokens": 28, "loop_steps": 32, "remask_count": remask_count,
                 "temperature": 0},
            )[0]
            self.assertNotIn(0, sample["state"])
            self.assertEqual(sample["stats"]["nfe"], 64)
            self.assertEqual(sample["stats"]["remasked_tokens"], 32 * remask_count)
            self.assertEqual(harness.evaluations, 64)

    def test_tlc_handles_nondivisible_and_large_step_budgets(self):
        for length, steps, expected_nfe in ((7, 3, 3), (4, 16, 4)):
            harness = ToyHarness()
            samples = sample_two_temperatures(harness, ToyTask, [{"initial_state": [0] * length}], config("Two-Temperatures", steps=steps))
            self.assertNotIn(0, samples[0]["state"])
            self.assertEqual(samples[0]["stats"]["nfe"], expected_nfe)
            self.assertEqual(harness.evaluations, expected_nfe)

    def test_tct_stops_completed_rows_and_counts_forward_passes(self):
        harness = ToyHarness()
        samples = sample_two_temperatures(harness, ToyTask, [{}] * 16, config("Two-Temperatures", mode="tct"))
        self.assertTrue(all(0 not in sample["state"] for sample in samples))
        self.assertEqual(harness.evaluations, sum(s["stats"]["nfe"] for s in samples))
        self.assertTrue(all(1 <= s["stats"]["nfe"] <= 4 for s in samples))

    def test_budget_failure_never_emits_a_cleaned_partial_smiles(self):
        sample = sample_two_temperatures(ToyHarness(), ToyTask, [{}], config("Two-Temperatures", mode="tct", steps=1, threshold=1, position_temperature=0))[0]
        self.assertEqual(sample["output"], "")
        self.assertTrue(sample["stats"]["budget_exhausted"])
        self.assertIn(0, sample["state"])
        self.assertEqual(sample["stats"]["nfe"], 1)

    def test_precompleted_rows_use_no_model_evaluations(self):
        for method, sampler in (("ReMDM", sample_remdm), ("Two-Temperatures", sample_two_temperatures)):
            harness = ToyHarness()
            samples = sampler(harness, ToyTask, [{"initial_state": [1, 2, 1, 2]}], config(method))
            self.assertEqual(harness.evaluations, 0)
            self.assertEqual(samples[0]["stats"]["nfe"], 0)
            self.assertEqual(sampler(harness, ToyTask, [], config(method)), [])

    def test_confidence_uses_untempered_token_probabilities(self):
        from src.algorithms import diffusion_baselines as module
        observed = []
        original = module.tlc_positions
        def observe(confidence, *args):
            observed.append(confidence.clone())
            return original(confidence, *args)
        for temperature in (0.2, 2.0):
            with patch.object(module, "_draw", side_effect=lambda p: torch.ones(p.shape[:-1], dtype=torch.long)), patch.object(module, "tlc_positions", side_effect=observe):
                sample_two_temperatures(ToyHarness(), ToyTask, [{}], config("Two-Temperatures", steps=1, token_temperature=temperature))
        torch.testing.assert_close(observed[0], observed[1])
        torch.testing.assert_close(observed[0], torch.full_like(observed[0], 0.7))


class IntegrationTests(unittest.TestCase):
    def test_config_validation_and_candidate_override(self):
        cfg = {"algorithms": {}}
        apply_budget_overrides(cfg, "ReMDM", n=3)
        self.assertEqual(diffusion_baseline_config(cfg, "ReMDM")["N"], 3)
        for method, options in (("ReMDM", {"eta": 1.1}), ("ReMDM", {"schedule": "bad"}),
                                ("Two-Temperatures", {"mode": "bad"}), ("ReMDM", {"N": 0}),
                                ("Two-Temperatures", {"token_temperature": math.nan}),
                                ("Two-Temperatures", {"unknown": 1})):
            with self.subTest(method=method, options=options), self.assertRaises(ValueError):
                config(method, **options)

    def test_best_of_n_selects_reward_and_charges_all_candidates(self):
        from src.qm9 import utils
        with patch.dict(sys.modules, {"utils": utils}):
            inference = importlib.import_module("src.qm9.inference")
        states = iter([[1, 1], [2, 2], [1, 2]] * 2)
        def proposals(harness, task, examples, cfg):
            result = []
            for _ in examples:
                state = next(states)
                result.append({"output": harness.decode_state(state), "state": state,
                               "stats": {"nfe": 2, "forward": 2, "steps": 2}})
            return result
        cfg = {"generation": {"batch_size": 2}, "algorithms": {"ReMDM": {"N": 3}}}
        with patch.object(inference, "sample_remdm", side_effect=proposals):
            rows = inference.run_diffusion_baseline(ToyTask, ToyHarness(), [{}, {}], cfg, "ReMDM", rank=1)
        self.assertEqual([row["output"] for row in rows], ["BB", "BB"])
        self.assertTrue(all(row["stats"]["nfe"] == 6 for row in rows))
        self.assertTrue(all(row["stats"]["sampler_candidates"] == 3 for row in rows))


if __name__ == "__main__":
    unittest.main()
