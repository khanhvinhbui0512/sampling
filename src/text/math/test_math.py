"""CPU tests. The mock denoiser satisfies the same interface as LLaDA."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import grading
from .data import stratified
from .decoder import BASELINES, MC_DRAWS, MathHarness, block_schedule, decode, mc_value
from .diagnostics import auc, pass_at_k, spearman


class GradingTests(unittest.TestCase):
    def test_last_balanced_box(self):
        text = r"first \boxed{1}, then \boxed {\frac{1}{\sqrt{3}}}, last broken \boxed{2"
        self.assertEqual(grading.last_boxed(text), r"\frac{1}{\sqrt{3}}")
        self.assertEqual(grading.last_boxed(r"\boxed{\{1,2\}}"), r"\{1,2\}")
        self.assertIsNone(grading.last_boxed(r"escaped \\boxed{1}"))
        self.assertIsNone(grading.last_boxed(r"missing \boxed 12"))

    def test_fallback(self):
        with patch.object(grading, "parse", None):
            grading.equivalent.cache_clear()
            self.assertTrue(grading.correct(r"\boxed{2} corrected to \boxed{\tfrac12}", ".50"))
            self.assertTrue(grading.correct(r"\boxed{x = -\dfrac{2}{4}}", "-0.5"))
            self.assertTrue(grading.correct(r"\boxed{45^{\circ}}", "45"))
            self.assertTrue(grading.correct(r"\boxed{5\text{ cm}}", "5"))
            self.assertTrue(grading.correct(r"\boxed{\left(1, 2\right)}", "(1,2)"))
            self.assertTrue(grading.correct(r"\boxed{\sqrt2}", r"\sqrt{2}"))
            self.assertFalse(grading.correct(r"\boxed{\frac{1}{0}}", "1"))
            self.assertFalse(grading.correct(r"\boxed{2} corrected to \boxed{3}", "2"))
            self.assertFalse(grading.correct(r"the answer is 2", "2"))
            self.assertFalse(grading.correct(r"\boxed{}", "2"))
            grading.equivalent.cache_clear()

    def test_optional_symbolic_grader(self):
        with (patch.object(grading, "parse", return_value=["parsed"]) as parse,
              patch.object(grading, "LatexExtractionConfig") as config,
              patch.object(grading, "verify", return_value=True) as verify):
            grading.equivalent.cache_clear()
            self.assertTrue(grading.correct(r"\boxed{\sqrt{8}}", r"2\sqrt{2}"))
            self.assertEqual(parse.call_count, 2)
            config.assert_called()
            verify.assert_called_once_with(["parsed"], ["parsed"])
            grading.equivalent.cache_clear()


class MetricTests(unittest.TestCase):
    def test_pass_at_k(self):
        self.assertEqual(pass_at_k(5, 1, 1), 0.2)
        self.assertAlmostEqual(pass_at_k(4, 2, 2), 5 / 6)
        self.assertEqual(pass_at_k(16, 1, 16), 1)
        self.assertEqual(pass_at_k(16, 0, 16), 0)
        self.assertIsNone(pass_at_k(8, 2, 16))
        with self.assertRaises(ValueError):
            pass_at_k(4, 5, 1)

    def test_rank_metrics(self):
        self.assertEqual(auc([0.2, 0.8], [0, 1]), 1)
        self.assertEqual(auc([0.5, 0.5], [0.125, 0.875]), 0.5)
        self.assertIsNone(auc([0.5], [0]))
        self.assertAlmostEqual(spearman([1, 2, 2, 4], [4, 3, 3, 1]), -1.0)
        self.assertIsNone(spearman([1, 1], [0, 1]))

    def test_stratification_determinism(self):
        rows = [dict(id=str(i), subject=str(i % 2), level=i % 5) for i in range(500)]
        main = stratified(rows, 200, 82)
        self.assertEqual(main, stratified(list(reversed(rows)), 200, 82))
        self.assertNotEqual(main, stratified(rows, 200, 83))
        oracle = stratified(main, 50, 83)
        self.assertEqual(len({row["id"] for row in oracle}), 50)
        self.assertTrue({row["id"] for row in oracle} <= {row["id"] for row in main})
        for subject in ("0", "1"):
            for level in range(5):
                self.assertEqual(sum(row["subject"] == subject and row["level"] == level for row in oracle), 5)


class Tokenizer:
    eos_token_id = 2

    def __len__(self):
        return 5

    def decode(self, tokens, **kwargs):
        return r"\boxed{1}" if tokens else ""


class Model:
    def __call__(self, inputs):
        logits = torch.zeros((*inputs.shape, 5))
        logits[..., 1] = 5
        logits[..., 2] = -50
        return SimpleNamespace(logits=logits)


class Value:
    num_state_evaluations = 0

    def values(self, examples, states, harness):
        self.num_state_evaluations += len(states)
        return [0.5] * len(states)


class NfeTests(unittest.TestCase):
    def harness(self, budget):
        return MathHarness(Model(), Tokenizer(), torch.tensor([[1]]), 4, budget)

    def test_rows_are_charged_and_cap_is_hard(self):
        harness = self.harness(3)
        harness.denoise_logits(torch.tensor([[4, 4], [4, 4]]))
        self.assertEqual(harness.nfe, 2)
        with self.assertRaisesRegex(RuntimeError, "budget exceeded"):
            harness.denoise_logits(torch.tensor([[4, 4], [4, 4]]))
        self.assertEqual(harness.nfe, 2)

    def test_baselines_and_guided_match(self):
        self.assertEqual(block_schedule([0, 4, 4], 5), [0, 2, 3])
        for arm in (*BASELINES, "vgb", "vgb_momentum"):
            with self.subTest(arm=arm):
                harness = self.harness(16)
                state, stats = decode(harness, {"answer": "1"}, arm, 16, 2, search_cap=4,
                                      verifier=Value(), block_size=4)
                self.assertNotIn(4, state)
                self.assertEqual(stats["model_nfe"], stats["search_nfe"] + stats["completion_nfe"])
                self.assertEqual(stats["model_nfe"], 16)
                if arm.startswith("vgb"):
                    self.assertEqual(stats["search_nfe"], 4)
                    self.assertGreater(stats["verifier_nfe"], 0)

    def test_oracle_completions_charge_and_preserve_rng(self):
        harness = self.harness(2 * MC_DRAWS)
        torch.manual_seed(14)
        state_before = torch.random.get_rng_state()
        self.assertEqual(mc_value(harness, [4] * 4, "1", 2, 4), MC_DRAWS)
        self.assertEqual(harness.nfe, 2 * MC_DRAWS)
        self.assertTrue(torch.equal(state_before, torch.random.get_rng_state()))
        self.assertEqual(mc_value(harness, [1] * 4, "1", 2, 4), MC_DRAWS)
        self.assertEqual(harness.nfe, 2 * MC_DRAWS)

    def test_capture_mask_ratios(self):
        harness = self.harness(8)
        harness.capture_masks = {4, 8, 12}
        decode(harness, {"answer": "1"}, "base", 16, 2, block_size=4)
        self.assertFalse(harness.capture_masks)
        self.assertEqual({count: state.count(4) for count, state in harness.snapshots.items()},
                         {4: 4, 8: 8, 12: 12})

    def test_oracle_matches_total_cost(self):
        initial_remasks = None
        for arm in ("vgb_oracle", "vgb_oracle_constant", "vgb_short"):
            with self.subTest(arm=arm):
                harness = self.harness(64)
                state, stats = decode(harness, {"answer": "1"}, arm, 64, 2,
                                      search_cap=40, verifier=Value(), block_size=4)
                self.assertNotIn(4, state)
                self.assertEqual(stats["model_nfe"], 64)
                self.assertEqual(stats["walk_nfe"], 1)
                self.assertEqual(stats["search_nfe"], 1 + stats["oracle_nfe"])
                self.assertEqual(stats["oracle_nfe"], 4 * MC_DRAWS)
                self.assertEqual(stats["draft_nfe"], 24)
                self.assertEqual(stats["tail_nfe"], 7)
                self.assertEqual(stats["verifier_nfe"], 4 if arm == "vgb_short" else 0)
                if initial_remasks is None:
                    initial_remasks = stats["initial_remask_positions"]
                self.assertEqual(len(initial_remasks), 8)
                self.assertEqual(initial_remasks, stats["initial_remask_positions"])


if __name__ == "__main__":
    unittest.main()
