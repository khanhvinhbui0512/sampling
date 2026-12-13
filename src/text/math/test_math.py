"""CPU tests. The mock denoiser satisfies the same interface as LLaDA."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import grading
from .backbone import MathHarness
from .compute import total_cost
from .data import stratified
from .decoder import BASELINES, MC_DRAWS, block_schedule, decode, mc_value
from .diagnostics import auc, calibration, cost_frontier, pass_at_k, spearman
from .features import problem_split, select_states
from .run import train_cases
from .verifier import MathValue, ValueHead, fit_head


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

    def test_ece_by_mask_ratio(self):
        rows = [dict(mask_ratio=0.25, v_hat=0.25, correct=False),
                dict(mask_ratio=0.5, v_hat=0.875, correct=True)]
        overall, quarter, half = calibration(rows, ("correct",))
        self.assertEqual(overall["auc"], 1)
        self.assertEqual(quarter["ece"], 0.25)
        self.assertEqual(half["ece"], 0.125)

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
    def __call__(self, inputs, output_hidden_states=False):
        logits = torch.zeros((*inputs.shape, 5))
        logits[..., 1] = 5
        logits[..., 2] = -50
        hidden = (torch.stack([inputs.float(), inputs.eq(4).float()], dim=-1),)
        return SimpleNamespace(logits=logits, hidden_states=hidden if output_hidden_states else None)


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

    def test_baselines_and_guided_ledgers(self):
        self.assertEqual(block_schedule([0, 4, 4], 5), [0, 2, 3])
        for arm in (*BASELINES, "bon", "vgb", "vgb_momentum"):
            with self.subTest(arm=arm):
                harness = self.harness(16)
                value = MathValue(ValueHead(2).eval())
                state, stats = decode(harness, {"answer": "1"}, arm, 16, 2, search_cap=4,
                                      verifier=value, block_size=4)
                self.assertNotIn(4, state)
                self.assertEqual(stats["model_nfe"], stats["search_nfe"] + stats["completion_nfe"])
                self.assertEqual(stats["model_nfe"], 16)
                if arm.startswith("vgb"):
                    self.assertEqual(stats["search_nfe"], 4)
                    self.assertEqual(harness.reward_cost.reused_rows, 4)
                    self.assertGreater(harness.reward_cost.extra_rows, 0)
                elif arm == "bon":
                    self.assertEqual(harness.reward_cost.extra_rows, 4)
                    self.assertEqual(harness.reward_cost.calls, 1)
                else:
                    self.assertEqual(harness.reward_cost.calls, 0)

    def test_reuse_agrees_with_independent_forward_and_is_charged_once(self):
        harness = self.harness(3)
        state = [1, 4, 2, 1]
        value = MathValue(ValueHead(2).eval())
        extra, = value.values([{}], [state], harness)
        self.assertEqual(harness.nfe, 0)
        harness.reuse_features = True
        harness.denoise_logits(torch.tensor([state]))
        reused, = value.values([{}], [state], harness)
        self.assertAlmostEqual(extra, reused)
        self.assertEqual(harness.nfe, 1)
        report = harness.reward_cost.report(dict(seconds_per_nfe=0.1, shared_seconds_per_row=0.02))
        self.assertEqual(report["rm_extra_forward_rows"], 1)
        self.assertEqual(report["rm_reused_forward_rows"], 1)
        self.assertEqual(len(report["rm_call_log"]), 2)
        self.assertAlmostEqual(report["rm_nfe_equivalents"], (report["rm_call_wall_seconds"] + 0.02) / 0.1)
        self.assertEqual(total_cost(10, 2, 30, 5), 18)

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

    def test_oracle_cost_adds_mc_rows_to_the_walk_and_completion(self):
        for arm in ("vgb_oracle", "vgb_short"):
            with self.subTest(arm=arm):
                harness = self.harness(32)
                state, stats = decode(harness, {"answer": "1"}, arm, 32, 2, search_cap=8,
                                      verifier=MathValue(ValueHead(2).eval()), block_size=4,
                                      mc_steps=2, oracle_walks=2)
                self.assertNotIn(4, state)
                self.assertEqual(stats["walk_nfe"], 2)
                self.assertEqual(stats["model_nfe"], 32 + stats["oracle_nfe"])
                self.assertEqual(stats["search_nfe"], 2 + stats["oracle_nfe"])
                if arm == "vgb_oracle":
                    self.assertGreater(stats["oracle_nfe"], 0)
                    self.assertEqual(harness.reward_cost.calls, 0)
                else:
                    self.assertEqual(stats["oracle_nfe"], 0)


class ValueTests(unittest.TestCase):
    def test_training_cohort_drops_normalized_problem_overlap(self):
        examples = [dict(id=str(i), problem=text, subject="algebra", level=1, reference_available=True)
                    for i, text in enumerate(("same as test", "other question", "other  question"))]
        selected = train_cases(examples, [{"problem": "same\nas test"}], 1, 3)
        self.assertEqual([row["id"] for row in selected], ["1"])

    def test_head_learns_synthetic_features(self):
        x = torch.tensor([[-2, -1, 2, 1], [2, 1, -2, -1]], dtype=torch.float16).repeat(8, 1)
        y = torch.tensor([0.0, 1.0]).repeat(8)
        head, history = fit_head(x, y, x, y, "cpu", epochs=8, batch_size=8, lr=0.02, seed=8, width=8)
        predictions = MathValue(head).predict(x)
        self.assertGreater(predictions[1], predictions[0])
        self.assertLess(history[-1]["val_bce"], history[0]["val_bce"])
        self.assertTrue(all(0 <= p <= 1 for p in predictions))

    def test_data_scale_nesting_and_problem_split(self):
        rows = [dict(id=f"p{i}", draw=draw, states=[[i, j] for j in range(3)], correct=i % 2,
                     rollout_seconds=1, model_nfe=32, prompt_ids_sha256=str(i))
                for i in range(100) for draw in range(3)]
        selected = select_states(rows, 8, [20, 60], 10)
        small = select_states(list(reversed(rows)), 8, [20], 10)
        memberships = {split: set() for split in ("train", "val", "test")}
        for problem, states in selected.items():
            split = problem_split(problem, 8)
            self.assertEqual({state["split"] for state in states}, {split})
            self.assertTrue(all(row["id"] == problem for row in states))
            memberships[split].add(problem)
            self.assertEqual([r for r in states if r["split"] != "train" or r["rank"] < 20],
                             small.get(problem, []))
        self.assertTrue(all(memberships.values()))
        self.assertFalse(memberships["train"] & memberships["val"])
        self.assertFalse(memberships["train"] & memberships["test"])
        self.assertFalse(memberships["val"] & memberships["test"])
        self.assertEqual(sum(len(states) for states in selected.values()), 80)

    def test_equal_caps_charge_training_once(self):
        draws = {"p": [dict(model_nfe=4, rm_nfe_equivalents=1, passed=good) for good in (False, True)]}
        low, one, both = cost_frontier(draws, [6, 7, 12], training_share=2)
        self.assertEqual(low["mean_draws"], 0)
        self.assertEqual(one["pass_at_k"][2]["fraction_with_k_draws"], 0)
        self.assertEqual(both["mean_completed_prefix_cost"], 12)
        self.assertEqual(both["pass_at_k"][2]["pass_at_up_to_k"], 1)
        self.assertEqual(both["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
