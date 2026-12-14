"""CPU tests. The mock denoiser satisfies the same interface as LLaDA."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import torch

from . import grading
from . import decoder, run
from .backbone import MathHarness
from .compute import total_cost
from .data import eval_cohorts, stratified, write_rows
from .decoder import BASELINES, GUIDE, MC_DRAWS, RATIOS, block_schedule, decode, mc_value
from .diagnostics import auc, calibration, cost_frontier, pass_at_k, pilot_gate, report, selection_curve, spearman
from .features import SCALES, problem_split, select_states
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
            self.assertTrue(grading.correct(r"\boxed{5\text{ cm}^2}", "5"))
            self.assertTrue(grading.correct(r"\boxed{5\text{ cm}^{2}}", "5"))
            self.assertTrue(grading.correct(r"\boxed{50\%}", "0.5"))
            self.assertFalse(grading.correct(r"\boxed{50\%}", "50"))
            self.assertTrue(grading.correct(r"\fbox{\text{(C)}}", "C"))
            self.assertTrue(grading.correct(r"\boxed{\left(1, 2\right)}", "(1,2)"))
            self.assertTrue(grading.correct(r"\boxed{\sqrt2}", r"\sqrt{2}"))
            self.assertFalse(grading.correct(r"\boxed{\frac{1}{0}}", "1"))
            self.assertFalse(grading.correct(r"\boxed{2} corrected to \boxed{3}", "2"))
            self.assertFalse(grading.correct(r"the answer is 2", "2"))
            self.assertFalse(grading.correct(r"\boxed{}", "2"))
            grading.equivalent.cache_clear()

    def test_stops_before_a_second_problem_or_special_token(self):
        first = r"Original reasoning \boxed{1}"
        for stop in ("\n\nProblem: another", "<|eot_id|>", "<|endoftext|>"):
            with self.subTest(stop=stop):
                text = first + stop + r" \boxed{9}"
                self.assertTrue(grading.correct(text, "1"))
                self.assertFalse(grading.correct(text, "9"))
                self.assertEqual(grading.answer_fields(text), dict(answer="1", stopped=True))
                self.assertEqual(grading.reasoning_key(text), "original reasoning")
        self.assertEqual(grading.answer_fields(first), dict(answer="1", stopped=False))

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
        rows = [dict(mask_ratio=0.0, v_hat=0.25, correct=False),
                dict(mask_ratio=0.5, v_hat=0.875, correct=True)]
        overall, final, half = calibration(rows, ("correct",))
        self.assertEqual(overall["auc"], 1)
        self.assertEqual(final["mask_ratio"], 0.0)
        self.assertEqual(final["ece"], 0.25)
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
        cohorts = eval_cohorts(rows, 82)
        self.assertEqual(len(cohorts["pilot10"]), 10)
        self.assertFalse({row["id"] for row in cohorts["pilot10"]} & {row["id"] for row in cohorts["eval200"]})
        self.assertEqual(cohorts["eval200"], main)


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
        self.assertEqual(GUIDE["lambda"], 0.0)
        for arm in (*BASELINES, "vgb", "vgb_momentum", "vgb_const"):
            with self.subTest(arm=arm):
                harness = self.harness(16)
                value = MathValue(ValueHead(2).eval())
                state, stats = decode(harness, {"answer": "1"}, arm, 16, 2, search_cap=4,
                                      verifier=value, block_size=4)
                self.assertNotIn(4, state)
                self.assertEqual(stats["model_nfe"], stats["search_nfe"] + stats["completion_nfe"])
                self.assertEqual(stats["model_nfe"], 16)
                self.assertGreater(stats["denoiser_seconds_per_nfe"], 0)
                if arm.startswith("vgb"):
                    self.assertEqual(stats["search_nfe"], 4)
                    self.assertEqual(stats["p_back"], stats["backtracks"] / 4)
                    self.assertEqual(stats["move_rate"], (stats["backtracks"] + len(stats["reveals"])) / 4)
                    self.assertIsNone(stats["terminal_accept_rate"])
                    children = [entry["scores"] for entry in harness.reward_cost.call_log if entry["children"]]
                    self.assertEqual([len(scores) for scores in children], [2] * 4)
                    self.assertEqual(stats["value_spread"], [max(scores) - min(scores) for scores in children])
                    if arm == "vgb_const":
                        cost = harness.reward_cost.report(dict(seconds_per_nfe=0.1, shared_seconds_per_row=0.02))
                        self.assertEqual(cost["rm_nfe_equivalents"], 0)
                        self.assertEqual(cost["rm_extra_forward_rows"], 0)
                        self.assertEqual(cost["rm_shared_forward_rows"], 0)
                        self.assertEqual(children, [[0.5, 0.5]] * 4)
                    else:
                        self.assertEqual(harness.reward_cost.extra_rows, 8)
                        self.assertGreaterEqual(harness.reward_cost.reused_rows, 1)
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
        self.assertEqual(report["rm_call_log"][0]["scores"], [extra])
        self.assertAlmostEqual(report["rm_nfe_equivalents"], (report["rm_call_wall_seconds"] + 0.02) / 0.1)
        self.assertEqual(total_cost(10, 2, 30, 5), 18)

    def test_oracle_completions_charge_and_preserve_rng(self):
        harness = self.harness(2 * MC_DRAWS)
        torch.manual_seed(14)
        state_before = torch.random.get_rng_state()
        self.assertEqual(mc_value(harness, [4] * 4, "1", 2, 4, 4), MC_DRAWS)
        self.assertEqual(harness.nfe, 2 * MC_DRAWS)
        self.assertTrue(torch.equal(state_before, torch.random.get_rng_state()))
        self.assertEqual(mc_value(harness, [1] * 4, "1", 2, 4, 4), MC_DRAWS)
        self.assertEqual(harness.nfe, 2 * MC_DRAWS)

    def test_capture_mask_ratios(self):
        harness = self.harness(8)
        harness.capture_masks = {4, 8, 12}
        decode(harness, {"answer": "1"}, "base", 16, 2, block_size=4)
        self.assertFalse(harness.capture_masks)
        self.assertEqual({count: state.count(4) for count, state in harness.snapshots.items()},
                         {4: 4, 8: 8, 12: 12})

    def test_label_and_mc_use_identical_fill_policy(self):
        reference = {"answer": "1"}
        for block in (4, 16):
            harness = self.harness(8)
            with patch.object(decoder, "fill", wraps=decoder.fill) as fill:
                decode(harness, reference, "base", 16, 2, block_size=block)
                fill.assert_called_once_with(harness, [4] * 16, 8, BASELINES["base"], block)
            state = [1] * 8 + [4] * 8
            harness = self.harness(4 + 4 * MC_DRAWS)
            with patch.object(decoder, "fill", wraps=decoder.fill) as fill:
                decoder.label_fill(harness, state, 8, block)
                mc_value(harness, state, reference["answer"], 8, block, 3)
                self.assertEqual(fill.call_args_list, [call(harness, state, 4, BASELINES["base"], block)] *
                                 (1 + MC_DRAWS))

    def test_mc_partial_answer_and_flip_grading_keep_first_solution(self):
        class StopTokenizer(Tokenizer):
            def decode(self, tokens, *, skip_special_tokens, **kwargs):
                self.assert_preserved = not skip_special_tokens
                return "".join({1: r"\boxed{1}", 2: "<|eot_id|>", 3: r"\boxed{9}"}.get(t, "") for t in tokens)

        tokenizer = StopTokenizer()
        harness = MathHarness(Model(), tokenizer, torch.tensor([[1]]), 4, 0)
        state = [1, 2, 3, 4]
        self.assertEqual(decoder.partial_answer(harness, state), "1")
        self.assertTrue(tokenizer.assert_preserved)
        self.assertEqual(mc_value(harness, state[:-1], "1", 8, 4, 1), MC_DRAWS)
        diagnostic = decoder.walk_diagnostics(harness, [state, [4, 2, 3, 4]], [1, 2, 3, 1], "1")
        self.assertEqual(diagnostic["right_then_wrong_flips"], 1)
        self.assertEqual(diagnostic["correct_to_different_box"], 0)
        self.assertEqual(diagnostic["remasks"], [dict(step=1, positions=[0])])

    def test_rollout_and_calibration_keep_final_state(self):
        example = dict(id="test", subject="algebra", level=1, answer="1")
        plan = dict(length=128, budget=8, draws=2, seed=2)
        value = MathValue(ValueHead(2).eval())
        inputs = (Model(), Tokenizer(), torch.tensor([[1]]), 4, example)
        rollouts = list(run.task_rows(*inputs, dict(plan, mode="rollout"), {}, None))
        calibration_rows = list(run.task_rows(*inputs, dict(plan, mode="calibrate"), {"test": value}, None))
        self.assertEqual(len(calibration_rows), 2 * len(RATIOS))
        for row in calibration_rows:
            rollout = rollouts[row["draw"]]
            self.assertEqual(rollout["trajectory_block_size"], 128 if row["draw"] else 32)
            self.assertEqual(row["trajectory_block_size"], rollout["trajectory_block_size"])
            self.assertEqual(row["state"], rollout["states"][RATIOS.index(row["mask_ratio"])])
            self.assertEqual(row["mc_steps"], round(8 * row["mask_ratio"]))
            self.assertEqual(row["mc_nfe"], MC_DRAWS * row["mc_steps"])
            if row["mask_ratio"] == 0:
                self.assertEqual(row["v_mc"], float(rollout["correct"]))
                self.assertNotIn(4, row["state"])
                self.assertEqual(row["answer"], rollout["answer"])
        self.assertEqual(sum(row["trajectory_nfe"] for row in calibration_rows), 16)

    def test_oracle_cost_adds_mc_rows_to_the_walk_and_completion(self):
        for arm in ("vgb_oracle", "vgb_short"):
            with self.subTest(arm=arm):
                harness = self.harness(32)
                state, stats = decode(harness, {"answer": "1"}, arm, 32, 2, search_cap=8,
                                      verifier=MathValue(ValueHead(2).eval()), block_size=4,
                                      rollout_nfe=16, oracle_walks=2)
                self.assertNotIn(4, state)
                self.assertEqual(stats["walk_nfe"], 2)
                self.assertEqual(stats["model_nfe"], 32 + stats["oracle_nfe"])
                self.assertEqual(stats["search_nfe"], 2 + stats["oracle_nfe"])
                if arm == "vgb_oracle":
                    self.assertGreater(stats["oracle_nfe"], 0)
                    self.assertEqual(harness.reward_cost.states, stats["oracle_value_requests"])
                    self.assertEqual(harness.reward_cost.extra_rows, 0)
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
        self.assertEqual(SCALES, (2000, 8000, 16000))
        rows = [dict(id=f"p{i}", draw=draw, states=[[i, j] for j in range(len(RATIOS))], correct=i % 2,
                     answer=str(i), stopped=True,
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
        finals = [row for states in selected.values() for row in states if row["mask_ratio"] == 0]
        self.assertTrue(finals)
        self.assertTrue(all(row["state"][1] == RATIOS.index(0) and row["answer"] for row in finals))

    def test_equal_caps_charge_training_once(self):
        draws = {"p": [dict(model_nfe=4, rm_nfe_equivalents=1, passed=good) for good in (False, True)]}
        low, one, both = cost_frontier(draws, [6, 7, 12], training_share=2)
        self.assertEqual(low["mean_draws"], 0)
        self.assertEqual(one["pass_at_k"][2]["fraction_with_k_draws"], 0)
        self.assertEqual(both["mean_completed_prefix_cost"], 12)
        self.assertEqual(both["pass_at_k"][2]["pass_at_up_to_k"], 1)
        self.assertEqual(both["accuracy"], 0.5)

    def test_deployable_selection_and_amortisation(self):
        draws = [dict(id="p", draw=i, answer=answer, passed=i > 0, model_nfe=4)
                 for i, answer in enumerate(("1", "0.5", r"\frac{1}{2}"))]
        scores = {("p", i): dict(score=score, rm_nfe_equivalents=1)
                  for i, score in enumerate((0.5, 0.9, 0.8))}
        timing = dict(seconds_per_nfe=0.1)
        head = dict(training_cost=dict(total_seconds=1000))
        majority = selection_curve({"p": draws}, None, timing, 5000)
        self.assertEqual([point["accuracy"] for point in majority], [0, 0, 1])
        bon = selection_curve({"p": draws}, scores, timing, 5000, head)
        self.assertEqual([point["accuracy"] for point in bon], [0, 1, 1])
        self.assertEqual(bon[-1]["inference_nfe_equivalents"], 15)
        self.assertEqual(bon[-1]["total_nfe_equivalents"], 17)
        self.assertEqual(bon[-1]["unamortised_nfe_equivalents"], 10015)

    def test_score_final_charges_one_forward_for_each_arm_and_draw(self):
        harness = MathHarness(Model(), Tokenizer(), torch.tensor([[1]]), 4, 0)
        value = MathValue(ValueHead(2).eval())
        rows = [dict(id="p", arm=arm, search_cap=0, denoiser_budget=4, draw=draw, seed=draw,
                     state=[1, 1, 1, 1], answer="1", stopped=False, prompt_ids_sha256=run.prompt_digest(harness.prompt))
                for arm in ("base", "tlc") for draw in range(2)]
        with patch.object(harness, "extract", wraps=harness.extract) as forward:
            scored = list(run.score_rows(harness, {"id": "p"}, rows, value,
                                         dict(seconds_per_nfe=0.1, shared_seconds_per_row=0)))
        self.assertEqual(forward.call_count, 4)
        self.assertEqual([row["arm"] for row in scored], ["base", "base", "tlc", "tlc"])
        self.assertTrue(all(row["rm_extra_forward_rows"] == 1 and len(row["state"]) == 4 for row in scored))
        self.assertTrue(all(row["state_sha256"] == run.tokens_digest(row["state"]) for row in scored))

    def test_report_joins_scores_and_reports_paired_gap_and_headroom(self):
        timing = dict(seconds_per_nfe=0.1, shared_seconds_per_row=0.0)
        arms = [["base", 0, 16], ["tlc", 0, 16]]
        plan = dict(mode="baseline", cohort="eval200", assets="assets", asset_sha256="data", code_sha256="code",
                    checkpoint="checkpoint", seed=2, grader=grading.GRADER,
                    math_verify_version=grading.MATH_VERIFY_VERSION, length=16, budget=16, draws=3,
                    arms=arms, shards=1, size=1, timing=timing, values={}, value_gamma=1.0,
                    rollout_nfe=32, oracle_walks=16)
        example = dict(id="p", subject="algebra", level=1, answer="1")
        model, tokenizer, prompt = Model(), Tokenizer(), torch.tensor([[1]])
        sampled = list(run.task_rows(model, tokenizer, prompt, 4, example, plan, {}, None))
        for row in sampled:
            good = row["arm"] == "tlc" or row["draw"] == 2
            row.update(passed=good, answer="1" if good else "2", prompt_ids_sha256=run.prompt_digest(prompt))
        harness = MathHarness(model, tokenizer, prompt, 4, 0)
        value = MathValue(ValueHead(2).eval())
        scored = list(run.score_rows(harness, example, sampled, value, timing))
        for row in scored:
            row.update(score=row["draw"] / 2, prompt_ids_sha256=run.prompt_digest(prompt))
        head = dict(train_states=16000, training_cost=dict(total_seconds=500, full_collection_seconds=700))
        config = run.read_json(Path(__file__).with_name("report_config.json"))
        with TemporaryDirectory() as temporary:
            roots = [Path(temporary) / mode for mode in ("baseline", "score_final")]
            for root, protocol, rows in zip(roots, (plan, dict(plan, mode="score_final", values={"16000": head})),
                                            (sampled, scored)):
                shard = root / "shard-0"
                (shard / "tasks").mkdir(parents=True)
                run.write_json(shard / "plan.json", dict(protocol=protocol, shard=0, ids=["p"]))
                write_rows(shard / "tasks" / "0.jsonl", rows)
            summary = report(roots, config, [16, 32, 48])
        base, tlc = summary["arms"]
        self.assertEqual(base["headroom_k"], 3)
        self.assertAlmostEqual(base["headroom_at_k"], 2 / 3)
        self.assertEqual(base["maj_at_k"][2]["accuracy"], 0)
        self.assertEqual(base["rm_bon_at_k"][16000][2]["accuracy"], 1)
        self.assertEqual(tlc["rm_bon_at_k"][16000][2]["accuracy"], 1)
        self.assertAlmostEqual(summary["paired"][0]["paired_pass_delta"][1]["gap_ratio"], 0.5)


class ProtocolTests(unittest.TestCase):
    def test_reduced_grid_and_knobs(self):
        def parse(mode, *extra):
            return run.parse_args([mode, "--assets", "assets", "--out", "out", *extra])

        with patch.dict(os.environ, {}, clear=True):
            baseline = parse("baseline", "--timing", "timing.json")
            self.assertEqual(baseline.draws, 8)
            self.assertEqual(baseline.arms, [["base", 0, 256], ["tlc", 0, 256]])
            guided = parse("guided", "--timing", "timing.json", "--value", "value.pt")
            self.assertEqual(guided.draws, 2)
            self.assertEqual(guided.arms, [[arm, 64, 256] for arm in ("vgb", "vgb_momentum", "vgb_const")])
            self.assertEqual(guided.value_gamma, 1.0)
            oracle = parse("oracle", "--timing", "timing.json", "--value", "value.pt")
            self.assertEqual(oracle.arms, [["vgb_oracle", 64, 256], ["vgb_short", 64, 256]])
            self.assertEqual((oracle.draws, oracle.oracle_walks), (1, 16))
            pilot = parse("pilot")
            self.assertEqual((pilot.length, pilot.draws, pilot.budget), (256, 4, 256))
            self.assertEqual(pilot.arms[-1], ["base", 0, 32])
            rollout = parse("rollout")
            self.assertEqual((rollout.train_problems, rollout.draws, rollout.budget), (4096, 2, 32))
            self.assertEqual(parse("calibrate", "--value", "value.pt").draws, 4)
            with patch.dict(os.environ, dict(MATH_ARMS="vgb_const", MATH_CAPS="64,128", MATH_VALUE_GAMMA="2")):
                custom = parse("guided", "--timing", "timing.json")
                self.assertEqual(custom.arms, [["vgb_const", 64, 256], ["vgb_const", 128, 256]])
                self.assertEqual(custom.value_gamma, 2)
            with patch.dict(os.environ, dict(MATH_CAPS="128")), self.assertRaises(SystemExit):
                parse("oracle", "--timing", "timing.json", "--value", "value.pt")
            with patch.dict(os.environ, dict(MATH_ROLLOUT_NFE="256", MATH_ORACLE_WALKS="10")):
                self.assertEqual(parse("rollout").budget, 256)
                self.assertEqual(parse("oracle", "--timing", "timing.json", "--value", "value.pt").oracle_walks, 10)

    def test_timing_frozen_and_reporting_excluded_from_code_digest(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            timing_path = root / "timing.json"
            first = dict(seconds_per_nfe=0.1)
            self.assertEqual(run.freeze_timing(timing_path, first), first)
            self.assertEqual(run.freeze_timing(timing_path, dict(seconds_per_nfe=0.8)), first)
            (root / "diagnostics.py").write_text("report version 1")
            (root / "decoder.py").write_text("decoder version 1")
            with patch.object(run, "__file__", str(root / "run.py")), patch.object(run, "source_digest", return_value="s"):
                signature = run.code_digest()
                (root / "diagnostics.py").write_text("report version 2")
                self.assertEqual(run.code_digest(), signature)
                (root / "decoder.py").write_text("decoder version 2")
                self.assertNotEqual(run.code_digest(), signature)

    def test_pilot_gate_thresholds_and_sample_file(self):
        config = run.read_json(Path(__file__).with_name("report_config.json"))
        self.assertEqual(config["paper_base_accuracy"], 0.314)
        self.assertEqual(config["N_AMORT"], 5000)
        rows = [dict(arm="base", denoiser_budget=256, passed=draw == 0, stopped=draw < 8,
                     completion=r"\boxed{1}" if draw < 8 else "unfinished") for draw in range(10)]
        self.assertTrue(pilot_gate(rows, config)["passed"])
        self.assertEqual(pilot_gate(rows, config)["base_pass_at_1_256"], 0.10)
        self.assertEqual(pilot_gate(rows, config)["unstopped_no_box_fraction"], 0.20)
        self.assertFalse(pilot_gate(rows[1:], config)["passed"])
        self.assertFalse(pilot_gate([*rows, rows[-1], rows[0]], config)["passed"])
        with TemporaryDirectory() as root:
            root = Path(root)
            batches = [(None, [dict(row, id="p", draw=i, answer="1") for i in range(4)])
                       for row in rows]
            with patch.object(run, "completed_shards", return_value=batches):
                run.pilot_samples(root, 256)
            samples = run.read_rows(root / "pilot_samples.jsonl")
            self.assertEqual(len(samples), 20)
            self.assertTrue(all({"text", "answer", "stopped"} <= sample.keys() for sample in samples))

    def test_sbatch_pins_code_and_requests_24g_for_gpu(self):
        package = Path(__file__).parent
        for job in package.glob("*.sbatch"):
            source = job.read_text()
            self.assertIn('source "${MATH_CODE_ROOT:', source)
            if "#SBATCH --gres=gpu:" in source:
                self.assertIn("#SBATCH --mem=24G", source)
        self.assertIn("#SBATCH --time=01:00:00", (package / "cecs_pilot.sbatch").read_text())
        b2 = (package / "cecs_b2.sbatch").read_text()
        self.assertIn('--batch-size "${MATH_FEATURE_BATCH:-4}" "$@"', b2)
        self.assertIn('--device "${MATH_VALUE_DEVICE:-cpu}" "$@"', b2)
        with TemporaryDirectory() as root:
            root = Path(root)
            jobs = root / "jobs"
            jobs.mkdir()
            (jobs / "_timing.sh").touch()
            setup = root / "common.sh"
            shutil.copyfile(package / "common.sh", setup)
            for args in (("init", "-q"), ("add", "--", "common.sh", "jobs/_timing.sh"),
                         ("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "Pin")):
                subprocess.run(["git", *args], cwd=root, check=True)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True)
            command = ["bash", "-c", 'set -euo pipefail; source "$MATH_CODE_ROOT/common.sh"; test "$PWD" = "$MATH_CODE_ROOT"']
            env = dict(os.environ, MATH_CODE_ROOT=str(root.resolve()), SLURM_JOB_ID="1")
            env.pop("MATH_RUN_ID", None)
            env.pop("MATH_OUTPUT_ROOT", None)
            self.assertEqual(subprocess.run(command, env=env, capture_output=True).returncode, 2)
            (root / "SOURCE_COMMIT").write_text(commit)
            self.assertEqual(subprocess.run(command, env=env, capture_output=True).returncode, 0)
            (jobs / "_timing.sh").write_text("# edited")
            self.assertEqual(subprocess.run(command, env=env, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
