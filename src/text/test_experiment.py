import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .benchmarks import mbpp_case, preflight, public_assertions
from .experiment import allocate, model_spec, pilot_rate, sample_shard
from .llada_pilot import generate_blocks, LLaDA
from .merge import pass_at_k, read_run, summarize
from .verify_checkpoint import CHILD, compare, inspect_model


class ScheduleTests(unittest.TestCase):
    def test_joint_budget_and_stable_cohorts(self):
        human = [f"HumanEval/{i}" for i in range(164)]
        mbpp = [f"MBPP/{i}" for i in range(11, 268)]
        draws = allocate(human + mbpp, 0.08)
        self.assertTrue(all(draws[t] == 2 for t in human))
        self.assertTrue(all(draws[t] >= 1 for t in mbpp))
        self.assertEqual(sum(draws[t] == 2 for t in mbpp), 40)
        self.assertEqual(draws, allocate(mbpp + human, 0.08))
        for rate in (0.08, 0.14, 0.21):
            plan = allocate(human + mbpp, rate)
            self.assertLessEqual(sum(plan.values()) * 6 * 384 * rate, 32 * 3600 + 1e-6)
            self.assertTrue(all(plan[t] >= 1 for t in human))
            self.assertTrue(any(plan[t] == 2 for t in mbpp))

    def test_pilot_measures_time_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "summary.jsonl"
            row = dict(view="equal_draws_and_cap", model_nfe=100, sampling_seconds=6, grading_seconds=2)
            log.write_text("\n".join(["Slurm timing line", json.dumps(row),
                                      json.dumps(dict(row, view="common_wall_seconds", model_nfe=1))]))
            with patch.dict(os.environ, TEXT_PILOT_LOG=str(log)):
                self.assertEqual(pilot_rate(), (0.08, str(log)))

    def test_pinned_child_uses_two_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "models.json"
            revision = "a" * 40
            manifest.write_text(json.dumps({"models": {CHILD: {"revision": revision}}}))
            with patch.dict(os.environ, {"LLADA_CHECKPOINT": CHILD, "LLADA_MANIFEST": str(manifest)}, clear=True):
                spec = model_spec()
            self.assertEqual((spec["revision"], spec["policies"]), (revision, ["base", "vgb"]))

    def test_completed_shard_skips_weights(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.text.experiment.checkpoint") as weights:
            path = Path(tmp)
            (path / "samples.jsonl").touch()
            sample_shard(path, path)
            weights.assert_not_called()

    def test_retry_collects_completed_tasks_in_plan_order(self):
        with tempfile.TemporaryDirectory() as tmp, patch("src.text.experiment.checkpoint") as weights:
            path = Path(tmp)
            (path / "plan.json").write_text(json.dumps(dict(policies=["base"])))
            (path / "cases.json").write_text(json.dumps([dict(index=4), dict(index=8)]))
            (path / "tasks").mkdir()
            for i in (8, 4):
                (path / "tasks" / f"{i}.jsonl").write_text(f"{i}\n")
            sample_shard(path, path)
            self.assertEqual((path / "samples.jsonl").read_text(), "4\n8\n")
            weights.assert_not_called()

    def test_block_only_updates_current_window(self):
        class Tokens:
            eos_token_id = 0

            def __len__(self):
                return 6

            def decode(self, state, **kwargs):
                return ""

        calls = []

        def model(ids):
            calls.append(ids[0].tolist())
            return SimpleNamespace(logits=torch.zeros(1, ids.shape[1], 6))

        for policy in ("base", "two_temperatures", "remdm"):
            calls.clear()
            harness = LLaDA(model, Tokens(), torch.tensor([[1, 2]]), 5, 4)
            answer = generate_blocks(harness, 8, 4, 4, policy)
            self.assertEqual(harness.nfe, 4)
            self.assertNotIn(5, answer)
            for i, state in enumerate(calls):
                self.assertEqual(state[:2], [1, 2])
                self.assertEqual(len(state), 10)
                if i < 2:
                    self.assertEqual(state[6:], [5] * 4)
                else:
                    self.assertEqual(state[2:6], answer[:4])


class BenchmarkTests(unittest.TestCase):
    record = dict(task_id=42, prompt="Increment a number.", code="def f(x): return x+1",
                  test_list=["assert f(2) == 3", "assert f(732) == 733"], test_imports=[])

    def test_public_private_split_and_reference_exclusion(self):
        case = mbpp_case(self.record)
        self.assertNotIn("732", case["prompt"] + case["public_test"])
        self.assertIn("732", case["test"])
        case, audit = preflight("MBPP/42", self.record)
        self.assertEqual(audit["official_reference"], "pass")
        self.assertNotIn("reference", case)
        bad = dict(self.record, code="def f(x): return (x+1,)",
                   test_list=["assert f(2) == (3,)", "assert f(3) == (4,)"])
        case, audit = preflight("MBPP/42", bad)
        self.assertIsNone(case)
        self.assertIn("wrong_answer", audit["exclusion"])

    def test_prompt_examples_are_literal_and_nonvacuous(self):
        prompt = '>>> f(2)\n3\n\nf(4) => 5\nf(unknown()) == 6'
        self.assertEqual(public_assertions(prompt, "f"), ["assert candidate(2) == 3", "assert candidate(4) == 5"])
        record = dict(task_id="HumanEval/10", prompt='def f(x):\n    """Increment."""\n',
                      entry_point="f", canonical_solution="    return x+1\n",
                      test="def check(candidate): assert candidate(3)==4")
        case, audit = preflight(record["task_id"], record)
        self.assertIsNone(case["public_test"])
        self.assertEqual(audit["official_reference"], "pass")


class MergeTests(unittest.TestCase):
    def test_macro_pass_and_distinct_with_unequal_draws(self):
        self.assertAlmostEqual(pass_at_k(4, 2, 2), 5 / 6)
        self.assertIsNone(pass_at_k(1, 1, 2))
        rows = [dict(task_id=task, passed=ok, ast_hash="same", draw=i, budget=128, policy="base",
                     public_passed=None, **dict.fromkeys(("guide_values", "guide_rewards", "public_suite_runs",
                     "public_grading_runs", "official_suite_runs", "sampling_seconds", "grading_seconds",
                     "model_nfe"), 1))
                for task, i, ok in [("MBPP/1", 0, True), ("MBPP/1", 1, True), ("MBPP/2", 0, False)]]
        groups = list(summarize(rows))
        result, = [r for r in groups if r["view"] == "equal_draws_and_cap"]
        self.assertEqual((result["pass@1"], result["pass@2"], result["pass@2_tasks"]), (0.5, 1, 1))
        self.assertEqual((result["solved_tasks"], result["distinct_passing_ast"]), (1, 1))
        self.assertIsNone(result["mean_public_reward"])

    def test_merge_rejects_missing_draw(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "shard-0"
            shard.mkdir()
            (shard / "plan.json").write_text(json.dumps(dict(draws={"A": 1}, budgets=[128], policies=["base"])))
            (shard / "preflight.json").write_text(json.dumps([dict(task_id="A", index=0, draws=1)]))
            (shard / "samples.jsonl").touch()
            with self.assertRaisesRegex(ValueError, "missing 1 draws"):
                read_run(root)


class MetadataTests(unittest.TestCase):
    def test_metadata_fetch_is_pinned_and_weight_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = {"README.md": "card", "config.json": "{}", "tokenizer.json": "{}",
                     "tokenizer_config.json": '{"chat_template": "abc"}'}
            for name, data in files.items():
                (Path(tmp) / name).write_text(data)
            siblings = [SimpleNamespace(rfilename=n, size=10) for n in [*files, "model.safetensors"]]
            api = SimpleNamespace(model_info=lambda repo, files_metadata: SimpleNamespace(
                sha="123", siblings=siblings, card_data=SimpleNamespace(to_dict=lambda: {"license": "mit"})))
            def download(repo, name, revision):
                self.assertEqual(revision, "123")
                self.assertIn(name, files)
                return Path(tmp) / name
            with patch("src.text.verify_checkpoint.hf_hub_download", side_effect=download):
                item = inspect_model(api, CHILD)
            self.assertEqual(item["files"]["model.safetensors"], 10)
            self.assertEqual(item["license"], "mit")
            self.assertIsNone(item["parent_model"])
            self.assertEqual(compare(item, dict(item, chat_template_sha256="different")),
                             dict(tokenizer_equal=True, chat_template_equal=False))
