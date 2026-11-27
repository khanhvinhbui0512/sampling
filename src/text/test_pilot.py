import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .assets import RESERVE, check_space, verify_weights, weight_files
from .grading import extract, run_suite, structure
from .llada_pilot import CodeRepair, LLaDA, POLICIES, reports, sample


class SandboxTests(unittest.TestCase):
    case = {"imports": "", "entry_point": "f"}
    suite = "def check(candidate):\n    assert candidate(2) == 3"

    def test_pass_fail_and_early_exit(self):
        for code, expected in [
            ("def f(x): return x + 1", "pass"),
            ("def f(x): return x", "wrong_answer"),
            ("def f(x): raise SystemExit(0)", "execution_error"),
        ]:
            self.assertEqual(run_suite(self.case, code, self.suite), expected)

    def test_wall_timeout(self):
        code = "def f(x):\n    import time\n    time.sleep(10)"
        self.assertEqual(run_suite(self.case, code, self.suite, timeout=1.0), "timeout")

    def test_isolated_from_host_files_and_env(self):
        with tempfile.NamedTemporaryFile() as marker, patch.dict("os.environ", {"PILOT_CANARY": "visible"}):
            code = ("import os\ndef f(x):\n"
                    f"    return x + int(not os.path.exists({marker.name!r}) and "
                    "'PILOT_CANARY' not in os.environ and not os.path.exists('/home'))")
            self.assertEqual(run_suite(self.case, code, self.suite), "pass")


class TextTests(unittest.TestCase):
    def test_structural_diversity(self):
        a = extract("Code:\n```python\ndef f(x): return x + 1\n```\n")
        b = 'def f(x):\n    """Increment."""\n    return x+1  # comment'
        self.assertIsNotNone(structure(a, "f"))
        self.assertEqual(structure(a, "f"), structure(b, "f"))
        self.assertNotEqual(structure(a, "f"), structure("def f(x): return 1 + x", "f"))
        self.assertIsNone(structure("def g(): pass", "f"))

    def test_matched_budgets_and_immutable_prompt(self):
        class Tokenizer:
            eos_token_id = 1

            def __len__(self):
                return 6

            def decode(self, state, **kwargs):
                return "?"  # Always fails the structural check, so VGB uses its repair budget.

        prompt = torch.tensor([[0, 1]])
        for policy in POLICIES:
            calls = []
            def model(state):
                self.assertEqual(state[0, :2].tolist(), [0, 1])
                calls.append(1)
                return SimpleNamespace(logits=torch.zeros(1, state.shape[1], 6))
            harness = LLaDA(model, Tokenizer(), prompt, 5, 6)
            state, stats = sample(harness, {"entry_point": "f"}, policy, length=8, seed=2)
            self.assertNotIn(5, state)
            self.assertEqual(harness.nfe, len(calls))
            self.assertEqual(harness.nfe, 6)
            if policy == "vgb":
                self.assertEqual(stats["draft_nfe"], 3)
                self.assertEqual(stats["repair_nfe"], 3)
                self.assertGreater(stats["guide_values"], 0)

    def test_guide_fills_from_original_draft_and_memoizes_public_tests(self):
        harness = SimpleNamespace(mask_id=5, decode_state=lambda s: f"def f(): return {s[0]}")
        public = {"entry_point": "f", "imports": "", "public_test": "public"}
        guide = CodeRepair([5], [1], public)
        with patch("src.text.llada_pilot.run_suite", return_value="pass") as sandbox:
            self.assertEqual(guide.state_value(None, [5], harness), 1.0)
            self.assertEqual(guide.reward_state(None, [1], harness), 1.0)
            sandbox.assert_called_once_with(public, "def f(): return 1", "public")

    def test_common_budget_includes_failed_draw_cost(self):
        rows = [dict(task_id="A", policy=p, model_nfe=n, passed=ok, ast_hash="a", guide_values=0,
                     guide_rewards=0, public_suite_runs=0, public_grading_runs=1, public_passed=ok, official_suite_runs=1,
                     sampling_seconds=1, grading_seconds=int(p == "vgb"))
                for p, n, ok in [("base", 4, False), ("base", 4, True), ("vgb", 3, True), ("vgb", 3, True)]]
        common = {r["policy"]: r for r in reports(rows) if r["view"] == "common_cumulative_nfe"}
        self.assertEqual(common["base"]["passed"], 0)
        self.assertIsNone(common["base"]["distinct_per_pass"])
        self.assertEqual(common["vgb"]["distinct_passing_ast"], 1)
        timed = {r["policy"]: r for r in reports(rows) if r["view"] == "common_wall_seconds"}
        self.assertEqual(timed["base"]["draws"], 2)
        self.assertEqual(timed["vgb"]["draws"], 1)

    def test_disk_and_single_weight_format(self):
        names = ["pytorch_model.bin", "model.safetensors.index.json", "model-00001.safetensors"]
        self.assertEqual(weight_files(names), names[1:])
        with patch("src.text.assets.shutil.disk_usage", return_value=SimpleNamespace(free=RESERVE + 2)):
            with self.assertRaises(RuntimeError):
                check_space(Path("."), 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / names[1]).write_text(json.dumps({"weight_map": {"layer": names[2]}}))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                verify_weights(path)
