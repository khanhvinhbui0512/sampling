import json
import tempfile
import unittest
from pathlib import Path

from src.text_generation.paper_metrics import extract_gsm_answer, pass_at_k, summarize_results
from src.text_generation.merge_paper_slices import merge


class PaperMetricsTests(unittest.TestCase):
    def test_official_gsm_answer_policy(self):
        self.assertEqual(extract_gsm_answer("work \\boxed{42}"), 42.0)
        self.assertEqual(extract_gsm_answer("work \\boxed{...} <answer>42</answer>"), 42.0)
        self.assertEqual(extract_gsm_answer("<answer>First 3, then 42</answer>"), 42.0)
        self.assertIsNone(extract_gsm_answer("The answer is 42"))

    def test_unbiased_pass_at_k(self):
        self.assertEqual(pass_at_k(0, 4, 4), 0.0)
        self.assertEqual(pass_at_k(1, 4, 2), 0.5)
        self.assertEqual(pass_at_k(1, 4, 4), 1.0)
        self.assertEqual(pass_at_k(4, 4, 1), 1.0)

    def test_requires_identical_questions_and_complete_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed in range(4):
                directory = root / "TLC" / f"checkpoint-TLC_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"
                directory.mkdir(parents=True)
                rows = [
                    {"question": "one", "generations": "1", "ground_truth": 1.0, "steps": 256},
                    {"question": "two", "generations": "2" if seed == 0 else "0", "ground_truth": 2.0, "steps": 256},
                ]
                (directory / "gsm8k_test_generations.json").write_text(json.dumps({"generations": rows}))
            result = summarize_results(root, ["TLC"], 2, 4, extract_answer=lambda value: float(value))
            self.assertEqual(result["methods"]["TLC"]["pass_at_k"]["1"]["rate"], 0.625)
            self.assertEqual(result["methods"]["TLC"]["pass_at_k"]["4"]["rate"], 1.0)
            self.assertEqual(result["methods"]["TLC"]["mean_nfe_per_sample"], 256)
            (root / "TLC" / "checkpoint-TLC_seed_3_temp_policy_0.8_temp_dllm_0.8" / "gsm8k_test_generations.json").unlink()
            with self.assertRaises(FileNotFoundError):
                summarize_results(root, ["TLC"], 2, 4, extract_answer=lambda value: float(value))

    def test_nonzero_seed_slice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed in (2, 3):
                directory = root / "Base" / f"checkpoint-Base_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"
                directory.mkdir(parents=True)
                (directory / "gsm8k_test_generations.json").write_text(json.dumps({
                    "generations": [{"question": "one", "generations": "1", "ground_truth": 1.0,
                                     "steps": 256}]
                }))
            result = summarize_results(root, ["Base"], 1, 2,
                                       extract_answer=lambda value: float(value), first_seed=2)
            self.assertEqual(result["seeds"], [2, 3])
            self.assertEqual(result["methods"]["Base"]["pass_at_k"]["1"]["rate"], 1.0)

    def test_merges_seed_roots_without_copying_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            roots = {0: base / "workspace_a", 1: base / "workspace_b"}
            for seed, root in roots.items():
                directory = root / "Base" / f"checkpoint-Base_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"
                directory.mkdir(parents=True)
                answer = "<answer>42</answer>" if seed == 0 else "<answer>0</answer>"
                (directory / "gsm8k_test_generations.json").write_text(json.dumps({
                    "generations": [{"question": "one", "generations": answer,
                                     "ground_truth": 42.0, "steps": 256}]
                }))
            result = summarize_results(base, ["Base"], 1, 2, seed_roots=roots)
            self.assertEqual(result["methods"]["Base"]["pass_at_k"]["1"]["rate"], 0.5)

    def test_cross_workspace_merge_rejects_missing_and_duplicate_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                merge([f"1:1:{temporary}"])
            with self.assertRaises(ValueError):
                merge([f"0:0:{temporary}", f"0:0:{temporary}"])


if __name__ == "__main__":
    unittest.main()
