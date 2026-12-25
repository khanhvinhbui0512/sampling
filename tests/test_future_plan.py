import unittest
import importlib.util
import json
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.maze.benchmark import (MASK, Maze, MazeVerifier, make_cases,
                                run_any_position, run_left_to_right)
from src.text_generation.feedback_verifier import DIM, predict, train


class FeedbackVerifierTests(unittest.TestCase):
    def test_paper_feedback_effects_use_shared_rows_and_keep_unreported_cost(self):
        from src.text_generation.merge_paper_slices import merge
        from src.text_generation.paper_feedback import (
            FEEDBACK_BASELINES, FEEDBACK_MOMENTUM, load_paper_manifest, validate_paper_manifest,
        )
        from src.text_generation.paper_metrics import FEEDBACK_COMPARISON, summarize_results

        manifest = load_paper_manifest(Path(__file__).resolve().parents[1] / "config/text/llada15_vrpo_manifest.json")
        with self.assertRaisesRegex(ValueError, "human preference"):
            validate_paper_manifest({**manifest, "method": "RLHF"})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            methods = (*FEEDBACK_COMPARISON, "VGB-Momentum", FEEDBACK_MOMENTUM,
                       "TLC", "ReMDM-Loop", *FEEDBACK_BASELINES)
            answers_by_method = [(1, 0), (1, 1), (0, 1), (0, 1), (1, 0), (1, 1),
                                 (0, 1), (1, 1), (1, 1), (1, 0)]
            for method, answers in zip(methods, answers_by_method):
                directory = root / method / f"checkpoint-{method}_seed_0_temp_policy_0.8_temp_dllm_0.8"
                directory.mkdir(parents=True)
                nfe = 512 if method.endswith("ReMDM-Loop") else 256
                rows = [{"question": f"q{index}", "prompt_input": f"p{index}", "ground_truth": 1,
                         "generations": f"<answer>{answer}</answer>", "steps": nfe}
                        for index, answer in enumerate(answers)]
                (directory / "gsm8k_fixture_generations.json").write_text(json.dumps({
                    "method": method, "seed": 0, "model_path": manifest["model_id"],
                    "model_revision": manifest["revision"], "training": manifest,
                    "verifier_sha256": "a" * 64, "generations": rows,
                }))
            report = summarize_results(root, FEEDBACK_COMPARISON, 2, 1)
            effects = report["feedback_effects"]
            self.assertEqual(effects["vgb_on_original"]["1"]["difference"], 0.5)
            self.assertEqual(effects["vgb_on_feedback"]["1"]["difference"], 0)
            self.assertEqual(effects["interaction"]["1"]["difference"], -0.5)
            self.assertIsNone(report["feedback_training"]["gpu_cost_usd"])
            self.assertNotIn(FEEDBACK_MOMENTUM, report["methods"])

            report = merge([f"0:0:{root}"], questions=2, feedback_comparison=True,
                           include_vgb_momentum=True, include_feedback_baselines=True)
            effects = report["feedback_effects"]
            self.assertEqual(effects["momentum_on_feedback_vs_base"]["1"]["difference"], 0.5)
            self.assertEqual(effects["momentum_on_feedback_vs_vgb"]["1"]["difference"], 0.5)
            self.assertEqual(effects["training_with_momentum"]["1"]["difference"], 0.5)
            self.assertEqual(effects["training_with_TLC"]["1"]["difference"], 0.5)
            self.assertEqual(effects["training_with_ReMDM-Loop"]["1"]["difference"], -0.5)
            self.assertEqual(report["methods"]["Feedback-ReMDM-Loop"]["mean_nfe_per_sample"], 512)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_feedback_momentum_uses_the_step_one_sampler(self):
        from src.text_generation.paper_feedback import FEEDBACK_MOMENTUM, _generate_arm

        harness = SimpleNamespace(model_rows=0)
        batch = {"questions": ["q"], "prompts": ["p"]}

        def generate_batch(actual_harness, examples, verifier, *, method, length):
            self.assertIs(actual_harness, harness)
            self.assertEqual(method, "VGB-Momentum")
            self.assertEqual(length, 256)
            self.assertEqual(examples, [{"id": "gsm8k-paper-8", "question": "q", "prompt": "p"}])
            harness.model_rows += 256
            return [[1] * 256], [{"model_nfe": 256}]

        checkpoint = {"weights": [0.0] * DIM, "train_split": "train"}
        with patch("src.text_generation.paper_vgb.generate_batch", side_effect=generate_batch) as generate:
            states, stats = _generate_arm(FEEDBACK_MOMENTUM, harness, batch, checkpoint, 8)
        generate.assert_called_once()
        self.assertEqual(len(states[0]), 256)
        self.assertEqual(stats[0]["model_nfe"], 256)

    def test_training_records_keep_reference_final_answer_with_short_length(self):
        from src.text_generation.train_feedback_verifier import make_records

        class CharTokenizer:
            def encode(self, text, add_special_tokens=False):
                del add_special_tokens
                return [ord(char) for char in text]

            def decode(self, tokens, skip_special_tokens=True):
                del skip_special_tokens
                return "".join(chr(token) for token in tokens)

        rows = [{"question": "What is two plus two?", "answer": "x" * 100 + " #### 4"}]
        records = list(make_records(rows, CharTokenizer(), variants=1, generation_length=24))
        positives = [row for row in records if row["label"] == 1 and row["mask_fraction"] == 0]
        self.assertEqual(len(positives), 1)
        self.assertIn("Final answer: 4", positives[0]["partial_text"])

    def test_rejects_test_answers_and_test_ids(self):
        with self.assertRaises(ValueError):
            train([{"id": "gsm8k-test-0", "question": "q", "partial_text": "x",
                    "mask_fraction": 0.5, "label": 1}])
        with self.assertRaises(ValueError):
            train([{"id": "gsm8k-train-0", "question": "q", "partial_text": "x",
                    "mask_fraction": 0.5, "label": 1, "answer": "42"}])

    def test_learned_values_respond_to_training_examples(self):
        records = [
            {"id": f"gsm8k-train-{index}", "question": "a simple sum",
             "partial_text": text, "mask_fraction": 0.0, "label": label}
            for index in range(20)
            for text, label in (("correct final answer", 1), ("wrong reasoning", 0))
        ]
        checkpoint = train(records, epochs=20, lr=0.05)
        self.assertEqual(len(checkpoint["weights"]), DIM)
        good = predict(checkpoint["weights"], "a simple sum", "correct final answer", 0)
        bad = predict(checkpoint["weights"], "a simple sum", "wrong reasoning", 0)
        self.assertGreater(good, bad)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_comparison_keeps_test_answer_out_of_sampler(self):
        from src.text_generation import compare_feedback as comparison

        class Tokenizer:
            eos_token_id = 3

            def get_vocab(self):
                return {"a": 0, "b": 1}

        class Harness:
            def __init__(self, checkpoint, device=None, dtype="bf16"):
                del checkpoint, device, dtype
                self.tokenizer = Tokenizer()
                self.vocab_size = 5
                self.mask_id = 4
                self.eos_id = 3
                self.model_rows = 0

        def sample(method, harness, example, config, verifier, sampler_task):
            del method, config
            self.assertNotIn("answer", example)
            self.assertIsNone(sampler_task.reward(example, "Final answer: 4"))
            if verifier:
                self.assertNotIn("answer", verifier.__dict__)
            harness.model_rows += 1
            return {"output": "Final answer: 4", "stats": {"nfe": 1}}

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "training.json"
            manifest.write_text(json.dumps({
                "method": "RLVR", "training_data": "GSM8K train",
                "reward_definition": "exact answer", "evaluation_reward": "gsm8k_exact_final_answer_v1",
                "gpu_hours": 1, "gpu_cost_usd": 2,
                "verifier_gpu_hours": 0, "verifier_gpu_cost_usd": 0,
            }))
            config = {"output_dir": directory, "seed": 1, "model": {"dtype": "fp32"},
                      "generation": {"samples_per_question": 1, "length": 4, "steps": 2}}
            verifier = {"weights": [0.0] * DIM, "train_split": "train",
                        "tokenizer_vocab_sha256": comparison.vocab_sha256(Tokenizer())}
            with patch.object(comparison, "LLaDAHarness", Harness), \
                 patch.object(comparison, "sample_one", side_effect=sample), \
                 patch.object(comparison, "load_verifier", return_value=verifier), \
                 patch.dict(sys.modules, {"transformers": SimpleNamespace(
                     AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer()),
                     AutoConfig=SimpleNamespace(from_pretrained=lambda *args, **kwargs:
                                                SimpleNamespace(vocab_size=5, mask_token_id=4)))}):
                report = comparison.compare(config, [{"id": "gsm8k-test-0", "question": "two plus two", "answer": "4"}],
                                            base_checkpoint="base", feedback_checkpoint="feedback",
                                            verifier_path="ignored", training_manifest=manifest)
            self.assertEqual(set(report["results"]), {"base_base", "base_vgb", "feedback_base", "feedback_vgb"})
            self.assertTrue(all(row["pass_at_1"] == 1 for row in report["results"].values()))


class MazeTests(unittest.TestCase):
    def test_partial_verifier_and_early_goal(self):
        maze = Maze(3, frozenset())
        self.assertEqual(maze.shortest(), (1, 1, 3, 3))
        self.assertEqual(maze.assess((1, 1, 3, 3, 0))["path_length"], 4)
        verifier = MazeVerifier(maze, 20)
        self.assertGreater(verifier.value((MASK, 1, 3, 3)), 0)
        self.assertEqual(verifier.value((0, 1, 3, 3)), 0)

    def test_any_position_repairs_earlier_error(self):
        maze = Maze(3, frozenset())
        case = {"id": "fixture", "maze": maze,
                "initial": (2, MASK, 1, 3, 3, 3), "shortest_length": 4}
        guided = run_any_position(case, max_nfe=64, max_verifier_calls=1000)
        baseline = run_left_to_right(case, max_nfe=64, max_verifier_calls=1000)
        self.assertTrue(guided["goal_reached"])
        self.assertGreater(guided["backward"], 0)
        self.assertNotEqual(guided["output"][0], "L")
        self.assertTrue(baseline["goal_reached"])
        self.assertLessEqual(guided["model_nfe"], 64)
        self.assertLessEqual(guided["verifier_calls"], 1000)

    def test_cases_reproducible_and_connected(self):
        first = make_cases(count=5, size=5, seed=7)
        second = make_cases(count=5, size=5, seed=7)
        self.assertEqual([case["initial"] for case in first],
                         [case["initial"] for case in second])
        self.assertTrue(all(case["maze"].shortest() for case in first))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_repository_vgb_sampler_runs_on_maze(self):
        from src.maze.mdm_vgb import run_mdm_vgb

        case = make_cases(count=1, size=5, seed=42)[0]
        row = run_mdm_vgb(case, max_nfe=64, max_verifier_calls=1000, seed=42)
        self.assertEqual(row["method"], "mdm_vgb")
        self.assertLessEqual(row["model_nfe"], 64)
        self.assertLessEqual(row["verifier_calls"], 1000)
        self.assertGreater(row["forward"] + row["backward"], 0)


if __name__ == "__main__":
    unittest.main()
