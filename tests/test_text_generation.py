import json
import tempfile
import unittest
from pathlib import Path

import torch

from src.text_generation import task
from src.text_generation.metrics import summarize
from src.text_generation.run import run
from src.text_generation.harness import LLaDAHarness


class FakeTextHarness:
    prompted_denoising = True
    mask_id = 0
    eos_id = None
    device = torch.device("cpu")
    model_rows = 0

    def denoise_logits(self, states, time=None, prompts=None):
        assert prompts is not None and len(prompts) == len(states)
        self.model_rows += len(states)
        logits = torch.full((len(states), len(states[0]), 4), -10.0)
        logits[..., 1] = 10.0
        return logits

    def logits_batch(self, prompts, states):
        logits = self.denoise_logits(states, prompts=prompts)
        logits[..., 0] = -float("inf")
        return logits.log_softmax(-1)

    def decode_state(self, state):
        return "" if self.mask_id in state else "Reasoning. Final answer: 2"

    def complete_from_state(self, prompt, state, steps, temperature=1.0):
        completed = list(state)
        calls = 0
        for index, value in enumerate(completed):
            if value == self.mask_id:
                self.denoise_logits([completed], prompts=[prompt])
                completed[index] = 1
                calls += 1
                if calls >= steps:
                    break
        return completed, calls

    def generate_batch_with_stats(self, prompts, max_new_tokens, steps, temperature):
        rows = []
        for prompt in prompts:
            state, calls = self.complete_from_state(prompt, [0] * max_new_tokens, steps)
            rows.append({"state": state, "output": self.decode_state(state),
                         "stats": {"nfe": calls}})
        return rows


class TextGenerationTests(unittest.TestCase):
    def test_llada_denoiser_keeps_prompt_out_of_generated_logits(self):
        class Tokenizer:
            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return messages[0]["content"]

            def __call__(self, prompts, **kwargs):
                return {"input_ids": torch.tensor([[7, 8]]),
                        "attention_mask": torch.tensor([[1, 1]])}

            def decode(self, tokens, skip_special_tokens):
                return " ".join(map(str, tokens))

        class Model:
            def __call__(self, input_ids, attention_mask):
                assert input_ids.tolist() == [[7, 8, 0, 0]]
                assert attention_mask.tolist() == [[1, 1, 1, 1]]
                return type("Output", (), {"logits": input_ids[..., None].float()})()

        harness = object.__new__(LLaDAHarness)
        harness.device = torch.device("cpu")
        harness.model = Model()
        harness.tokenizer = Tokenizer()
        harness.mask_id = 0
        harness.model_rows = 0
        harness.stop_ids = {3}
        logits = harness.denoise_logits([[0, 0]], prompts=["question"])
        self.assertEqual(tuple(logits.shape), (1, 2, 1))
        self.assertEqual(harness.model_rows, 1)
        self.assertEqual(harness.decode_state([1, 3, 2]), "1")
        self.assertEqual(harness.decode_state([0, 1]), "")

    def test_answer_extraction_requires_same_number(self):
        example = {"answer": "2"}
        self.assertEqual(task.extract_answer("one plus one. Final answer: 2"), 2)
        self.assertEqual(task.reward(example, "Final answer: 2"), 1.0)
        self.assertEqual(task.reward(example, "Final answer: 3"), 0.0)
        self.assertIsNone(task.extract_answer("No numeric answer"))
        self.assertEqual(task.extract_answer("#### 1,234"), 1234)

    def test_diversity_counts_only_correct_reasonings_per_problem(self):
        base = {"cost": {"sampler_nfe": 2, "verifier_model_nfe": 0,
                         "verifier_rollouts": 0, "exact_checks": 1}}
        rows = [
            dict(base, id="a", output="A. Final answer: 2", valid=True),
            dict(base, id="a", output="B. Final answer: 2", valid=True),
            dict(base, id="b", output="Wrong. Final answer: 3", valid=False),
            dict(base, id="b", output="Wrong again. Final answer: 3", valid=False),
        ]
        result = summarize(rows, 2)
        self.assertEqual(result["pass_at_1"], 0.5)
        self.assertEqual(result["pass_at_k"], 0.5)
        self.assertEqual(result["distinct_valid_reasonings"], 2)
        self.assertEqual(result["cost"]["total_model_nfe"], 8)

    def test_five_samplers_write_outputs_and_charge_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {
                "output_dir": directory, "model": {"name": "fake"},
                "generation": {"length": 4, "steps": 4,
                               "samples_per_question": 2, "token_temperature": 0.0},
                "vgb": {"B": 2, "L_f": 2, "K": 1},
                "verifier": {"rollouts": 1, "steps": 4, "temperature": 0.0},
            }
            results = run(config, FakeTextHarness(), [
                {"id": "a", "question": "What is one plus one?", "answer": "2"}
            ])
            self.assertEqual(set(results), {"Base", "ReMDM", "Two-Temperatures", "VGB", "VGB-Momentum"})
            for method, result in results.items():
                self.assertEqual(result["samples"], 2, method)
                self.assertGreaterEqual(result["pass_at_1"], 0.0, method)
                self.assertLessEqual(result["pass_at_1"], 1.0, method)
            for method in ("Base", "ReMDM", "Two-Temperatures"):
                self.assertEqual(results[method]["pass_at_1"], 1.0)
            self.assertGreater(results["VGB"]["cost"]["verifier_model_nfe"], 0)
            self.assertGreater(results["VGB-Momentum"]["cost"]["verifier_model_nfe"], 0)
            self.assertEqual(results["Base"]["cost"]["verifier_model_nfe"], 0)
            for name in ("vgb", "vgb_momentum"):
                rows = [json.loads(line) for line in (Path(directory) / f"{name}.jsonl").read_text().splitlines()]
                for row in rows:
                    stats = row["sampler_stats"]
                    self.assertLessEqual(stats["graph_nfe"] + stats["completion_nfe"], 4)
                    self.assertEqual(row["cost"]["sampler_nfe"], stats["nfe"])


if __name__ == "__main__":
    unittest.main()
