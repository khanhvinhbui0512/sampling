import unittest
import importlib.util
import sys
from types import ModuleType
from unittest.mock import patch

from src.text_generation.feedback_verifier import ConstantVerifier, DIM, LearnedVerifier
from src.text_generation.paper_train_verifier import records_from_train


class FakeTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(char) for char in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(token) for token in tokens if not skip_special_tokens or token != 0)


class PaperVGBTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_blockwise_vgb_finishes_with_matched_nfe(self):
        import torch
        from src.text_generation.paper_vgb import LENGTH, generate_batch

        class Harness:
            mask_id = 4
            tokenizer = FakeTokenizer()

            def __init__(self):
                self.model_rows = 0

            def raw_logits_batch(self, prompts, states):
                del prompts
                self.model_rows += len(states)
                return torch.tensor([[[2.0, 1.0, 0.0, -1.0, -1e9] for _ in state]
                                     for state in states])

            def logits_batch(self, prompts, states):
                return self.raw_logits_batch(prompts, states).log_softmax(-1)

            def decode_state(self, state):
                return self.tokenizer.decode(state)

        module = ModuleType("common.generation.generation")
        module.add_gumbel_noise = lambda logits, temperature: logits
        with patch.dict(sys.modules, {"common": ModuleType("common"),
                                      "common.generation": ModuleType("common.generation"),
                                      "common.generation.generation": module}):
            for method in ("VGB", "VGB-Momentum", "VGB-Momentum-Constant"):
                with self.subTest(method=method):
                    harness = Harness()
                    constant = method.endswith("-Constant")
                    verifier = (ConstantVerifier() if constant else
                                LearnedVerifier({"weights": [0.0] * DIM, "train_split": "train"}))
                    examples = [{"id": identifier, "question": "q", "prompt": "p"}
                                for identifier in ("x", "y")]
                    states, stats = generate_batch(harness, examples, verifier, method=method)
                    self.assertEqual(harness.model_rows, LENGTH * len(examples))
                    for state, sample in zip(states, stats):
                        self.assertEqual(len(state), LENGTH)
                        self.assertNotIn(harness.mask_id, state)
                        self.assertEqual(sample["model_nfe"], LENGTH)
                        self.assertEqual(sample["graph_nfe"], 64)
                        self.assertEqual(sample["completion_nfe"], 192)
                        if constant:
                            self.assertEqual(sample["verifier_calls"], 0)
                            self.assertGreater(sample["constant_score_assignments"], 0)
                        else:
                            self.assertGreater(sample["verifier_calls"], 0)
                            self.assertEqual(sample["constant_score_assignments"], 0)

    def test_verifier_training_uses_train_ids_and_block_prefixes(self):
        rows = [{"question": "What is two plus two?", "answer": "2 + 2 = 4 #### 4"}]
        records = list(records_from_train(rows, FakeTokenizer(), length=256))
        self.assertTrue(records)
        self.assertTrue(all(row["id"] == "gsm8k-train-0" for row in records))
        self.assertTrue(all("answer" not in row and "target_answer" not in row for row in records))
        self.assertIn(0.875, [row["mask_fraction"] for row in records])
        self.assertIn("\\boxed{4}", next(row["partial_text"] for row in records
                                           if row["label"] == 1 and row["mask_fraction"] == 0))

    def test_verifier_counts_calls_by_sample(self):
        checkpoint = {"weights": [0.0] * DIM, "train_split": "train"}
        verifier = LearnedVerifier(checkpoint)

        class Harness:
            mask_id = 4
            tokenizer = FakeTokenizer()

        verifier.values([{"id": "a", "question": "x"}, {"id": "b", "question": "y"}],
                        [[65, 4], [66, 4]], Harness())
        self.assertEqual(verifier.calls_by_id, {"a": 1, "b": 1})


if __name__ == "__main__":
    unittest.main()
