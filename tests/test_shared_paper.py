import sys
import types
import unittest
from unittest.mock import patch

import torch

from src.text_generation.shared_paper import generate_remdm_loop


class SharedPaperTests(unittest.TestCase):
    def test_feedback_baselines_use_the_shared_samplers(self):
        from src.text_generation.paper_feedback import _generate_arm

        model = types.SimpleNamespace(device="cpu")
        harness = types.SimpleNamespace(model=model, mask_id=126336)
        batch = {"input_ids": torch.ones((2, 5), dtype=torch.long),
                 "attention_mask": torch.ones((2, 5), dtype=torch.long)}
        tokens = torch.ones((2, 256), dtype=torch.long)
        tlc = types.ModuleType("common.generation.generation")

        def generate_unified(**options):
            self.assertIs(options["model"], model)
            self.assertEqual(options["remasking"], "TLC")
            self.assertIsNone(options["steps"])
            self.assertEqual(options["temperature_pos"], 1.0)
            self.assertEqual(options["temperature"], 0.8)
            return types.SimpleNamespace(sequences=tokens, steps_taken=torch.tensor([256, 256]))

        tlc.generate_unified = generate_unified
        with patch.dict(sys.modules, {"common.generation.generation": tlc}):
            _, stats = _generate_arm("Feedback-TLC", harness, batch, None, 0)
        self.assertEqual(stats, [{"model_nfe": 256, "verifier_calls": 0}] * 2)

        with patch("src.text_generation.shared_paper.generate_remdm_loop",
                   return_value=(tokens, 512)) as remdm:
            _, stats = _generate_arm("Feedback-ReMDM-Loop", harness, batch, None, 0)
        remdm.assert_called_once_with(model, batch["input_ids"], batch["attention_mask"],
                                     gen_length=256, block_length=32, temperature=0.8, mask_id=126336)
        self.assertEqual(stats, [{"model_nfe": 512, "verifier_calls": 0}] * 2)

    def test_remdm_loop_handles_a_full_batch(self):
        class FakeModel:
            dtype = torch.float32

            def __call__(self, state, attention_mask):
                logits = torch.full((*state.shape, 3), -10.0)
                logits[..., 1] = 10.0
                return types.SimpleNamespace(logits=logits)

        common = types.ModuleType("common")
        generation_package = types.ModuleType("common.generation")
        generation = types.ModuleType("common.generation.generation")
        generation.add_gumbel_noise = lambda logits, temperature: logits
        modules = {
            "common": common,
            "common.generation": generation_package,
            "common.generation.generation": generation,
        }
        with patch.dict(sys.modules, modules):
            tokens, nfe = generate_remdm_loop(
                FakeModel(), torch.tensor([[2, 2], [2, 2]]),
                torch.ones((2, 2)), gen_length=32, block_length=32, mask_id=0,
            )
        self.assertEqual(tuple(tokens.shape), (2, 32))
        self.assertTrue(tokens.eq(1).all())
        self.assertEqual(nfe, 64)


if __name__ == "__main__":
    unittest.main()
