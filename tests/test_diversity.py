import importlib
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.algorithms.config import bon_mmr_config, diffusion_baseline_config, value_guidance_config
from src.algorithms.diversity import MoleculeArchive, gumbel_top_k
from src.algorithms.vgr import sample_vgr
from src.qm9.harness import QM9MdlmHarness, sample_mdlm


class ConstantModel:
    def __init__(self):
        self.evaluations = 0

    def __call__(self, input_ids, **kwargs):
        self.evaluations += len(input_ids)
        scores = torch.tensor([-math.inf, math.log(0.8), math.log(0.2)])
        return SimpleNamespace(logits=scores.expand(*input_ids.shape, 3))


class TemperatureTests(unittest.TestCase):
    def test_temperature_changes_the_clean_token_distribution(self):
        for temperature, expected in ((0.0, 1.0), (1.0, 0.8), (2.0, 2 / 3)):
            with self.subTest(temperature=temperature):
                torch.manual_seed(51)
                states, counts = sample_mdlm(ConstantModel(), 6000, 1, 1, "cpu", False, 0,
                                             temperature=temperature, return_counts=True)
                values = states[states != 0]
                self.assertAlmostEqual(float((values == 1).float().mean()), expected, delta=0.025)
                self.assertTrue(all(count == 1 for count in counts))

    def test_cache_hits_do_not_count_as_model_evaluations(self):
        model = ConstantModel()
        unchanged = torch.zeros((1, 2), dtype=torch.long)
        completed = torch.ones((1, 2), dtype=torch.long)
        with patch("src.qm9.harness.sample_categorical", side_effect=[unchanged] * 3 + [completed]):
            states, counts = sample_mdlm(model, 1, 2, 4, "cpu", False, 0, return_counts=True)
        self.assertEqual(counts, [1])
        self.assertEqual(model.evaluations, 1)
        self.assertTrue(torch.equal(states, completed))

    def test_native_proposal_api_counts_nfe_and_censors_unfinished_states(self):
        harness = QM9MdlmHarness.__new__(QM9MdlmHarness)
        harness.model = ConstantModel()
        harness.device, harness.use_bf16, harness.mask_id, harness.max_length = "cpu", False, 0, 2
        harness.tokenizer = SimpleNamespace(batch_decode=lambda states: ["CC" for _ in states])
        with patch("src.qm9.harness.sample_categorical", return_value=torch.zeros((2, 2), dtype=torch.long)):
            samples = harness.generate_batch_with_stats(["", ""], max_new_tokens=2, steps=4)
        self.assertTrue(all(sample["output"] == "" for sample in samples))
        self.assertTrue(all(sample["stats"]["budget_exhausted"] for sample in samples))
        self.assertEqual(sum(sample["stats"]["nfe"] for sample in samples), harness.model.evaluations)

    def test_snapshot_api_and_invalid_temperatures(self):
        result = sample_mdlm(ConstantModel(), 2, 3, 4, "cpu", False, 0, snapshots_per_rollout=2)
        self.assertEqual(len(result), 3)
        self.assertEqual(tuple(result[1].shape), (2, 2, 3))
        for temperature in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                sample_mdlm(ConstantModel(), 1, 2, 2, "cpu", False, 0, temperature=temperature)


class WithoutReplacementTests(unittest.TestCase):
    def test_unique_support_and_greedy_limit(self):
        scores = torch.tensor([100.0, 2.0, 1.0, -math.inf])
        self.assertEqual(gumbel_top_k(scores, 10, temperature=0, mask_id=0), [1, 2])
        for _ in range(20):
            chosen = gumbel_top_k(scores, 10, mask_id=0)
            self.assertEqual(set(chosen), {1, 2})
            self.assertEqual(len(chosen), len(set(chosen)))
        self.assertEqual(gumbel_top_k(scores, 0), [])

    def test_ordered_pair_distribution_matches_without_replacement(self):
        torch.manual_seed(9)
        probabilities = torch.tensor([0.5, 0.3, 0.2])
        first = [0, 0, 0]
        pair = 0
        n = 6000
        for _ in range(n):
            sample = gumbel_top_k(probabilities.log(), 2)
            self.assertNotEqual(sample[0], sample[1])
            first[sample[0]] += 1
            pair += int(sample == [0, 1])
        for idx, expected in enumerate(probabilities):
            self.assertAlmostEqual(first[idx] / n, float(expected), delta=0.03)
        self.assertAlmostEqual(pair / n, 0.5 * 0.3 / (1 - 0.5), delta=0.03)

    def test_vgr_swr_has_no_duplicate_candidates_at_matched_model_cost(self):
        class Harness:
            mask_id = 0
            def logits_batch(self, prompts, states):
                scores = torch.tensor([-math.inf, math.log(0.9)] + [math.log(0.1 / 8)] * 8)
                return scores.expand(len(states), len(states[0]), -1)
            def decode_state(self, state):
                return str(state)
        task = SimpleNamespace(default_length=lambda e: 3, make_prompt=lambda e: "",
                               initial_state=lambda e, h: [0, 0, 0], reward=lambda e, text: 1.0)
        results = []
        for method in ("VGR", "VGR-SWR"):
            torch.manual_seed(3)
            cfg = value_guidance_config({"algorithms": {"value_guidance": {"L_f": 3, "K": 8}}}, method)
            results.append(sample_vgr(Harness(), task, [{}], config=cfg)[0])
        self.assertEqual([row["stats"]["nfe"] for row in results], [3, 3])
        self.assertEqual([row["stats"]["candidate_proposals"] for row in results], [48, 48])
        self.assertGreater(results[0]["stats"]["candidate_duplicates"], 0)
        self.assertEqual(results[1]["stats"]["candidate_duplicates"], 0)
        self.assertNotIn(0, results[1]["state"])


def molecule_row(smiles, qed=0.8, passed=True, valid=True):
    from rdkit import Chem

    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(smiles)) if valid else ""
    return {"output": smiles, "canonical_smiles": canonical, "qed": qed,
            "valid": valid, "pass95": passed and valid,
            "reward": float(passed and valid), "stats": {"nfe": 1}}


class ArchiveTests(unittest.TestCase):
    def test_canonical_duplicates_are_removed_before_ranking(self):
        archive = MoleculeArchive()
        selected = archive.select([molecule_row("CCO"), molecule_row("OCC")])
        self.assertEqual(selected["selection"]["eligible_unique_candidates"], 1)
        self.assertEqual(len(archive.seen), 1)
        duplicate = archive.select([molecule_row("OCC")])
        self.assertTrue(duplicate["selection"]["archive_duplicate"])
        self.assertEqual(len(archive.seen), 1)

    def test_unseen_pass95_is_preferred_and_memory_survives_eviction(self):
        archive = MoleculeArchive(mmr_lambda=1, capacity=1)
        archive.select([molecule_row("CCO")])
        archive.select([molecule_row("c1ccccc1")])
        selected = archive.select([molecule_row("CCO", qed=0.99), molecule_row("CCN", qed=0.6)])
        self.assertEqual(selected["canonical_smiles"], "CCN")
        self.assertEqual(len(archive.fingerprints), 1)
        self.assertEqual(len(archive.seen), 3)

    def test_lambda_controls_quality_similarity_tradeoff(self):
        for weight, expected in ((0, "c1ccccc1"), (1, "CCCO")):
            with self.subTest(weight=weight):
                archive = MoleculeArchive(mmr_lambda=weight)
                archive.select([molecule_row("CCO")])
                selected = archive.select([molecule_row("CCCO", qed=0.99), molecule_row("c1ccccc1", qed=0.6)])
                self.assertEqual(selected["canonical_smiles"], expected)

    def test_no_pass95_candidate_uses_a_finite_valid_fallback(self):
        archive = MoleculeArchive()
        selected = archive.select([molecule_row("", valid=False, passed=False), molecule_row("C", qed=0.3, passed=False)])
        self.assertTrue(selected["valid"])
        self.assertTrue(selected["selection"]["pass95_pool_empty"])
        self.assertIsNone(selected["selection"]["mmr_score"])
        self.assertEqual(len(archive.seen), 0)


class IntegrationTests(unittest.TestCase):
    def test_config_validation(self):
        self.assertEqual(diffusion_baseline_config({}, "Temperature")["temperature"], 1)
        self.assertEqual(bon_mmr_config({})["N"], 16)
        for values in ({"mmr_lambda": 1.1}, {"archive_size": -1}, {"N": 0}, {"temperature": math.nan}, {"unknown": 3}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                bon_mmr_config({"algorithms": {"BoN-MMR": values}})

    def test_native_nfe_and_archive_are_global_across_candidate_batches(self):
        from src.qm9 import task, utils
        with patch.dict(sys.modules, {"utils": utils}):
            inference = importlib.import_module("src.qm9.inference")
        class Harness:
            def __init__(self):
                self.index = 0
                self.spent = 0
            def generate_batch_with_stats(self, prompts, **kwargs):
                texts = ["CCO", "CCN", "CCC", "CCO", "c1ccccc1", "CCCl"]
                samples = []
                for _ in prompts:
                    cost = self.index % 3 + 1
                    samples.append({"output": texts[self.index], "state": None,
                                    "stats": {"nfe": cost, "forward": cost, "steps": 4}})
                    self.index += 1
                    self.spent += cost
                return samples
        examples = [{"id": i, "length": 2} for i in range(2)]
        with patch.object(task, "REWARD_THRESHOLD", 0):
            harness = Harness()
            rows = inference.run_bon_mmr(task, harness, examples, {"generation": {"batch_size": 2},
                                        "algorithms": {"BoN-MMR": {"N": 3}}}, rank=1)
            self.assertEqual([row["stats"]["nfe"] for row in rows], [6, 6])
            self.assertEqual(harness.spent, 12)
            self.assertNotEqual(rows[0]["canonical_smiles"], rows[1]["canonical_smiles"])
            self.assertEqual(rows[1]["selection"]["archive_unique_size"], 2)
            harness = Harness()
            bon = inference.run_bon(task, harness, examples, {"generation": {"batch_size": 2},
                                     "algorithms": {"BoN": {"N": 3}}}, rank=1)
            self.assertEqual([row["stats"]["nfe"] for row in bon], [6, 6])
            self.assertEqual(sum(row["stats"]["nfe"] for row in bon), harness.spent)


if __name__ == "__main__":
    unittest.main()
