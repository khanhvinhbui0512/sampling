import math
import sys
import unittest
from unittest.mock import patch

import torch

from src.algorithms.config import ALGORITHMS, apply_budget_overrides, tree_backtrack_config
from src.algorithms.tree_backtrack import sample_tree_backtrack


class Harness:
    mask_id = 0

    def __init__(self, token_logits=(-math.inf, 0.0, 0.0)):
        self.token_logits = token_logits
        self.calls = []

    def logits_batch(self, prompts, states):
        self.calls.extend(tuple(state) for state in states)
        return torch.tensor(self.token_logits).expand(len(states), len(states[0]), -1)

    def decode_state(self, state):
        return "".join("_ABC"[token] for token in state)


class Task:
    @staticmethod
    def initial_state(example, harness):
        return example.get("initial_state", (0, 0, 0))

    @staticmethod
    def default_length(example):
        return len(Task.initial_state(example, None))

    @staticmethod
    def make_prompt(example):
        return example.get("prompt", "")

    @staticmethod
    def smc_context_key(example, harness):
        return example.get("goal", "all")

    @staticmethod
    def decode_state(state, harness):
        return harness.decode_state(state)

    @staticmethod
    def row_info(example, text):
        passed = bool(text) and example.get("goal", "all") in ("all", text)
        return {"valid": bool(text), "canonical_smiles": text, "pass95": passed,
                "reward": float(passed), "qed": 0.8 if passed else 0.1}


class Verifier:
    def __init__(self, scores=None, default=1.0):
        self.scores = scores or {}
        self.default = default
        self.batches = []

    def values(self, examples, states, harness):
        states = list(map(tuple, states))
        self.batches.append(states)
        return [self.scores.get(state, self.default) for state in states]


class TreeBacktrackTests(unittest.TestCase):
    def test_entire_binary_tree_costs_and_cache_ablation_trajectory(self):
        # Eight leaves, seven internal nodes and fifteen verifier states.
        runs = []
        for cache in (True, False):
            torch.manual_seed(31)
            harness, verifier = Harness(), Verifier()
            samples = sample_tree_backtrack(harness, Task, [{}] * 9, verifier, {"cache": cache})
            stats = [sample["stats"] for sample in samples]
            outputs = [sample["output"] for sample in samples]
            self.assertEqual(len(set(outputs[:8])), 8)
            self.assertEqual(outputs[-1], "")
            self.assertTrue(stats[-1]["exhausted"])
            self.assertEqual(stats[-1]["nfe"] + stats[-1]["verifier_nfe"], 0)
            self.assertEqual(sum(s["nfe"] for s in stats), len(harness.calls))
            self.assertEqual(sum(s["verifier_nfe"] for s in stats), sum(map(len, verifier.batches)))
            self.assertEqual(sum(s["verifier_batches"] for s in stats), len(verifier.batches))
            self.assertTrue(all(s["cache_hits"] == s["model_cache_hits"] + s["verifier_cache_hits"] for s in stats))
            self.assertEqual(stats[0]["nfe"], 3)
            self.assertEqual(len(harness.calls), 7 if cache else 24)
            if cache:
                self.assertEqual(sum(map(len, verifier.batches)), 15)
                self.assertEqual(sum(s["model_cache_hits"] for s in stats), 17)
                self.assertGreater(sum(s["verifier_cache_hits"] for s in stats), 0)
            else:
                self.assertEqual(sum(s["cache_hits"] for s in stats), 0)
            runs.append(outputs)
        self.assertEqual(*runs)

    def test_confident_position_is_revealed_first_and_fixed_tokens_survive(self):
        class PositionHarness(Harness):
            def logits_batch(self, prompts, states):
                scores = super().logits_batch(prompts, states).clone()
                scores[:, 2, 2] = -math.inf
                return scores

        harness = PositionHarness()
        sample = sample_tree_backtrack(harness, Task, [{"initial_state": [2, 0, 0]}], Verifier())[0]
        self.assertEqual(harness.calls, [(2, 0, 0), (2, 0, 1)])
        self.assertEqual(sample["state"][0], 2)

    def test_forward_choice_weights_the_base_probability_by_value_once(self):
        harness = Harness((-math.inf, math.log(0.75), math.log(0.25)))
        verifier = Verifier({(1,): 0.25, (2,): 0.75})

        def choose_second(probabilities, count):
            self.assertEqual(count, 1)
            torch.testing.assert_close(probabilities, probabilities.new_tensor([0.5, 0.5]))
            return torch.tensor([1])

        with patch("src.algorithms.tree_backtrack.torch.multinomial", side_effect=choose_second):
            sample = sample_tree_backtrack(harness, Task, [{"initial_state": [0]}], verifier)[0]
        self.assertEqual(sample["output"], "B")
        self.assertEqual(sample["stats"]["verifier_nfe"], 3)

    def test_drawdown_remasks_two_tokens_to_the_higher_value_ancestor(self):
        scores = {(0, 0, 0, 0): 0.2, (1, 0, 0, 0): 0.8,
                  (1, 1, 0, 0): 0.7, (1, 1, 1, 0): 0.1}
        for backtracking in (True, False):
            sample = sample_tree_backtrack(
                Harness(), Task, [{"initial_state": [0] * 4}], Verifier(scores),
                {"shortlist": 1, "backtracking": backtracking},
            )[0]
            s = sample["stats"]
            self.assertEqual(sample["output"], "ABAA" if backtracking else "AAAA")
            self.assertEqual(s["backward"], int(backtracking))
            self.assertEqual(s["partial_backtracks"], int(backtracking))
            self.assertEqual(s["remasked_tokens"], 2 if backtracking else 0)
            self.assertEqual(s["steps"], s["forward"] + s["backward"])

    def test_last_moves_go_to_a_reachable_leaf(self):
        # A tempting rollback after two reveals cannot refill three masks
        # within this four-move cap. The current branch can still finish.
        verifier = Verifier({(1, 1, 0, 0): 0.01})
        sample = sample_tree_backtrack(
            Harness(), Task, [{"initial_state": [0] * 4}], verifier,
            {"shortlist": 1, "max_steps_multiplier": 1},
        )[0]
        self.assertEqual(sample["output"], "AAAA")
        self.assertEqual(sample["stats"]["steps"], 4)
        self.assertEqual(sample["stats"]["backward"], 0)

    def test_aliases_exhaust_real_molecular_identities_and_runner_keeps_cost(self):
        from src.qm9 import task as qm9_task, utils
        with patch.dict(sys.modules, {"utils": utils}):
            from src.qm9.inference import run_tree_backtrack

        class SmilesHarness(Harness):
            def decode_state(self, state):
                return ("", "OCC", "CCO", "CCN")[state[0]]

        examples = [{"length": 1, "id": i} for i in range(3)]
        with patch.object(qm9_task, "REWARD_THRESHOLD", 0.0):
            def run(exclusion):
                harness = SmilesHarness((-math.inf, 0.0, 0.0, 0.0))
                cfg = {"algorithms": {"Tree-Backtrack": {"shortlist": 1, "exclusion": exclusion}}}
                return run_tree_backtrack(qm9_task, harness, Verifier(), examples, cfg)

            full = run(True)
            repeated = run(False)
        self.assertEqual([r["canonical_smiles"] for r in full], ["CCO", "CCN", ""])
        self.assertEqual([r["output"] for r in repeated], ["OCC"] * 3)
        self.assertEqual([r["example"]["id"] for r in full], [0, 1, 2])
        self.assertEqual(full[1]["stats"]["canonical_duplicates"], 1)
        self.assertEqual(full[1]["stats"]["scorer_evaluations"], 2)
        self.assertEqual(full[1]["stats"]["backward"], 1)
        self.assertEqual(full[1]["stats"]["nfe"], 0)
        self.assertTrue(full[1]["pass95"])
        self.assertFalse(full[-1]["valid"])
        self.assertTrue(full[-1]["stats"]["exhausted"])

    def test_nonpassing_and_invalid_leaves_consume_work(self):
        examples = [{"initial_state": [0, 0], "goal": "never"}] * 2
        samples = sample_tree_backtrack(Harness(), Task, examples, Verifier(),
                                        {"shortlist": 1, "max_steps_multiplier": 1})
        self.assertEqual([s["output"] for s in samples], ["AA", "AB"])
        for sample in samples:
            self.assertFalse(sample["info"]["pass95"])
            self.assertTrue(sample["stats"]["budget_exhausted"])
            self.assertEqual(sample["stats"]["scorer_evaluations"], 1)

        class Invalid(Task):
            @staticmethod
            def row_info(example, text):
                return {"valid": False, "canonical_smiles": "", "pass95": False}

        samples = sample_tree_backtrack(Harness(), Invalid, examples[:1], Verifier(),
                                        {"shortlist": 1, "max_steps_multiplier": 1})
        self.assertEqual(samples[0]["output"], "")
        self.assertIsNone(samples[0]["state"])
        self.assertEqual(samples[0]["stats"]["invalid_leaves"], 1)
        self.assertEqual(samples[0]["stats"]["nfe"], 2)

    def test_context_prompt_and_initial_state_isolate_trees(self):
        examples = [{"initial_state": [0]}, {"initial_state": [0], "prompt": "other"},
                    {"initial_state": [0], "goal": "A"}, {"initial_state": [2, 0]}, {"initial_state": [0]}]
        samples = sample_tree_backtrack(Harness(), Task, examples, Verifier(), {"shortlist": 1})
        self.assertEqual([s["output"] for s in samples], ["A", "A", "A", "BA", "B"])
        self.assertEqual([s["stats"]["nfe"] for s in samples], [1, 1, 1, 1, 0])
        with patch.object(Task, "smc_context_key", None):
            separate = sample_tree_backtrack(Harness(), Task, [examples[0]] * 2, Verifier(), {"shortlist": 1})
        self.assertEqual([s["output"] for s in separate], ["A", "A"])

    def test_already_complete_root_requires_only_the_exact_scorer(self):
        harness, verifier = Harness(), Verifier()
        samples = sample_tree_backtrack(harness, Task, [{"initial_state": [1]}] * 2, verifier)
        self.assertEqual([s["output"] for s in samples], ["A", ""])
        self.assertEqual([s["stats"]["scorer_evaluations"] for s in samples], [1, 0])
        self.assertFalse(harness.calls or verifier.batches)

    def test_config_and_model_contracts(self):
        self.assertIn("Tree-Backtrack", ALGORITHMS)
        config = {}
        apply_budget_overrides(config, "Tree-Backtrack", max_steps_multiplier=5)
        self.assertEqual(tree_backtrack_config(config)["max_steps_multiplier"], 5)
        for options in ({"shortlist": 0}, {"temperature": math.nan}, {"drop_ratio": 1.1},
                        {"cache": "false"}, {"backtracking": 1}, {"wrong": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tree_backtrack_config({"algorithms": {"Tree-Backtrack": options}})
        with self.assertRaisesRegex(ValueError, "verifier"):
            sample_tree_backtrack(Harness(), Task, [{}])
        with self.assertRaisesRegex(ValueError, "finite"):
            sample_tree_backtrack(Harness(), Task, [{}], Verifier(default=math.nan))
        with self.assertRaisesRegex(ValueError, "non-mask"):
            sample_tree_backtrack(Harness((0.0, -math.inf)), Task, [{}], Verifier())
        self.assertEqual(sample_tree_backtrack(Harness(), Task, []), [])


if __name__ == "__main__":
    unittest.main()
