import json
import math
import random
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.algorithms.config import ALGORITHMS, apply_budget_overrides, tree_backtrack_config
from src.algorithms.tree_backtrack import iter_tree_samples, sample_tree_backtrack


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
            samples = sample_tree_backtrack(harness, Task, [{}] * 9, verifier, {"cache": cache, "backtracking": True})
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
        sample = sample_tree_backtrack(harness, Task, [{"initial_state": [2, 0, 0]}], Verifier(),
                                       {"reveal_policy": "confidence"})[0]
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
        self.assertEqual(sample["stats"]["verifier_nfe"], 2)

    def test_prefix_preserves_eos_and_pad_mass_below_shortlist(self):
        class PositionHarness(Harness):
            tokenizer = SimpleNamespace(eos_token_id=None, sep_token="<eos>", sep_token_id=1, pad_token_id=3)

            def logits_batch(self, prompts, states):
                scores = super().logits_batch(prompts, states).clone()
                scores[:, 2, 4] = 50  # An almost certain atom far to the right.
                return scores

            def decode_state(self, state):
                return str(state)

        harness = PositionHarness((-math.inf, math.log(.10), math.log(.30), math.log(.05), math.log(.55)))
        example = {"initial_state": [4, 0, 0, 4]}
        verifier = Verifier({(4, 1, 3, 4): 0.0001, (4, 3, 0, 4): 1000.0})

        def choose_eos(probs, count):
            torch.testing.assert_close(probs, probs.new_tensor([.85, .10, .05]))
            return torch.tensor([1])

        with patch("src.algorithms.tree_backtrack.torch.multinomial", side_effect=choose_eos):
            sample = sample_tree_backtrack(harness, Task, [example], verifier, {"shortlist": 1})[0]
        self.assertEqual(harness.calls, [(4, 0, 0, 4)])
        self.assertEqual(sample["state"], [4, 1, 3, 4])
        self.assertEqual(sample["stats"]["first_eos_position"], 1)
        self.assertEqual(sample["stats"]["eos_reveal_step"], 1)
        self.assertEqual(sample["stats"]["suffix_reveals"], 0)
        self.assertEqual(sample["stats"]["verifier_nfe"], 1)

    def test_pad_and_unrelated_sep_continue_and_existing_eos_preserves_prefix(self):
        harness = Harness((-math.inf, 0, -math.inf, -math.inf))
        harness.tokenizer = SimpleNamespace(eos_token_id=None, sep_token="<sep>", sep_token_id=1, pad_token_id=3)
        harness.eos_id = 1  # The harness falls back to any SEP. Only literal <eos> truncates QM9.
        example = {"initial_state": [3, 0, 0]}
        sample = sample_tree_backtrack(harness, Task, [example], Verifier())[0]
        self.assertEqual(sample["state"], [3, 1, 1])
        self.assertIsNone(sample["stats"]["first_eos_position"])
        harness.tokenizer.sep_token = "<eos>"
        harness.token_logits = (-math.inf, -math.inf, -math.inf, 0)
        sample = sample_tree_backtrack(harness, Task, [{"initial_state": [0, 0, 1, 0]}], Verifier())[0]
        self.assertEqual(sample["state"], [3, 3, 1, 3])
        self.assertEqual(sample["stats"]["forward"], 2)

    def test_drawdown_remasks_two_tokens_to_the_higher_value_ancestor(self):
        scores = {(0, 0, 0, 0): 0.2, (1, 0, 0, 0): 0.8,
                  (1, 1, 0, 0): 0.7, (1, 1, 1, 0): 0.1}
        for backtracking, trigger in ((True, "drawdown"), (True, "terminal"), (False, "drawdown")):
            sample = sample_tree_backtrack(
                Harness(), Task, [{"initial_state": [0] * 4}], Verifier(scores),
                {"shortlist": 1, "backtracking": backtracking, "backtrack_trigger": trigger},
            )[0]
            s = sample["stats"]
            repaired = backtracking and trigger == "drawdown"
            self.assertEqual(sample["output"], "ABAA" if repaired else "AAAA")
            self.assertEqual(s["backward"], int(repaired))
            self.assertEqual(s["partial_backtracks"], int(repaired))
            self.assertEqual(s["remasked_tokens"], 2 if repaired else 0)
            self.assertEqual(s["steps"], s["forward"] + s["backward"])

    def test_last_moves_go_to_a_reachable_leaf(self):
        # A tempting rollback after two reveals cannot refill three masks
        # within this four-move cap. The current branch can still finish.
        verifier = Verifier({(1, 1, 0, 0): 0.01})
        sample = sample_tree_backtrack(
            Harness(), Task, [{"initial_state": [0] * 4}], verifier,
            {"shortlist": 1, "max_steps_multiplier": 1, "backtracking": True, "backtrack_trigger": "drawdown"},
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
                cfg = {"algorithms": {"Tree-Backtrack": {"shortlist": 1, "exclusion": exclusion, "backtracking": True}}}
                return run_tree_backtrack(qm9_task, harness, Verifier(), examples, cfg)

            full = run(True)
            repeated = run(False)
        self.assertEqual([r["canonical_smiles"] for r in full], ["CCO", "CCN", ""])
        self.assertEqual([r["output"] for r in repeated], ["OCC"] * 3)
        self.assertEqual([r["example"]["id"] for r in full], [0, 1, 2])
        self.assertEqual(full[1]["stats"]["canonical_duplicates"], 1)
        self.assertEqual(full[1]["stats"]["scorer_evaluations"], 2)
        self.assertEqual(full[1]["stats"]["backward"], 1)
        self.assertEqual(full[1]["stats"]["partial_backtracks"], 0)
        self.assertEqual(full[1]["heavy_atoms"], 3)
        self.assertIsNone(full[-1]["heavy_atoms"])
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
        self.assertFalse(tree_backtrack_config(config)["backtracking"])
        apply_budget_overrides(config, "Tree-Backtrack", max_steps_multiplier=5)
        self.assertEqual(tree_backtrack_config(config)["max_steps_multiplier"], 5)
        for options in ({"shortlist": 0}, {"temperature": math.nan}, {"drop_ratio": 1.1},
                        {"cache": "false"}, {"backtracking": 1}, {"reveal_policy": "unknown"},
                        {"backtrack_trigger": "unknown"}, {"wrong": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tree_backtrack_config({"algorithms": {"Tree-Backtrack": options}})
        with self.assertRaisesRegex(ValueError, "verifier"):
            sample_tree_backtrack(Harness(), Task, [{}])
        with self.assertRaisesRegex(ValueError, "finite"):
            sample_tree_backtrack(Harness(), Task, [{}], Verifier(default=math.nan))
        with self.assertRaisesRegex(ValueError, "non-mask"):
            sample_tree_backtrack(Harness((0.0, -math.inf)), Task, [{}], Verifier())
        self.assertEqual(sample_tree_backtrack(Harness(), Task, []), [])


class AnytimeTreeTests(unittest.TestCase):
    def test_paid_batches_at_every_yield_and_exact_per_slot_caps(self):
        class BatchedHarness(Harness):
            def logits_batch(self, prompts, states):
                widths.append(len(states))
                return super().logits_batch(prompts, states)

        random.seed(37)
        widths = []
        h, v = BatchedHarness(), Verifier()
        examples = [{"initial_state": [0] * 4}] * 5
        by_slot = [0] * len(examples)
        outputs, ends = [], []
        model = verifier = 0
        for s in iter_tree_samples(h, Task, examples, v, {"budget": 4, "frontier_batch_size": 3}):
            stats = s["stats"]
            by_slot[s["slot"]] += stats["nfe"]
            model += stats["nfe"]
            verifier += stats["verifier_nfe"]
            self.assertEqual((model, verifier), (len(h.calls), sum(map(len, v.batches))))
            if stats["tree_event"] == "pass":
                outputs.append(s["output"])
            else:
                ends.append(stats)
        self.assertEqual(by_slot, [4, 4, 4, 3, 0])
        self.assertEqual(len(set(outputs)), 16)
        self.assertEqual(len(outputs), 16)
        self.assertEqual(len(set(h.calls)), 15)
        self.assertEqual(verifier, 14)
        self.assertGreater(max(widths), 1)
        self.assertLessEqual(max(widths), 3)
        self.assertEqual(sum(s["model_batches"] for s in ends), len(widths))
        self.assertEqual(sum(s["verifier_batches"] for s in ends), len(v.batches))
        self.assertEqual([s["exhausted"] for s in ends], [False, False, False, True, True])

    def test_value_priority_and_unsuccessful_tail_charged_in_order(self):
        h, v = Harness(), Verifier({(1, 0): 1e-8})
        with patch("src.algorithms.tree_backtrack.random.expovariate", return_value=1.0):
            rows = sample_tree_backtrack(h, Task, [{"goal": "BA", "initial_state": [0, 0]}], v, {"budget": 3})
        self.assertEqual(h.calls, [(0, 0), (2, 0), (1, 0)])
        self.assertEqual([s["output"] for s in rows], ["BA", ""])
        self.assertEqual([(s["stats"]["nfe"], s["stats"]["verifier_nfe"]) for s in rows], [(2, 2), (1, 0)])
        self.assertEqual(rows[-1]["stats"]["scorer_evaluations"], 4)

    def test_budget_one_resumes_prefix_and_respects_context_isolation(self):
        h = Harness()
        examples = [{"initial_state": [1, 0, 0], "prompt": prompt} for prompt in ("x", "y", "x")]
        rows = sample_tree_backtrack(h, Task, examples, Verifier(), {"budget": 1, "shortlist": 1})
        self.assertEqual(h.calls, [(1, 0, 0), (1, 0, 0), (1, 1, 0)])
        self.assertEqual([(s["slot"], s["output"]) for s in rows], [(0, ""), (1, ""), (2, "AAA"), (2, "")])
        rows = sample_tree_backtrack(h, Task, [{"initial_state": [1]}] * 2, Verifier(), {"budget": 1})
        self.assertEqual([s["output"] for s in rows], ["A", "", ""])
        self.assertEqual([s["stats"]["nfe"] for s in rows], [0, 0, 0])

    def test_low_rank_eos_finishes_suffix_pad_continues(self):
        h = Harness((-math.inf, 0.0, -2.0, -30.0))
        h.tokenizer = SimpleNamespace(eos_token_id=None, sep_token="<eos>", sep_token_id=3, pad_token_id=2)
        rows = sample_tree_backtrack(h, Task, [{"initial_state": [0, 0, 1]}], Verifier(),
                                     {"budget": 8, "shortlist": 1})
        self.assertEqual(set(h.calls), {(0, 0, 1), (1, 0, 1), (2, 0, 1)})
        states = [s["state"] for s in rows if s["state"] is not None]
        self.assertIn((3, 2, 1), states)
        self.assertIn((2, 3, 1), states)
        self.assertTrue(all(state[-1] == 1 for state in states))

    def test_qm9_ledger_aliases_unfiltered_sizes_and_summary(self):
        from jobs.summarize_tree_round3 import summarize_run
        from src.qm9 import task, utils
        with patch.dict(sys.modules, {"utils": utils}):
            from src.qm9.inference import run_tree_backtrack

        class SmilesHarness(Harness):
            eos_id = 5

            def decode_state(self, state):
                return ("", "OCC", "CCO", "C" * 10, "C", "")[state[0]]

        cfg = {"algorithms": {"Tree-Backtrack": {"budget": 32}}}
        examples = [{"id": f"qm9-val-{i}", "length": 1} for i in range(2)]
        # Methane is a valid nonpass at this threshold. Ethanol and decane pass.
        with TemporaryDirectory() as directory, patch.object(task, "REWARD_THRESHOLD", 0.4):
            ledger = Path(directory) / "tree.jsonl"
            rows = run_tree_backtrack(task, SmilesHarness((-math.inf,) + (0.0,) * 5), Verifier(), examples, cfg, ledger)
            persisted = [json.loads(line) for line in ledger.read_text().splitlines()]
            self.assertEqual(json.loads(json.dumps(rows)), persisted)
        self.assertEqual([r["heavy_atoms"] for r in rows], [3, 10, None, None])
        self.assertEqual([r["stats"]["nfe"] for r in rows], [1, 0, 0, 0])
        metrics = dict(algorithm="Tree-Backtrack", sampler_config=tree_backtrack_config(cfg), seed=1,
                       num_samples=2, num_slots=2, num_records=4, total_model_nfe=1, verifier_evaluations=0,
                       verifier_nfe=0, sampling_seconds=1, unique_valid_pass95=2, u95_le9=1, model_batches=1,
                       verifier_batches=0, scorer_evaluations=5, canonical_duplicates=1, invalid_leaves=1)
        summary, curve = summarize_run("tree_b32", persisted, metrics, 1, 2, 32)
        self.assertEqual(summary["heavy_atom_histogram_valid_scored_leaves"], '{"1": 1, "3": 2, "10": 1}')
        self.assertEqual(curve.prefix("model", 1), (1, 2, 1))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize_run("tree_b32", rows[:-1], metrics, 1, 2, 32)
        persisted[0]["stats"]["nfe"] = 0
        with self.assertRaisesRegex(ValueError, "model row charges"):
            summarize_run("tree_b32", persisted, metrics, 1, 2, 32)

    def test_frontier_config_validation(self):
        for options in ({"budget": 0}, {"budget": True}, {"frontier_batch_size": -1},
                        {"frontier_temperature": math.inf}, {"budget": 2, "exclusion": False},
                        {"budget": 2, "cache": False}, {"budget": 2, "backtracking": True},
                        {"budget": 2, "reveal_policy": "confidence"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                tree_backtrack_config({"algorithms": {"Tree-Backtrack": options}})


class VerifierLoggingTests(unittest.TestCase):
    def test_guided_logging_preserves_batches_rows_and_rng(self):
        from src.qm9 import utils
        with patch.dict(sys.modules, {"utils": utils}):
            from src.qm9 import inference

        class GuidedTask(Task):
            @staticmethod
            def reward(example, text):
                return float("B" in text)

        class RecordingVerifier(Verifier):
            def __init__(self):
                super().__init__()
                self.owners = []

            def values(self, examples, states, harness):
                self.owners.append([e["slot"] for e in examples])
                return super().values(examples, states, harness)

        examples = [{"slot": idx, "initial_state": [0] * n} for idx, n in enumerate((3, 1, 3))]
        cfg = {"algorithms": {"value_guidance": {"L_f": 2, "K": 2, "max_steps_multiplier": 3,
               "stop_on_eos": False, "terminal": {"reject": "backtrack", "force_complete": False}}}}
        for algorithm in ("VGB", "VGB-Momentum", "VGR"):
            with self.subTest(algorithm=algorithm):
                def run():
                    random.seed(19)
                    torch.manual_seed(19)
                    verifier = RecordingVerifier()
                    rows = inference.run_value_guided(GuidedTask, Harness(), verifier, examples, cfg, algorithm, rank=1)
                    return rows, verifier, torch.get_rng_state(), random.getstate()

                with patch.object(inference, "_CountingVerifier", lambda verifier, counts: verifier):
                    original, raw, torch_state, random_state = run()
                logged, observed, final_torch, final_random = run()
                self.assertEqual(raw.batches, observed.batches)
                self.assertEqual(raw.owners, observed.owners)
                self.assertTrue(torch.equal(torch_state, final_torch))
                self.assertEqual(random_state, final_random)
                counts = Counter(idx for batch in raw.owners for idx in batch)
                self.assertGreater(sum(counts.values()), 0)
                for idx, (old, new) in enumerate(zip(original, logged)):
                    old["stats"].pop("verifier_nfe")
                    self.assertEqual(new["stats"].pop("verifier_nfe"), counts[idx])
                    self.assertEqual(old, new)

    def test_bon_logs_zero_after_exact_selection(self):
        from src.qm9 import utils
        with patch.dict(sys.modules, {"utils": utils}):
            from src.qm9 import inference

        class Proposals:
            def generate_batch_with_stats(self, prompts, **kwargs):
                return [{"output": str(torch.randint(10, ()).item()), "state": None, "stats": {"nfe": 2}}
                        for _ in prompts]

        class BonTask(Task):
            reward = staticmethod(lambda example, text: float(text))

        cfg = {"generation": {"batch_size": 2}, "algorithms": {"BoN": {"N": 3}}}
        torch.manual_seed(11)
        draws = [torch.randint(10, ()).item() for _ in range(6)]
        final_rng = torch.get_rng_state()
        torch.manual_seed(11)
        # build_row ranks by the QM9 row's reward field.
        with patch.object(BonTask, "row_info", side_effect=lambda e, text: {"reward": float(text)}):
            rows = inference.run_bon(BonTask, Proposals(), [{}, {}], cfg, rank=1)
        self.assertEqual([r["output"] for r in rows], [str(max(draws[:3])), str(max(draws[3:]))])
        self.assertEqual([r["stats"]["verifier_nfe"] for r in rows], [0, 0])
        self.assertEqual([r["stats"]["nfe"] for r in rows], [6, 6])
        self.assertTrue(torch.equal(torch.get_rng_state(), final_rng))


class VGBTreeTests(unittest.TestCase):
    class Chemistry(Task):
        @staticmethod
        def row_info(example, text):
            valid = bool(text) and not example.get("invalid", False)
            passed = valid and not example.get("nonpass", False)
            return dict(valid=valid, pass95=passed, canonical_smiles="CCO" if valid else "",
                        reward=float(passed), qed=0.8 if passed else 0.1)

        @staticmethod
        def terminal_accept(example, text):
            return VGBTreeTests.Chemistry.row_info(example, text)["valid"]

        # Give terminal proposals positive mass so invalid leaves actually reach
        # the exact screen. Native QM9 can also use the learned candidate option.
        reward = staticmethod(lambda example, text: 1.0)

    def test_disabled_replays_batched_momentum_including_rng_and_trajectory(self):
        from src.algorithms.config import value_guidance_config
        from src.algorithms.vgb_momentum import sample_vgb_momentum
        from src.algorithms.vgb_tree import TREE_COUNTERS, sample_vgb_tree

        config = {"algorithms": {
            "value_guidance": {"K": 3, "L_f": 2, "max_steps_multiplier": 3,
                               "momentum": {"chi": 0.6}, "stop_on_eos": False,
                               "terminal": {"candidate_value": "learned", "force_complete": False}},
            "VGB-Tree": {"memory": False, "exclusion": False}}}
        examples = [{"initial_state": [0, 0, 0], "invalid": i % 2 == 0} for i in range(4)]

        def run(name, fn):
            random.seed(41)
            torch.manual_seed(41)
            h, v = Harness(), Verifier()
            result = fn(h, self.Chemistry, examples, v, value_guidance_config(config, name))
            return result, h.calls, v.batches, torch.get_rng_state(), random.getstate()

        original, model, verifier, torch_rng, python_rng = run("VGB-Momentum", sample_vgb_momentum)
        tree, calls, batches, final_torch, final_python = run("VGB-Tree", sample_vgb_tree)
        self.assertEqual((calls, batches, final_python), (model, verifier, python_rng))
        self.assertTrue(torch.equal(torch_rng, final_torch))
        self.assertEqual(sum(s["stats"]["verifier_nfe"] for s in tree), sum(map(len, batches)))
        for s in tree:
            self.assertEqual(s["stats"]["cache_hits"], 0)
            for key in (*TREE_COUNTERS, "verifier_nfe"):
                del s["stats"][key]
        self.assertEqual(original, tree)

    def test_duplicate_retries_cost_hits_and_cap(self):
        from src.algorithms.vgb_tree import sample_vgb_tree

        for exclude in (True, False):
            with self.subTest(exclusion=exclude):
                h, v = Harness((-math.inf, 0.0)), Verifier()
                cfg = dict(L_b=0, max_steps=3, stop_on_eos=False, exclusion=exclude)
                first, second = sample_vgb_tree(h, self.Chemistry, [{"initial_state": [0]}] * 2, v, cfg)
                self.assertEqual(first["output"], "A")
                self.assertEqual((first["stats"]["nfe"], first["stats"]["verifier_nfe"]), (1, 1))
                stats = second["stats"]
                self.assertEqual(h.calls, [(0,)])
                self.assertEqual(v.batches, [[(0,)]])
                self.assertEqual(stats["denoiser_evaluations"], 0)
                self.assertEqual(stats["verifier_nfe"], 0)
                self.assertGreater(stats["verifier_cache_hits"], 0)
                self.assertEqual(stats["cache_hits"], stats["model_cache_hits"] + stats["verifier_cache_hits"])
                if exclude:
                    self.assertEqual((second["output"], second["state"]), ("", None))
                    self.assertEqual((stats["duplicates_avoided"], stats["leaf_backtrack"], stats["nfe"]), (2, 1, 1))
                    self.assertEqual(stats["model_cache_hits"], 3)
                    self.assertEqual(stats["empty_slots"], 1)
                else:
                    self.assertEqual(second["output"], "A")
                    self.assertEqual((stats["duplicates_avoided"], stats["nfe"], stats["empty_slots"]), (0, 0, 0))

    def test_cache_only_preserves_serial_momentum_proposals_and_budget(self):
        from src.algorithms.vgb_momentum import sample_vgb_momentum
        from src.algorithms.vgb_tree import sample_vgb_tree

        examples = [{"initial_state": [0, 0], "invalid": True}] * 4
        cfg = dict(memory=True, exclusion=False, novelty=False, max_steps=6,
                   terminal_force_complete=False, terminal_candidate_value="learned")
        torch.manual_seed(12)
        h, v = Harness(), Verifier()
        baseline = [sample_vgb_momentum(h, self.Chemistry, [e], v, cfg)[0] for e in examples]
        rng = torch.get_rng_state()
        torch.manual_seed(12)
        cached = sample_vgb_tree(Harness(), self.Chemistry, examples, Verifier(), cfg)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertGreater(sum(s["stats"]["model_cache_hits"] for s in cached), 0)
        for old, new in zip(baseline, cached):
            self.assertEqual((old["trajectory"], old["state"], old["output"]),
                             (new["trajectory"], new["state"], new["output"]))
            for key, value in old["stats"].items():
                expected = value - new["stats"]["model_cache_hits"] if key == "nfe" else value
                self.assertEqual(new["stats"][key], expected)

    def test_aliases_invalids_and_valid_nonpasses_at_the_cap(self):
        from src.algorithms.vgb_tree import sample_vgb_tree

        examples = [dict(initial_state=[1], nonpass=True), dict(initial_state=[2], nonpass=True),
                    dict(initial_state=[1]), dict(initial_state=[2]), dict(initial_state=[1], invalid=True)]
        rows = sample_vgb_tree(Harness(), self.Chemistry, examples, Verifier(), dict(max_steps=0))
        self.assertEqual([s["output"] for s in rows], ["A", "B", "A", "", ""])
        self.assertEqual([s["stats"]["duplicates_avoided"] for s in rows], [0, 0, 0, 1, 0])
        self.assertEqual(rows[-1]["stats"]["invalid_leaves"], 1)
        self.assertTrue(all(s["stats"]["nfe"] == s["stats"]["verifier_nfe"] == 0 for s in rows))

    def test_invalid_walk_reuses_leaf_backtrack_and_returns_empty_on_exhaustion(self):
        from src.algorithms.vgb_tree import sample_vgb_tree

        row, = sample_vgb_tree(Harness((-math.inf, 0.0)), self.Chemistry,
                               [dict(initial_state=[0], invalid=True)], Verifier(), dict(max_steps=2, L_b=0))
        self.assertIsNone(row["state"])
        self.assertEqual(row["stats"]["invalid_leaves"], 2)
        self.assertEqual(row["stats"]["leaf_backtrack"], 1)
        self.assertFalse(row["stats"]["accepted"])

    def test_partial_at_cap_cannot_be_decoded_as_a_pass(self):
        from src.algorithms.vgb_tree import sample_vgb_tree

        class NoTerminalMass(self.Chemistry):
            reward = staticmethod(lambda example, text: 0.0)

        row, = sample_vgb_tree(Harness(), NoTerminalMass, [dict(initial_state=[0])], Verifier(),
                               dict(max_steps=1, terminal_force_complete=False))
        self.assertEqual((row["output"], row["state"]), ("", None))
        self.assertEqual(row["stats"]["empty_slots"], 1)
        self.assertFalse(row["stats"]["leaf_reached"])
        self.assertGreater(row["stats"]["nfe"], 0)

    def test_verifier_hits_apply_live_parent_penalty_and_coalesce_only_exact_states(self):
        from src.algorithms.vgb_tree import _Memory

        for novelty in (True, False):
            h, v = Harness(), Verifier()
            memory = _Memory(h, self.Chemistry, v, dict(memory=True, exclusion=False, novelty=novelty), set())
            a, b = [0, 1], [1, 0]
            self.assertEqual(memory.values([{}] * 3, [a, a, b], h), [1.0] * 3)
            for state in ([2, 1], [2, 1], [1, 1]):
                memory.inspect_leaf({}, state, a)
            self.assertEqual(memory.values([{}, {}], [a, b], h), [1 / 3 if novelty else 1.0, 1.0])
            self.assertEqual(v.batches, [[(0, 1), (1, 0)]])
            self.assertEqual(memory.stats["new_leaf_edges"], 2)
            self.assertEqual(memory.stats["verifier_cache_hits"], 3)

    def test_inference_rows_and_round4_summary_include_empty_slots_at_zero_cost(self):
        from jobs.summarize_tree_round4 import read_run
        from src.algorithms.config import value_guidance_config
        from src.algorithms.vgb_tree import TREE_COUNTERS
        from src.qm9 import utils
        with patch.dict(sys.modules, {"utils": utils}):
            from src.qm9.inference import run_value_guided

        cfg = {"algorithms": {"value_guidance": {"max_steps": 1, "stop_on_eos": False}}}
        examples = [{"id": f"qm9-val-{i}", "initial_state": [0]} for i in range(3)]
        h, v = Harness((-math.inf, 0.0)), Verifier()
        rows = run_value_guided(self.Chemistry, h, v, examples, cfg, "VGB-Tree", rank=1)
        self.assertEqual([row["output"] for row in rows], ["A", "", ""])
        metrics = dict(algorithm="VGB-Tree", sampler_config=value_guidance_config(cfg, "VGB-Tree"), seed=1,
                       num_samples=3, total_model_nfe=len(h.calls), sampling_seconds=1, unique_valid_pass95=1,
                       verifier_nfe=1, verifier_evaluations=sum(map(len, v.batches)))
        metrics.update({k: sum(r["stats"][k] for r in rows) for k in TREE_COUNTERS})
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "full.log").write_text("run | metrics " + json.dumps(metrics))
            (directory / "full.jsonl").write_text("\n".join(map(json.dumps, rows)))
            summary, curve = read_run(directory, "full", 1, 3)
        self.assertEqual((summary["model_nfe"], summary["adjusted_cost"]), (1, 1.1367))
        self.assertEqual((summary["empty_slots"], summary["duplicates_avoided"]), (2, 2))
        self.assertEqual(summary["heavy_atom_histogram_valid_outputs"], '{"3": 1}')
        self.assertEqual(summary["heavy_atom_histogram_distinct_pass95"], '{"3": 1}')
        self.assertEqual(curve.spent["model"], [0, 1, 1, 1])
        self.assertEqual(curve.prefix("adjusted", 11367), (11367, 1, 1))

    def test_round4_rule_allows_early_crossing_and_requires_strict_full_on_both_axes(self):
        from jobs.summarize_tree_round3 import CoverageCurve
        from jobs.summarize_tree_round4 import evaluate_arm

        def curve(entries):
            result = CoverageCurve()
            for model, verifier, count in entries:
                result.append(model, verifier, count, count)
            return result

        momentum = curve([(1, 0, 1), (1, 0, 2), (2, 0, 2)])
        # An early deficit is diagnostic. A finished arm retains its observed count.
        tree = curve([(2, 0, 2), (1, 0, 3)])
        points, _, rank = evaluate_arm("full", tree, momentum)
        self.assertEqual(rank, (1, 1, 0))
        self.assertTrue(any(p["margin"] < 0 for p in points))
        # Tie at Momentum's full ceiling fails, as does a verifier-heavy win
        # whose adjusted prefix cannot include its final pass at that ceiling.
        self.assertIsNone(evaluate_arm("full", momentum, momentum)[2])
        costly = curve([(2, 0, 2), (1, 10, 3)])
        self.assertIsNone(evaluate_arm("full", costly, momentum)[2])


class SizeMetricTests(unittest.TestCase):
    def test_round3_gate_checks_early_crossings_both_axes_and_a_stopped_sampler(self):
        from jobs.summarize_tree_round3 import CoverageCurve, evaluate_axis, matched_curve

        momentum = CoverageCurve()
        for count in (1, 2, 3):
            momentum.append(2, 0, count, count)
        tree = CoverageCurve()
        tree.append(2, 1, 1, 1)
        for count in (2, 3, 4):
            tree.append(0, 0, count, count)

        model = list(matched_curve("tree", tree, momentum, "model"))
        self.assertTrue(evaluate_axis(model)[0])
        self.assertEqual(model[-1]["candidate_used"], 2)
        self.assertEqual(model[-1]["ceiling"], 6)
        self.assertFalse(model[-1]["within_common_spend"])
        adjusted = list(matched_curve("tree", tree, momentum, "adjusted"))
        self.assertFalse(evaluate_axis(adjusted)[0])
        self.assertEqual(next(p["margin"] for p in adjusted if p["ceiling"] == 2), -1)
        common = next(p for p in adjusted if p["common_endpoint"])
        self.assertEqual((common["ceiling"], common["candidate_u95_le9"]), (2.1367, 4))
        self.assertGreater(adjusted[-1]["margin"], 0)
        self.assertFalse(evaluate_axis(list(matched_curve("tie", momentum, momentum, "model")))[0])

    def test_oversized_duplicate_and_invalid_rows_still_consume_prefix_budget(self):
        from jobs.summarize_tree_backtrack import matched_prefixes, summarize_arm

        def row(canonical, model, verifier):
            return dict(canonical_smiles=canonical, valid=bool(canonical), pass95=bool(canonical),
                        stats=dict(nfe=model, verifier_nfe=verifier))

        rows = {"vgr": [row("C" * 10, 1, 1), row("C" * 9, 1, 1), row("C" * 9, 0, 0),
                        row("", 0, 1), row("C", 0, 1)],
                "momentum": [row("CC", 2, 2)]}
        summaries, records = {}, {}
        for arm, data in rows.items():
            metrics = dict(algorithm=arm, seed=1, sampling_seconds=1, qed_mean=0.6, total_model_nfe=2,
                           verifier_evaluations=4 if arm == "vgr" else 2)
            summaries[arm], records[arm] = summarize_arm(arm, data, metrics)
        matched_prefixes(rows, summaries, records, rows, "common")
        result = summaries["vgr"]
        self.assertEqual(result["u95_le9"], 2)
        self.assertEqual(result["u95"], 3)
        self.assertEqual(result["heavy_atom_histogram_valid"], '{"1": 1, "9": 2, "10": 1}')
        self.assertEqual(result["common_model_u95_le9"], 2)
        self.assertEqual(result["common_adjusted_outputs"], 3)
        self.assertEqual(result["common_adjusted_u95_le9"], 1)
        self.assertEqual(result["common_adjusted_u95"], 2)


if __name__ == "__main__":
    unittest.main()
