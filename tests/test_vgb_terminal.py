"""Regression checks for the state-value VGB backward cache at both λ settings."""

import json
import unittest
from unittest.mock import patch

import torch

from src.algorithms.vgb_candidates import build_state_value_candidates
from src.algorithms.vgb_terminal import sample_state_value_mdm


class Harness:
    mask_id = 2

    def decode_state(self, state):
        return "".join("AB_"[token] for token in state)

    def logits_batch(self, prompts, states):
        return torch.zeros(len(states), len(states[0]), self.mask_id)


class Task:
    def __init__(self):
        self.calls = []

    def default_length(self, example):
        return 2

    def initial_state(self, example, harness):
        return [0, 2]

    def make_prompt(self, example):
        return ""

    def reward_state(self, example, state, harness):
        return 1.0

    def values(self, examples, states, harness):
        self.calls.extend(map(tuple, states))
        return [0.25 if state == [2, 2] else 0.5 for state in states]


class TerminalVGBTests(unittest.TestCase):
    def test_zero_lambda_backward_candidate_has_no_cached_value(self):
        harness, task = Harness(), Task()
        _, _, backward, masses = build_state_value_candidates(
            task, harness, task, [{}], [[0, 2]], torch.zeros(1, 2, 2), [0.5],
            dict(L_f=0, L_b=1, B=1, stop_on_eos=False, **{"lambda": 0}),
        )
        self.assertEqual(task.calls, [])
        self.assertEqual(masses, [1.0])
        self.assertEqual(backward, [[dict(kind="backward", state=[2, 2], weight=1.0, pos=[0])]])

    def test_positive_lambda_backward_candidate_matches_original_bytes(self):
        harness, task = Harness(), Task()
        _, _, backward, masses = build_state_value_candidates(
            task, harness, task, [{}], [[0, 2]], torch.zeros(1, 2, 2), [0.5],
            dict(L_f=0, L_b=1, B=1, stop_on_eos=False, **{"lambda": 1}),
        )
        self.assertEqual(task.calls, [(2, 2)])
        self.assertEqual(masses, [1.0])
        self.assertEqual(json.dumps(backward, separators=(",", ":")).encode(),
                         b'[[{"kind":"backward","state":[2,2],"weight":1.0,"state_value":0.25,"pos":[0]}]]')

    def test_current_value_is_cached_only_at_zero_lambda(self):
        harness = Harness()
        for lam in (0, 1):
            with self.subTest(lam=lam):
                task = Task()
                config = {"lambda": lam, "L_f": 0, "L_b": 1, "max_steps": 3,
                          "stop_on_eos": False, "terminal_force_complete": False}
                # The first transition remasks the initial token. The final
                # two steps stay put, exposing redundant current-value queries.
                row, = sample_state_value_mdm(harness, task, [{}], verifier=task, config=config)
                self.assertEqual(row["state"], [2, 2])
                self.assertEqual(row["stats"]["nfe"], 3)
                self.assertEqual(row["stats"]["backward"], 1)
                expected = [(0, 2), (2, 2)] if lam == 0 else [(0, 2), (2, 2), (2, 2), (2, 2)]
                self.assertEqual(task.calls, expected)

    def test_zero_lambda_uses_real_parent_value_after_backward_move(self):
        harness, task = Harness(), Task()
        observed = []

        def record_candidates(*args, **kwargs):
            observed.append(list(args[6]))
            return build_state_value_candidates(*args, **kwargs)

        with patch("src.algorithms.vgb_terminal.build_state_value_candidates", side_effect=record_candidates):
            sample_state_value_mdm(harness, task, [{}], verifier=task,
                                   config={"lambda": 0, "L_f": 0, "L_b": 1, "max_steps": 2,
                                           "stop_on_eos": False, "terminal_force_complete": False})
        self.assertEqual(observed, [[0.5], [0.25]])


if __name__ == "__main__":
    unittest.main()
