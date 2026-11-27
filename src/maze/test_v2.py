from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import protocol_v2
from .model import MazeMDM
from .protocol_v2 import (ARMS, PRIMARY_BUDGET, Repair, eligible_repairs, primary_decision,
                          run_stream, summarize)
from .task import ACTIONS, EOS, MASK, PAD, Maze
from .test_pilot import FlatModel


U, D, L, R = range(len(ACTIONS))


class RecordingModel(FlatModel):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, boards, states):
        self.inputs.extend(states.tolist())
        return super().forward(boards, states)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        # Every shortest path goes through (2, 2) at move four, in six possible ways.
        self.maze = Maze(["S..##", "...##", "...##", "##...", "##..G"])
        self.repair, = eligible_repairs([self.maze], 11, 19)

    def test_suffix_eligibility_and_paired_damage(self):
        # Three shortest routes, but only one move before the midpoint and
        # the frozen displacement determines that move.
        too_few = Maze(["S..", "..G"])
        self.assertEqual(too_few.shortest_routes[too_few.start], 3)
        self.assertEqual(list(eligible_repairs([too_few], 4, 19)), [])
        self.assertEqual(self.repair, next(eligible_repairs([self.maze], 11, 19)))
        self.assertEqual((self.repair.cut, self.repair.compatible_routes), (4, 6))
        draft = self.repair.draft
        self.assertIsNone(self.maze.moves[self.maze.start][draft[0]])
        self.assertEqual(draft[1:4:2], (MASK, MASK))
        self.assertLess(draft[2], EOS)
        self.assertEqual(draft[8:], (EOS, PAD, PAD))

    def test_streams_preserve_conditioning_and_match_independent_caps(self):
        caps = [1, 4, 16, 32]
        draft, cut = self.repair.draft, self.repair.cut
        for arm in ARMS:
            model = RecordingModel()
            row = run_stream(model, self.repair, arm, 31, caps)
            self.assertEqual(model.rows, caps[-1])
            end = draft.index(EOS) if arm == "l2r_regenerate" else cut
            for tokens in model.inputs:
                self.assertEqual(tuple(tokens[end:]), draft[end:])
            expected = draft[:end] if arm == "vgb" else (MASK,) * end
            self.assertEqual(tuple(model.inputs[0][:end]), expected)
            for p in row["curve"]:
                cap = p["budget"]
                independent = run_stream(FlatModel(), self.repair, arm, 31, [cap])
                self.assertEqual(independent["curve"], [p])
                affordable = {k: n for k, n in row["first_hit_nfe"].items() if n <= cap}
                self.assertEqual(independent["first_hit_nfe"], affordable)
                self.assertEqual(p["distinct"], len(affordable))
                self.assertEqual(p["model_nfe"], cap)
                self.assertEqual(p["verifier_calls"], p["value_calls"] + p["reward_calls"] + p["grading_calls"])
            for path in row["first_hit_nfe"]:
                tokens = tuple(ACTIONS.index(ch) for ch in path) + (EOS, PAD, PAD)
                self.assertTrue(self.maze.score(tokens)[1])
                self.assertEqual(tokens[cut:], draft[cut:])
            if arm == "vgb":
                # Initially only remasking slot zero can restore a positive completion value.
                self.assertEqual(row["curve"][0]["early_remasks"], 1)

    def test_rejection_duplicate_grading_and_unfinished_attempt(self):
        maze = Maze(["S..", "...", "..G"])
        repair = Repair(0, maze, (U, MASK, R, R, EOS, PAD), 2, 1)
        model = FlatModel()
        with torch.no_grad():
            model.bias[R] = 800
        # Full regeneration always chooses RRDD. The shared grader requires DD RR.
        regen = run_stream(model, repair, "l2r_regenerate", 11, [8])["curve"][0]
        self.assertEqual((regen["completed"], regen["raw_goals"], regen["accepted"]), (2, 2, 0))
        self.assertEqual(regen["distinct"], 0)
        constrained = run_stream(model, repair, "l2r_constrained", 11, [1, 2, 9])
        partial, first, last = constrained["curve"]
        self.assertFalse(partial["any_accepted"])
        self.assertEqual(constrained["first_hit_nfe"], {"DDRR": 2})
        self.assertEqual((last["grading_calls"], last["accepted"], last["distinct"]), (4, 4, 1))
        self.assertEqual(last["value_calls"], first["value_calls"])
        self.assertEqual(last["reward_calls"], first["reward_calls"])
        # Changing only the required suffix changes acceptance for the same regenerate stream.
        other = replace(repair, draft=(U, MASK, D, D, EOS, PAD))
        same_draw = run_stream(model, other, "l2r_regenerate", 11, [8])
        self.assertEqual(same_draw["first_hit_nfe"], {"RRDD": 4})

    def test_paired_bootstrap_uses_boards_as_units_and_keeps_seeds_together(self):
        rows = []
        # Within-board mean effects are -2 and +4, despite very different seed effects.
        for board, effects in enumerate(([-6, 0, 0], [0, 0, 12])):
            for seed, effect in enumerate(effects):
                for arm in ARMS:
                    distinct = 20 + 10 * board + (effect if arm == "vgb" else 0)
                    point = dict(budget=PRIMARY_BUDGET, model_nfe=PRIMARY_BUDGET, distinct=distinct)
                    rows.append(dict(board_index=board, seed=seed, arm=arm, curve=[point]))
        means, contrasts = summarize(rows[::-1], [PRIMARY_BUDGET], [0, 1, 2])
        self.assertEqual(len(means), len(ARMS))
        for p in contrasts:
            if p["arm"] == "vgb":
                self.assertEqual(p["mean_difference"], 1)
                self.assertEqual(p["ci95"], [-2, 4])
            else:
                self.assertEqual(p["mean_difference"], 0)
                self.assertEqual(p["ci95"], [0, 0])
        self.assertEqual(primary_decision(contrasts), "inconclusive")
        primary = next(p for p in contrasts if p["control"] == "l2r_constrained")
        for interval, decision in (([0, 1], "inconclusive"), ([1, 2], "supports VGB"),
                                   ([-2, -1], "favors constrained L2R")):
            self.assertEqual(primary_decision([dict(primary, ci95=interval)]), decision)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], [PRIMARY_BUDGET], [0, 1, 2])

    def test_checkpoint_to_paired_reports_on_cpu(self):
        with TemporaryDirectory() as directory, patch.multiple(
                protocol_v2, SIDE=5, HORIZON=11, SEEDS=(7,), BUDGETS=(4, 8), PRIMARY_BUDGET=8):
            out = Path(directory)
            torch.save(dict(weights=MazeMDM(5, 11).state_dict(), side=5, density=protocol_v2.DENSITY,
                            max_len=11, seed=7, boards=protocol_v2.TRAIN_BOARDS, steps=protocol_v2.TRAIN_STEPS),
                       out / "maze-7.pt")
            with patch.object(protocol_v2, "make_boards", return_value=[self.maze]), patch("builtins.print"):
                protocol_v2.evaluate(out, device="cpu")
            rows = [json.loads(line) for line in (out / "boards.jsonl").read_text().splitlines()]
            self.assertEqual({r["arm"] for r in rows}, set(ARMS))
            for key in ("draw_seed", "draft", "cut", "board_index", "seed"):
                self.assertEqual(len({r[key] for r in rows}), 1)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["evaluated_boards"], 1)
            self.assertEqual(len(summary["means"]), len(ARMS) * 2)
            self.assertEqual(summary["decision"], primary_decision(summary["contrasts"]))
            self.assertIn(summary["decision"], (out / "table.txt").read_text())


if __name__ == "__main__":
    unittest.main()
