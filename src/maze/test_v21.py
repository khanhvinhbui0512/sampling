import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import protocol_v2 as v2
from . import protocol_v21 as v21
from .model import MazeMDM
from .task import EOS, MASK, PAD, Maze
from .test_v2 import D, R, U, RecordingModel


class PreferredModel(RecordingModel):
    """Give the DR prefix nearly all proposal mass on a board that also admits RD."""

    def forward(self, boards, states):
        logits = super().forward(boards, states).clone()
        logits[:, 0, D] = 100
        logits[:, 1, R] = 100
        return logits


class TreeTests(unittest.TestCase):
    def setUp(self):
        self.maze = Maze(["S..", "...", "..G"])
        self.tail = (R, D, EOS, PAD)
        self.repair = v2.Repair(0, self.maze, (U, MASK) + self.tail, 2, 2)

    def test_duplicate_rejection_backtrack_and_free_cache_cycles(self):
        for arm in ("vgb_tree", "l2r_constrained_excl"):
            with self.subTest(arm=arm):
                model = PreferredModel()
                caps = [1, 2, 32, 128]
                row = v21.run_stream(model, self.repair, arm, 31, caps)
                p = row["curve"][-1]
                self.assertEqual(p["accepted"], p["distinct"])
                self.assertEqual(set(row["first_hit_nfe"]), {"DRRD"})
                self.assertGreater(p["duplicates_rejected"], 0)
                self.assertEqual(p["raw_goals"], p["accepted"] + p["duplicates_rejected"])
                self.assertTrue(p["cache_stalled"])
                self.assertFalse(p["exhausted"])
                self.assertLess(p["model_nfe"], p["budget"])
                self.assertEqual(model.rows, p["model_nfe"])
                self.assertEqual(len(set(map(tuple, model.inputs))), model.rows)
                self.assertTrue(all(tuple(tokens[2:]) == self.tail for tokens in model.inputs))
                self.assertEqual(p["edit_steps"], model.rows + p["model_cache_hits"])
                self.assertGreater(p["model_cache_hits"], 0)
                self.assertGreaterEqual(p["verifier_cache_hits"], p["completed"])
                self.assertEqual(p["verifier_calls"], p["value_calls"] + p["reward_calls"])
                if arm == "vgb_tree":
                    self.assertIn([D, R, *self.tail], model.inputs)
                    self.assertGreater(p["duplicate_backtracks"], 0)
                    self.assertIn(p["duplicates_rejected"] - p["duplicate_backtracks"], (0, 1))
                else:
                    self.assertEqual(p["duplicate_backtracks"], 0)
                    self.assertEqual(p["model_nfe"], 2)
                    # At the exact cap, every subsequent DR redraw is already paid for.
                    self.assertEqual(row["curve"][1]["duplicates_rejected"], p["duplicates_rejected"])
                for point in row["curve"][:-1]:
                    cap = point["budget"]
                    replay = v21.run_stream(PreferredModel(), self.repair, arm, 31, [cap])
                    self.assertEqual(replay["curve"], [point])
                    self.assertEqual(replay["first_hit_nfe"],
                                     {k: n for k, n in row["first_hit_nfe"].items() if n <= cap})

    def test_memory_off_replays_v2_vgb(self):
        caps = [1, 8, 32, 128]
        baseline, replay = RecordingModel(), RecordingModel()
        ref = v2.run_stream(baseline, self.repair, "vgb", 461, caps, report_cache_hits=True)
        row = v21.run_stream(replay, self.repair, "vgb_tree", 461, caps, memory=False)
        self.assertEqual(baseline.inputs, replay.inputs)
        self.assertEqual(row["first_hit_nfe"], ref["first_hit_nfe"])
        for point, original in zip(row["curve"], ref["curve"]):
            self.assertEqual({key: point[key] for key in original}, original)
            self.assertEqual(point["model_cache_hits"], 0)
            self.assertEqual(point["duplicates_rejected"], 0)

    def test_novelty_only_penalizes_exhausted_partials_even_on_hits(self):
        archive = set()
        calls = v2.Calls()
        oracle = v21.NoveltyOracle(self.maze, calls, self.tail, archive)
        root, branch = [MASK, MASK], [D, MASK]
        root_value, branch_value = oracle.query(root), oracle.query(branch)
        self.assertEqual(root_value, 2 / 36)
        self.assertEqual(branch_value, 1 / 6)
        archive.add((D, R))
        self.assertEqual(oracle.query(root), root_value)
        self.assertEqual(oracle.query(branch), branch_value / 2)
        self.assertEqual(oracle.query([D, R]), 1)
        archive.add((R, D))
        self.assertEqual(oracle.query(root), root_value / 3)
        self.assertEqual(calls["value"], 2)
        self.assertEqual(calls["reward"], 1)

    def test_exhausted_stream_carries_actual_spend_forward(self):
        repair = v2.Repair(0, self.maze, (U, MASK, R, R, EOS, PAD), 2, 1)
        for arm in ("vgb_tree", "l2r_constrained_excl"):
            row = v21.run_stream(RecordingModel(), repair, arm, 31, [32, 256])
            first, last = row["curve"]
            self.assertEqual(last, dict(first, budget=256))
            self.assertEqual(first["distinct"], 1)
            self.assertEqual(first["accepted"], 1)
            self.assertTrue(first["exhausted"])
            self.assertFalse(first["cache_stalled"])
            self.assertLess(first["model_nfe"], 32)

    def test_decision_uses_only_tree_minus_exclusion_at_128(self):
        primary = dict(arm="vgb_tree", control="l2r_constrained_excl", budget=128)
        others = [dict(primary, control="l2r_constrained", ci95=[2, 3]),
                  dict(primary, budget=256, ci95=[2, 3])]
        for interval, expected in (([1, 2], "supports VGB-Tree"), ([-2, -1], "favors constrained L2R with exclusion"),
                                   ([-1, 0], "inconclusive"), ([0, 1], "inconclusive")):
            contrasts = others + [dict(primary, ci95=interval)]
            self.assertEqual(v2.primary_decision(contrasts, *v21.CONTRASTS[0]), expected)

    def test_paired_checkpoint_to_reports_and_training_fallback(self):
        with TemporaryDirectory() as directory, patch.multiple(
                v2, SIDE=3, HORIZON=6, SEEDS=(461, 462), BUDGETS=(2, 8), PRIMARY_BUDGET=8):
            out = Path(directory)
            source = out / "1677"
            source.mkdir()
            weights = dict(weights=MazeMDM(3, 6).state_dict(), side=3, density=v2.DENSITY, max_len=6,
                           boards=v2.TRAIN_BOARDS, steps=v2.TRAIN_STEPS, seed=461)
            torch.save(weights, source / "maze-461.pt")
            with patch.object(v2, "train") as train, patch("builtins.print"):
                v21.prepare_checkpoints(out, source)
            train.assert_called_once_with(3, v2.DENSITY, 6, 462, v2.TRAIN_BOARDS, v2.TRAIN_STEPS,
                                          out / "maze-462.pt")
            self.assertEqual((out / "maze-461.pt").read_bytes(), (source / "maze-461.pt").read_bytes())
            torch.save(dict(weights, seed=462), out / "maze-462.pt")
            with patch.object(v2, "make_boards", return_value=[self.maze]), patch.object(
                    v2, "eligible_repairs", return_value=[self.repair]), patch("builtins.print"):
                v21.evaluate(out, device="cpu")
            rows = [json.loads(line) for line in (out / "boards.jsonl").read_text().splitlines()]
            for seed in v2.SEEDS:
                paired = [r for r in rows if r["seed"] == seed]
                self.assertEqual({r["arm"] for r in paired}, set(v21.ARMS))
                self.assertEqual(len({(r["board_index"], r["draft"], r["cut"], r["draw_seed"])
                                      for r in paired}), 1)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["protocol"], "maze-v2.1")
            self.assertEqual((summary["primary_arm"], summary["primary_control"]), ("vgb_tree", "l2r_constrained_excl"))
            for budget in v2.BUDGETS:
                self.assertEqual({(p["arm"], p["control"]) for p in summary["contrasts"] if p["budget"] == budget},
                                 set(v21.CONTRASTS))
            self.assertEqual(summary["decision"], v2.primary_decision(summary["contrasts"], *v21.CONTRASTS[0]))
            self.assertIn(summary["decision"], (out / "table.txt").read_text())


if __name__ == "__main__":
    unittest.main()
