import json
import tempfile
import unittest
from pathlib import Path

from src.text_generation.remdm_countdown import countdown_correct, load_instances, summarize


class CountdownTests(unittest.TestCase):
    def test_expression_uses_each_number_once(self):
        self.assertTrue(countdown_correct("(2 + 3) * 4 = 20", [2, 3, 4], 20))
        self.assertFalse(countdown_correct("(2 + 3) * 5 = 25", [2, 3, 4], 25))
        self.assertFalse(countdown_correct("2 * 3 * 4 = 24", [2, 3, 4], 20))
        self.assertFalse(countdown_correct("__import__('os').system('true')", [2, 3, 4], 20))

    def test_example_schema(self):
        rows = load_instances("config/text/countdown_example.jsonl", 1)
        self.assertEqual(rows[0]["numbers"], [2, 3, 4])

    def test_requires_all_seed_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for method in ("Base", "ReMDM-Loop"):
                for seed in range(2):
                    (root / f"{method}_seed_{seed}.json").write_text(json.dumps({
                        "rows": [{"id": "one", "correct": seed == 0, "nfe": 32}]
                    }))
            result = summarize(root, questions=1, samples=1, seeds=2)
            self.assertEqual(result["Base"]["pass_at_1"], 0.5)
            (root / "Base_seed_1.json").unlink()
            with self.assertRaises(FileNotFoundError):
                summarize(root, questions=1, samples=1, seeds=2)


if __name__ == "__main__":
    unittest.main()
