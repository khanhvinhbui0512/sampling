import json
import tempfile
import unittest
from pathlib import Path

from src.qm9.compare_results import prefix_metrics, read_records


class ComparisonTests(unittest.TestCase):
    def test_budget_counts_duplicates_failures_and_does_not_skip_expensive_rows(self):
        records = [(2, True, "A"), (1, False, None), (3, True, "A"), (1, True, "B")]
        prefix = prefix_metrics(records, 5)
        self.assertEqual(prefix["used_model_nfe"], 3)
        self.assertEqual(prefix["num_samples"], 2)
        self.assertEqual(prefix["unique_valid_pass95"], 1)
        full = prefix_metrics(records, 7)
        self.assertEqual(full["pass95_count"], 3)
        self.assertEqual(full["unique_valid_pass95"], 2)

    def test_zero_cost_rows_still_contribute_samples(self):
        result = prefix_metrics([(0, True, "A"), (0, True, "B")], 0)
        self.assertEqual(result["unique_valid_pass95"], 2)
        self.assertEqual(result["num_samples"], 2)

    def test_reader_checks_validity_and_threshold_boundary(self):
        rows = [
            {"qed": 0.6, "canonical_smiles": "A", "stats": {"nfe": 2}},
            {"qed": 0.59, "canonical_smiles": "B", "stats": {"nfe": 2}},
            {"qed": 0.8, "canonical_smiles": "", "stats": {"nfe": 2}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            records = read_records(path, 0.6)
        self.assertEqual(prefix_metrics(records, 6)["unique_valid_pass95"], 1)


if __name__ == "__main__":
    unittest.main()
