import importlib.util
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "dispatch_capped_continuation",
    Path(__file__).resolve().parents[1] / "modal" / "dispatch_capped_continuation.py",
)
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)


class CappedDispatchTests(unittest.TestCase):
    def test_counts_only_gpu_and_rejects_excess(self):
        rows = [{"resource": "CPU", "cost": "12"},
                {"resource": "RTX-PRO-6000", "cost": "4.5"}]
        self.assertEqual(dispatch.gpu_cost(rows), 4.5)
        self.assertAlmostEqual(dispatch.check_budget(0, 3.03), 24.24)
        with self.assertRaises(ValueError):
            dispatch.check_budget(6, 3.03)


if __name__ == "__main__":
    unittest.main()
