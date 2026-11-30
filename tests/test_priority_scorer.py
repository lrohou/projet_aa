import unittest

import numpy as np

from src.priority_scorer import evaluate_precision_at_k


class EvaluatePrecisionAtKTests(unittest.TestCase):
    def test_excludes_unjudged_reviews_and_reports_coverage(self):
        results = evaluate_precision_at_k(
            y_true=[0, 0, 1],
            scores=[0.9, 0.8, 0.7],
            k_values=(2, 3),
            valid_mask=[False, False, True],
        )

        self.assertTrue(np.isnan(results["P@2"]))
        self.assertEqual(results["Coverage@2"], 0.0)
        self.assertEqual(results["P@3"], 1.0)
        self.assertAlmostEqual(results["Coverage@3"], 1 / 3)

    def test_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_precision_at_k([1, 0], [0.5], k_values=(1,))


if __name__ == "__main__":
    unittest.main()
