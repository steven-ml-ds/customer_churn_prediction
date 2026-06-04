import unittest

import numpy as np
import pandas as pd

from churn_prediction.reliability import (
    build_contribution_table,
    calibration_metrics,
    expected_calibration_error,
)


class ReliabilityTest(unittest.TestCase):
    def test_expected_calibration_error_returns_weighted_bin_gap(self):
        y_true = np.array([0, 1, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.8, 0.9])

        ece = expected_calibration_error(y_true, probabilities, n_bins=2)

        self.assertAlmostEqual(ece, 0.25)

    def test_calibration_metrics_includes_brier_and_ece(self):
        y_true = np.array([0, 1, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.8, 0.9])

        metrics = calibration_metrics(y_true, probabilities, n_bins=2)

        self.assertEqual(set(metrics), {"brier_score", "expected_calibration_error"})
        self.assertGreaterEqual(metrics["brier_score"], 0)
        self.assertGreaterEqual(metrics["expected_calibration_error"], 0)

    def test_build_contribution_table_sorts_positive_and_negative_drivers(self):
        table = build_contribution_table(
            features=["tenure", "contract_Month-to-month", "total_charges"],
            values=np.array([-0.8, 1.2, -0.2]),
        )

        self.assertEqual(table.iloc[0]["feature"], "contract_Month-to-month")
        self.assertEqual(table.iloc[-1]["feature"], "tenure")
        self.assertIn("direction", table.columns)
        self.assertEqual(table.loc[table["feature"] == "tenure", "direction"].iloc[0], "protective")


if __name__ == "__main__":
    unittest.main()
