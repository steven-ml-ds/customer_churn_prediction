import unittest

import numpy as np
import pandas as pd

from churn_prediction.business import (
    build_prediction_outcomes,
    build_retention_strategy_table,
    build_threshold_value_table,
)


class BusinessEvaluationTest(unittest.TestCase):
    def test_build_prediction_outcomes_labels_confusion_segments(self):
        frame = pd.DataFrame({"customer_id": ["A", "B", "C", "D"], "churn": [1, 0, 0, 1]})
        probabilities = np.array([0.8, 0.7, 0.2, 0.1])

        outcomes = build_prediction_outcomes(frame, probabilities, threshold=0.5)

        self.assertEqual(
            outcomes["prediction_outcome"].tolist(),
            ["true_positive", "false_positive", "true_negative", "false_negative"],
        )
        self.assertEqual(outcomes["predicted_churn"].tolist(), [1, 1, 0, 0])

    def test_build_threshold_value_table_calculates_net_value(self):
        y_true = np.array([1, 1, 0, 0])
        probabilities = np.array([0.9, 0.4, 0.6, 0.1])

        table = build_threshold_value_table(
            y_true,
            probabilities,
            thresholds=[0.5],
            true_positive_value=200,
            false_positive_value=-10,
            false_negative_value=-300,
            true_negative_value=0,
        )

        row = table.iloc[0]
        self.assertEqual(row["true_positives"], 1)
        self.assertEqual(row["false_positives"], 1)
        self.assertEqual(row["false_negatives"], 1)
        self.assertEqual(row["true_negatives"], 1)
        self.assertEqual(row["net_value"], -110)
        self.assertAlmostEqual(row["recall"], 0.5)

    def test_build_retention_strategy_table_calculates_top_risk_roi(self):
        scored = pd.DataFrame(
            {
                "customer_id": ["A", "B", "C", "D"],
                "churn": [1, 0, 1, 0],
                "churn_probability": [0.9, 0.8, 0.4, 0.1],
            }
        )

        table = build_retention_strategy_table(
            scored,
            top_shares=[0.5],
            contact_cost=20,
            retention_success_rate=0.25,
            average_customer_value=500,
        )

        row = table.iloc[0]
        self.assertEqual(row["customers_contacted"], 2)
        self.assertEqual(row["actual_churners_contacted"], 1)
        self.assertAlmostEqual(row["expected_retained_customers"], 0.25)
        self.assertEqual(row["campaign_cost"], 40)
        self.assertEqual(row["expected_revenue_preserved"], 125)
        self.assertEqual(row["net_value"], 85)


if __name__ == "__main__":
    unittest.main()
