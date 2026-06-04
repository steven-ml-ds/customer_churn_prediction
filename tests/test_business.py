import unittest

import numpy as np
import pandas as pd

from churn_prediction.business import (
    add_clv_priority_scores,
    build_customer_segment_summary,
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

    def test_add_clv_priority_scores_estimates_value_and_ranks_customers(self):
        scored = pd.DataFrame(
            {
                "customer_id": ["A", "B", "C"],
                "churn": [1, 0, 1],
                "churn_probability": [0.5, 0.8, 0.2],
                "monthly_charges": [100, 20, 80],
                "tenure": [12, 6, 24],
                "total_charges": [1200, 120, 1920],
            }
        )

        prioritized = add_clv_priority_scores(scored, expected_remaining_months=12)

        self.assertEqual(prioritized["estimated_clv"].tolist(), [1200, 240, 960])
        self.assertEqual(prioritized["risk_rank"].tolist(), [2, 1, 3])
        self.assertEqual(prioritized["clv_priority_rank"].tolist(), [1, 2, 3])
        self.assertEqual(prioritized["priority_tier"].tolist(), ["top_20", "top_50", "lower_priority"])

    def test_build_customer_segment_summary_uses_risk_and_clv_quadrants(self):
        scored = pd.DataFrame(
            {
                "customer_id": ["A", "B", "C", "D"],
                "churn": [1, 0, 1, 0],
                "churn_probability": [0.8, 0.7, 0.2, 0.1],
                "estimated_clv": [1000, 100, 900, 200],
            }
        )

        summary = build_customer_segment_summary(scored)

        self.assertEqual(
            summary["segment"].tolist(),
            [
                "high_value_high_risk",
                "high_value_low_risk",
                "low_value_high_risk",
                "low_value_low_risk",
            ],
        )
        high_value_high_risk = summary.loc[
            summary["segment"] == "high_value_high_risk"
        ].iloc[0]
        self.assertEqual(high_value_high_risk["customers"], 1)
        self.assertAlmostEqual(high_value_high_risk["churn_rate"], 1.0)
        self.assertAlmostEqual(high_value_high_risk["avg_estimated_clv"], 1000)


if __name__ == "__main__":
    unittest.main()
