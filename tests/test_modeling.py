import unittest

import numpy as np

from churn_prediction.modeling import (
    build_candidate_models,
    build_threshold_table,
    evaluate_predictions,
    select_threshold,
)


class ModelingUtilsTest(unittest.TestCase):
    def test_build_candidate_models_returns_traditional_and_xgboost_models(self):
        models = build_candidate_models(random_state=42)

        self.assertEqual(set(models), {"logistic_regression", "xgboost"})
        self.assertEqual(
            models["logistic_regression"].named_steps["model"].__class__.__name__,
            "LogisticRegression",
        )
        self.assertEqual(models["xgboost"].named_steps["model"].__class__.__name__, "XGBClassifier")

    def test_evaluate_predictions_returns_expected_metric_keys(self):
        y_true = np.array([0, 0, 1, 1])
        y_probability = np.array([0.1, 0.4, 0.6, 0.9])

        metrics = evaluate_predictions(y_true, y_probability, threshold=0.5)

        self.assertEqual(
            set(metrics),
            {
                "roc_auc",
                "pr_auc",
                "precision",
                "recall",
                "f1",
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            },
        )
        self.assertEqual(metrics["true_positives"], 2)
        self.assertEqual(metrics["true_negatives"], 2)

    def test_select_threshold_prefers_best_f1_that_meets_recall_floor(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_probability = np.array([0.1, 0.35, 0.45, 0.8, 0.4, 0.6, 0.9, 0.95])
        table = build_threshold_table(y_true, y_probability, thresholds=[0.3, 0.5, 0.7])

        selected = select_threshold(table, recall_floor=0.75)

        self.assertEqual(selected["threshold"], 0.5)
        self.assertGreaterEqual(selected["recall"], 0.75)

    def test_select_threshold_falls_back_to_best_f1_when_recall_floor_not_met(self):
        y_true = np.array([0, 0, 1, 1])
        y_probability = np.array([0.1, 0.2, 0.3, 0.4])
        table = build_threshold_table(y_true, y_probability, thresholds=[0.5, 0.7])

        selected = select_threshold(table, recall_floor=0.75)

        self.assertEqual(selected["threshold"], 0.5)
        self.assertFalse(selected["meets_recall_floor"])


if __name__ == "__main__":
    unittest.main()
