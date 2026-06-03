import unittest

import numpy as np
import pandas as pd

from churn_prediction.modeling import (
    build_candidate_models,
    build_tuned_candidate_models,
    build_threshold_table,
    evaluate_predictions,
    select_best_candidate,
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

    def test_build_tuned_candidate_models_returns_named_hyperparameter_candidates(self):
        models = build_tuned_candidate_models(random_state=42)

        self.assertGreaterEqual(len(models), 10)
        self.assertIn("logistic_regression__c_0_1__balanced", models)
        self.assertIn("xgboost__depth_3__lr_0_05__estimators_200__spw_2_76", models)
        self.assertEqual(
            models["logistic_regression__c_0_1__balanced"].named_steps["model"].__class__.__name__,
            "LogisticRegression",
        )
        self.assertEqual(
            models["xgboost__depth_3__lr_0_05__estimators_200__spw_2_76"]
            .named_steps["model"]
            .__class__.__name__,
            "XGBClassifier",
        )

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

    def test_select_best_candidate_prefers_best_f1_under_recall_constraint(self):
        results = pd.DataFrame(
            [
                {
                    "candidate_name": "high_precision",
                    "model_name": "xgboost",
                    "selected_validation_recall": 0.70,
                    "selected_validation_f1": 0.80,
                },
                {
                    "candidate_name": "balanced",
                    "model_name": "xgboost",
                    "selected_validation_recall": 0.76,
                    "selected_validation_f1": 0.62,
                },
                {
                    "candidate_name": "recall_heavy",
                    "model_name": "logistic_regression",
                    "selected_validation_recall": 0.90,
                    "selected_validation_f1": 0.60,
                },
            ]
        )

        selected = select_best_candidate(results, recall_floor=0.75)

        self.assertEqual(selected["candidate_name"], "balanced")
        self.assertTrue(selected["meets_recall_floor"])

    def test_select_best_candidate_prefers_logistic_when_within_simplicity_margin(self):
        results = pd.DataFrame(
            [
                {
                    "candidate_name": "xgboost_best",
                    "model_name": "xgboost",
                    "selected_validation_recall": 0.82,
                    "selected_validation_f1": 0.635,
                },
                {
                    "candidate_name": "logistic_close",
                    "model_name": "logistic_regression",
                    "selected_validation_recall": 0.78,
                    "selected_validation_f1": 0.632,
                },
            ]
        )

        selected = select_best_candidate(results, recall_floor=0.75, simplicity_margin=0.005)

        self.assertEqual(selected["candidate_name"], "logistic_close")


if __name__ == "__main__":
    unittest.main()
