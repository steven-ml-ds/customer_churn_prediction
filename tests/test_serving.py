import tempfile
import unittest
from pathlib import Path

import pandas as pd

from churn_prediction.serving import (
    DEFAULT_MODEL_THRESHOLD,
    load_model_bundle,
    predict_churn,
    save_model_bundle,
    train_selected_model,
)


def make_training_frame():
    rows = []
    examples = [
        ("A", "Female", 0, "Yes", "No", 1, "No", "No phone service", "DSL", "No", "Yes", "No", "No", "No", "No", "Month-to-month", "Yes", "Electronic check", 29.85, 29.85, 1),
        ("B", "Male", 0, "No", "No", 34, "Yes", "No", "DSL", "Yes", "No", "Yes", "No", "No", "No", "One year", "No", "Mailed check", 56.95, 1889.50, 0),
        ("C", "Male", 1, "No", "No", 2, "Yes", "No", "Fiber optic", "No", "No", "No", "No", "Yes", "Yes", "Month-to-month", "Yes", "Electronic check", 90.00, 180.00, 1),
        ("D", "Female", 0, "Yes", "Yes", 60, "Yes", "Yes", "No", "No internet service", "No internet service", "No internet service", "No internet service", "No internet service", "No internet service", "Two year", "No", "Credit card (automatic)", 20.00, 1200.00, 0),
    ]
    columns = [
        "customer_id",
        "gender",
        "senior_citizen",
        "partner",
        "dependents",
        "tenure",
        "phone_service",
        "multiple_lines",
        "internet_service",
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_tv",
        "streaming_movies",
        "contract",
        "paperless_billing",
        "payment_method",
        "monthly_charges",
        "total_charges",
        "churn",
    ]
    for _ in range(4):
        rows.extend(examples)
    return pd.DataFrame(rows, columns=columns)


class ServingUtilsTest(unittest.TestCase):
    def test_train_save_load_and_predict_model_bundle(self):
        bundle = train_selected_model(make_training_frame())
        self.assertEqual(bundle["threshold"], DEFAULT_MODEL_THRESHOLD)
        self.assertEqual(bundle["model_name"], "logistic_regression")

        payload = {
            "gender": "Female",
            "senior_citizen": 0,
            "partner": "No",
            "dependents": "No",
            "tenure": 3,
            "phone_service": "Yes",
            "multiple_lines": "No",
            "internet_service": "Fiber optic",
            "online_security": "No",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "Yes",
            "streaming_movies": "Yes",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Electronic check",
            "monthly_charges": 89.9,
            "total_charges": 269.7,
        }
        prediction = predict_churn(bundle, payload)
        self.assertGreaterEqual(prediction["churn_probability"], 0.0)
        self.assertLessEqual(prediction["churn_probability"], 1.0)
        self.assertIn(prediction["prediction"], [0, 1])
        self.assertIn(prediction["risk_label"], ["low", "high"])

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.joblib"
            save_model_bundle(bundle, model_path)
            loaded = load_model_bundle(model_path)
            loaded_prediction = predict_churn(loaded, payload)

        self.assertEqual(loaded["threshold"], DEFAULT_MODEL_THRESHOLD)
        self.assertEqual(loaded_prediction["prediction"], prediction["prediction"])


if __name__ == "__main__":
    unittest.main()
