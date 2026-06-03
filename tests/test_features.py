import unittest

import pandas as pd

from churn_prediction.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    get_feature_columns,
    split_features_target,
)


class FeatureUtilsTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "customer_id": ["A", "B", "C"],
                "gender": ["Female", "Male", "Female"],
                "senior_citizen": [0, 1, 0],
                "partner": ["Yes", "No", "No"],
                "dependents": ["No", "No", "Yes"],
                "tenure": [1, 10, 24],
                "phone_service": ["No", "Yes", "Yes"],
                "multiple_lines": ["No phone service", "No", "Yes"],
                "internet_service": ["DSL", "Fiber optic", "No"],
                "online_security": ["No", "No", "No internet service"],
                "online_backup": ["Yes", "No", "No internet service"],
                "device_protection": ["No", "No", "No internet service"],
                "tech_support": ["No", "No", "No internet service"],
                "streaming_tv": ["No", "Yes", "No internet service"],
                "streaming_movies": ["No", "Yes", "No internet service"],
                "contract": ["Month-to-month", "One year", "Two year"],
                "paperless_billing": ["Yes", "No", "No"],
                "payment_method": [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                ],
                "monthly_charges": [29.85, 70.0, 20.0],
                "total_charges": [29.85, 700.0, 480.0],
                "churn": [0, 1, 0],
            }
        )

    def test_split_features_target_excludes_identifier_and_target(self):
        features, target = split_features_target(self.frame)

        self.assertNotIn("customer_id", features.columns)
        self.assertNotIn("churn", features.columns)
        self.assertEqual(target.tolist(), [0, 1, 0])

    def test_get_feature_columns_returns_telco_model_columns(self):
        columns = get_feature_columns()

        self.assertEqual(columns, NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        self.assertIn("monthly_charges", columns)
        self.assertIn("total_charges", columns)
        self.assertIn("contract", columns)

    def test_preprocessor_handles_unseen_categorical_values(self):
        train_features, _ = split_features_target(self.frame)
        preprocessor = build_preprocessor()
        preprocessor.fit(train_features)

        transformed = preprocessor.transform(
            pd.DataFrame(
                {
                    "senior_citizen": [1],
                    "tenure": [5],
                    "monthly_charges": [42.0],
                    "total_charges": [210.0],
                    "gender": ["Nonbinary"],
                    "partner": ["Unknown"],
                    "dependents": ["No"],
                    "phone_service": ["Yes"],
                    "multiple_lines": ["Unknown"],
                    "internet_service": ["Satellite"],
                    "online_security": ["No"],
                    "online_backup": ["No"],
                    "device_protection": ["No"],
                    "tech_support": ["No"],
                    "streaming_tv": ["No"],
                    "streaming_movies": ["No"],
                    "contract": ["Weekly"],
                    "paperless_billing": ["Yes"],
                    "payment_method": ["Crypto"],
                }
            )
        )

        self.assertEqual(transformed.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
