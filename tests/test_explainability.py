import unittest

import pandas as pd

from churn_prediction.explainability import get_transformed_feature_names
from churn_prediction.features import build_preprocessor, split_features_target


class ExplainabilityUtilsTest(unittest.TestCase):
    def test_get_transformed_feature_names_returns_readable_names(self):
        frame = pd.DataFrame(
            {
                "customer_id": ["7590-VHVEG", "5575-GNVDE"],
                "gender": ["Female", "Male"],
                "senior_citizen": [0, 0],
                "partner": ["Yes", "No"],
                "dependents": ["No", "No"],
                "tenure": [1, 34],
                "phone_service": ["No", "Yes"],
                "multiple_lines": ["No phone service", "No"],
                "internet_service": ["DSL", "DSL"],
                "online_security": ["No", "Yes"],
                "online_backup": ["Yes", "No"],
                "device_protection": ["No", "Yes"],
                "tech_support": ["No", "No"],
                "streaming_tv": ["No", "No"],
                "streaming_movies": ["No", "No"],
                "contract": ["Month-to-month", "One year"],
                "paperless_billing": ["Yes", "No"],
                "payment_method": ["Electronic check", "Mailed check"],
                "monthly_charges": [29.85, 56.95],
                "total_charges": [29.85, 1889.50],
                "churn": [0, 1],
            }
        )
        features, _ = split_features_target(frame)
        preprocessor = build_preprocessor()
        preprocessor.fit(features)

        names = get_transformed_feature_names(preprocessor)

        self.assertIn("monthly_charges", names)
        self.assertIn("gender_Female", names)
        self.assertIn("contract_Month-to-month", names)
        self.assertNotIn("numeric__monthly_charges", names)


if __name__ == "__main__":
    unittest.main()
