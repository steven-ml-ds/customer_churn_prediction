import unittest

import pandas as pd

from churn_prediction.explainability import get_transformed_feature_names
from churn_prediction.features import build_preprocessor, split_features_target


class ExplainabilityUtilsTest(unittest.TestCase):
    def test_get_transformed_feature_names_returns_readable_names(self):
        frame = pd.DataFrame(
            {
                "customer_id": [1, 2],
                "age": [30, 42],
                "gender": ["Female", "Male"],
                "tenure": [12, 24],
                "usage_frequency": [20, 10],
                "support_calls": [1, 4],
                "payment_delay": [0, 12],
                "subscription_type": ["Basic", "Premium"],
                "contract_length": ["Monthly", "Annual"],
                "total_spend": [200, 600],
                "last_interaction": [2, 10],
                "churn": [0, 1],
            }
        )
        features, _ = split_features_target(frame)
        preprocessor = build_preprocessor(include_contract_length=True)
        preprocessor.fit(features)

        names = get_transformed_feature_names(preprocessor)

        self.assertIn("age", names)
        self.assertIn("gender_Female", names)
        self.assertIn("contract_length_Monthly", names)
        self.assertNotIn("numeric__age", names)


if __name__ == "__main__":
    unittest.main()
