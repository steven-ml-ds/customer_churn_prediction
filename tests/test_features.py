import unittest

import pandas as pd

from churn_prediction.features import (
    build_preprocessor,
    get_feature_columns,
    split_features_target,
)


class FeatureUtilsTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "customer_id": [1, 2, 3],
                "age": [30, 42, 51],
                "gender": ["Female", "Male", "Female"],
                "tenure": [12, 24, 36],
                "usage_frequency": [20, 10, 5],
                "support_calls": [1, 4, 8],
                "payment_delay": [0, 12, 28],
                "subscription_type": ["Basic", "Premium", "Standard"],
                "contract_length": ["Monthly", "Annual", "Quarterly"],
                "total_spend": [200, 600, 900],
                "last_interaction": [2, 10, 24],
                "churn": [0, 1, 1],
            }
        )

    def test_split_features_target_excludes_identifier_and_target(self):
        features, target = split_features_target(self.frame)

        self.assertNotIn("customer_id", features.columns)
        self.assertNotIn("churn", features.columns)
        self.assertEqual(target.tolist(), [0, 1, 1])

    def test_get_feature_columns_can_remove_only_contract_length(self):
        with_contract = get_feature_columns(include_contract_length=True)
        without_contract = get_feature_columns(include_contract_length=False)

        self.assertIn("contract_length", with_contract)
        self.assertNotIn("contract_length", without_contract)
        self.assertEqual(set(with_contract) - set(without_contract), {"contract_length"})

    def test_preprocessor_handles_unseen_categorical_values(self):
        train_features, _ = split_features_target(self.frame)
        preprocessor = build_preprocessor(include_contract_length=True)
        preprocessor.fit(train_features)

        transformed = preprocessor.transform(
            pd.DataFrame(
                {
                    "age": [44],
                    "gender": ["Nonbinary"],
                    "tenure": [10],
                    "usage_frequency": [12],
                    "support_calls": [3],
                    "payment_delay": [4],
                    "subscription_type": ["Enterprise"],
                    "contract_length": ["Weekly"],
                    "total_spend": [500],
                    "last_interaction": [8],
                }
            )
        )

        self.assertEqual(transformed.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
