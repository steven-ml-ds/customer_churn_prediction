import tempfile
import unittest
from pathlib import Path

import pandas as pd

from churn_prediction.data import (
    clean_column_name,
    load_raw_data,
    standardize_columns,
    validate_churn_dataset,
)


class DataUtilsTest(unittest.TestCase):
    def test_clean_column_name_converts_label_to_snake_case(self):
        self.assertEqual(clean_column_name("Usage Frequency"), "usage_frequency")
        self.assertEqual(clean_column_name(" CustomerID "), "customer_id")
        self.assertEqual(clean_column_name("Subscription Type"), "subscription_type")

    def test_standardize_columns_returns_copy_with_snake_case_columns(self):
        original = pd.DataFrame(
            {
                "CustomerID": [1],
                "Usage Frequency": [14],
                "Support Calls": [5],
                "Subscription Type": ["Standard"],
                "Contract Length": ["Annual"],
                "Total Spend": [932],
                "Last Interaction": [17],
                "Churn": [1],
            }
        )

        standardized = standardize_columns(original)

        self.assertEqual(
            list(standardized.columns),
            [
                "customer_id",
                "usage_frequency",
                "support_calls",
                "subscription_type",
                "contract_length",
                "total_spend",
                "last_interaction",
                "churn",
            ],
        )
        self.assertEqual(list(original.columns)[0], "CustomerID")

    def test_validate_churn_dataset_returns_quality_summary(self):
        frame = pd.DataFrame(
            {
                "customer_id": [1, 1, 2],
                "age": [30, 30, None],
                "gender": ["Female", "Female", "Male"],
                "tenure": [39, 39, 12],
                "usage_frequency": [14, 14, 3],
                "support_calls": [5, 5, 0],
                "payment_delay": [18, 18, 0],
                "subscription_type": ["Standard", "Standard", "Basic"],
                "contract_length": ["Annual", "Annual", "Monthly"],
                "total_spend": [932, 932, 120],
                "last_interaction": [17, 17, 2],
                "churn": [1, 1, 0],
            }
        )

        summary = validate_churn_dataset(frame)

        self.assertEqual(summary["row_count"], 3)
        self.assertEqual(summary["column_count"], 12)
        self.assertEqual(summary["fully_missing_rows"], 0)
        self.assertEqual(summary["churn_counts"], {1: 2, 0: 1})
        self.assertEqual(summary["missing_values"]["age"], 1)
        self.assertEqual(summary["duplicate_customer_ids"], 1)
        self.assertEqual(summary["invalid_churn_values"], [])

    def test_validate_churn_dataset_counts_fully_missing_rows(self):
        frame = pd.DataFrame(
            {
                "customer_id": [1, None],
                "age": [30, None],
                "churn": [1, None],
            }
        )

        summary = validate_churn_dataset(frame)

        self.assertEqual(summary["fully_missing_rows"], 1)

    def test_load_raw_data_reads_expected_training_and_testing_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            train_path = data_dir / "customer_churn_dataset-training-master.csv"
            test_path = data_dir / "customer_churn_dataset-testing-master.csv"

            train_path.write_text(
                "CustomerID,Age,Gender,Tenure,Usage Frequency,Support Calls,"
                "Payment Delay,Subscription Type,Contract Length,Total Spend,"
                "Last Interaction,Churn\n"
                "2,30,Female,39,14,5,18,Standard,Annual,932,17,1\n",
                encoding="utf-8",
            )
            test_path.write_text(
                "CustomerID,Age,Gender,Tenure,Usage Frequency,Support Calls,"
                "Payment Delay,Subscription Type,Contract Length,Total Spend,"
                "Last Interaction,Churn\n"
                "1,22,Female,25,14,4,27,Basic,Monthly,598,9,1\n",
                encoding="utf-8",
            )

            train_df, test_df = load_raw_data(data_dir)

        self.assertEqual(train_df.shape, (1, 12))
        self.assertEqual(test_df.shape, (1, 12))
        self.assertEqual(train_df.loc[0, "CustomerID"], 2)
        self.assertEqual(test_df.loc[0, "CustomerID"], 1)


if __name__ == "__main__":
    unittest.main()
