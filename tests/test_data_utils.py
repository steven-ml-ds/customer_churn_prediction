import tempfile
import unittest
from pathlib import Path

import pandas as pd

from churn_prediction.data import (
    CLEAN_COLUMN_ORDER,
    RAW_FILE,
    clean_churn_dataset,
    clean_column_name,
    load_clean_data,
    load_raw_data,
    standardize_columns,
    validate_churn_dataset,
)


class DataUtilsTest(unittest.TestCase):
    def test_clean_column_name_converts_telco_labels_to_snake_case(self):
        self.assertEqual(clean_column_name("customerID"), "customer_id")
        self.assertEqual(clean_column_name("SeniorCitizen"), "senior_citizen")
        self.assertEqual(clean_column_name("MonthlyCharges"), "monthly_charges")
        self.assertEqual(clean_column_name("PaymentMethod"), "payment_method")

    def test_standardize_columns_returns_copy_with_snake_case_columns(self):
        original = pd.DataFrame(
            {
                "customerID": ["abc"],
                "SeniorCitizen": [0],
                "MonthlyCharges": [29.85],
                "TotalCharges": ["29.85"],
                "Churn": ["No"],
            }
        )

        standardized = standardize_columns(original)

        self.assertEqual(
            list(standardized.columns),
            ["customer_id", "senior_citizen", "monthly_charges", "total_charges", "churn"],
        )
        self.assertEqual(list(original.columns)[0], "customerID")

    def test_clean_churn_dataset_converts_target_and_total_charges(self):
        frame = pd.DataFrame(
            {
                "customerID": ["A", "B", "C"],
                "gender": ["Female", "Male", "Female"],
                "SeniorCitizen": [0, 1, 0],
                "Partner": ["Yes", "No", "No"],
                "Dependents": ["No", "No", "Yes"],
                "tenure": [1, 10, 0],
                "PhoneService": ["No", "Yes", "Yes"],
                "MultipleLines": ["No phone service", "No", "Yes"],
                "InternetService": ["DSL", "Fiber optic", "No"],
                "OnlineSecurity": ["No", "No", "No internet service"],
                "OnlineBackup": ["Yes", "No", "No internet service"],
                "DeviceProtection": ["No", "No", "No internet service"],
                "TechSupport": ["No", "No", "No internet service"],
                "StreamingTV": ["No", "Yes", "No internet service"],
                "StreamingMovies": ["No", "Yes", "No internet service"],
                "Contract": ["Month-to-month", "One year", "Two year"],
                "PaperlessBilling": ["Yes", "No", "No"],
                "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
                "MonthlyCharges": [29.85, 70.0, 20.0],
                "TotalCharges": ["29.85", "700.0", " "],
                "Churn": ["No", "Yes", "No"],
            }
        )

        cleaned = clean_churn_dataset(frame)

        self.assertEqual(cleaned.shape, (2, 21))
        self.assertEqual(list(cleaned.columns), CLEAN_COLUMN_ORDER)
        self.assertEqual(cleaned["customer_id"].tolist(), ["A", "B"])
        self.assertEqual(cleaned["churn"].tolist(), [0, 1])
        self.assertTrue(pd.api.types.is_float_dtype(cleaned["total_charges"]))
        self.assertTrue(pd.api.types.is_integer_dtype(cleaned["churn"]))

    def test_clean_churn_dataset_rejects_invalid_churn_labels(self):
        frame = pd.DataFrame(
            {
                "customerID": ["A"],
                "gender": ["Female"],
                "SeniorCitizen": [0],
                "Partner": ["Yes"],
                "Dependents": ["No"],
                "tenure": [1],
                "PhoneService": ["No"],
                "MultipleLines": ["No phone service"],
                "InternetService": ["DSL"],
                "OnlineSecurity": ["No"],
                "OnlineBackup": ["Yes"],
                "DeviceProtection": ["No"],
                "TechSupport": ["No"],
                "StreamingTV": ["No"],
                "StreamingMovies": ["No"],
                "Contract": ["Month-to-month"],
                "PaperlessBilling": ["Yes"],
                "PaymentMethod": ["Electronic check"],
                "MonthlyCharges": [29.85],
                "TotalCharges": ["29.85"],
                "Churn": ["Maybe"],
            }
        )

        with self.assertRaisesRegex(ValueError, "Invalid churn values"):
            clean_churn_dataset(frame)

    def test_validate_churn_dataset_returns_quality_summary(self):
        frame = pd.DataFrame(
            {
                "customer_id": ["A", "A", "B"],
                "gender": ["Female", "Female", "Male"],
                "total_charges": [29.85, 29.85, None],
                "churn": [0, 0, 1],
            }
        )

        summary = validate_churn_dataset(frame)

        self.assertEqual(summary["row_count"], 3)
        self.assertEqual(summary["column_count"], 4)
        self.assertEqual(summary["churn_counts"], {0: 2, 1: 1})
        self.assertEqual(summary["missing_values"]["total_charges"], 1)
        self.assertEqual(summary["duplicate_customer_ids"], 1)

    def test_load_raw_data_reads_telco_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            path = data_dir / RAW_FILE
            path.write_text(
                "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,"
                "PhoneService,MultipleLines,InternetService,OnlineSecurity,"
                "OnlineBackup,DeviceProtection,TechSupport,StreamingTV,"
                "StreamingMovies,Contract,PaperlessBilling,PaymentMethod,"
                "MonthlyCharges,TotalCharges,Churn\n"
                "A,Female,0,Yes,No,1,No,No phone service,DSL,No,Yes,No,No,No,No,"
                "Month-to-month,Yes,Electronic check,29.85,29.85,No\n",
                encoding="utf-8",
            )

            raw = load_raw_data(data_dir)

        self.assertEqual(raw.shape, (1, 21))
        self.assertEqual(raw.loc[0, "customerID"], "A")

    def test_load_clean_data_returns_expected_project_row_counts(self):
        cleaned = load_clean_data()

        self.assertEqual(cleaned.shape, (7032, 21))
        self.assertEqual(cleaned["churn"].value_counts().to_dict(), {0: 5163, 1: 1869})


if __name__ == "__main__":
    unittest.main()
