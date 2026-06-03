"""Data loading and validation helpers for the churn project."""

from pathlib import Path
from typing import Dict, List, Tuple, Union
import re

import pandas as pd


TRAIN_FILE = "customer_churn_dataset-training-master.csv"
TEST_FILE = "customer_churn_dataset-testing-master.csv"
CLEAN_COLUMN_ORDER = [
    "customer_id",
    "age",
    "gender",
    "tenure",
    "usage_frequency",
    "support_calls",
    "payment_delay",
    "subscription_type",
    "contract_length",
    "total_spend",
    "last_interaction",
    "churn",
]
FEATURE_COLUMNS = [
    "age",
    "gender",
    "tenure",
    "usage_frequency",
    "support_calls",
    "payment_delay",
    "subscription_type",
    "contract_length",
    "total_spend",
    "last_interaction",
]


def clean_column_name(column: str) -> str:
    """Convert a source column label into Python-friendly snake case."""
    normalized = column.strip()
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", normalized)
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", normalized)
    normalized = normalized.strip("_")
    return normalized.lower()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a dataframe with snake case column names."""
    standardized = df.copy()
    standardized.columns = [clean_column_name(column) for column in standardized.columns]
    return standardized


def clean_churn_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned churn dataframe ready for EDA and modeling."""
    cleaned = standardize_columns(df)
    cleaned = cleaned.dropna(how="all").copy()

    missing_columns = [column for column in CLEAN_COLUMN_ORDER if column not in cleaned.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    invalid_churn_values = sorted(
        value for value in cleaned["churn"].dropna().unique().tolist() if value not in (0, 1)
    )
    if invalid_churn_values:
        raise ValueError(f"Invalid churn values: {invalid_churn_values}")

    if cleaned["customer_id"].isna().any():
        raise ValueError("customer_id contains missing values after removing fully empty rows")
    if cleaned["churn"].isna().any():
        raise ValueError("churn contains missing values after removing fully empty rows")

    cleaned = cleaned[CLEAN_COLUMN_ORDER].copy()
    cleaned["customer_id"] = cleaned["customer_id"].astype("int64")
    cleaned["churn"] = cleaned["churn"].astype("int64")
    return cleaned


def validate_churn_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Return a compact data quality summary for a churn dataframe."""
    missing_values = df.isna().sum().astype(int).to_dict()
    fully_missing_rows = int(df.isna().all(axis=1).sum())

    churn_counts: Dict[object, int] = {}
    invalid_churn_values: List[object] = []
    if "churn" in df.columns:
        churn_counts = df["churn"].value_counts(dropna=False).astype(int).to_dict()
        invalid_churn_values = sorted(
            value for value in df["churn"].dropna().unique().tolist() if value not in (0, 1)
        )

    duplicate_customer_ids = 0
    if "customer_id" in df.columns:
        duplicate_customer_ids = int(df["customer_id"].duplicated().sum())

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "fully_missing_rows": fully_missing_rows,
        "missing_values": missing_values,
        "churn_counts": churn_counts,
        "invalid_churn_values": invalid_churn_values,
        "duplicate_customer_ids": duplicate_customer_ids,
    }


def load_raw_data(
    data_dir: Union[Path, str] = Path("data/raw"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the prepared raw training and testing CSV files."""
    data_path = Path(data_dir)
    train_df = pd.read_csv(data_path / TRAIN_FILE)
    test_df = pd.read_csv(data_path / TEST_FILE)
    return train_df, test_df


def load_clean_data(
    data_dir: Union[Path, str] = Path("data/raw"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and clean the prepared training and testing CSV files."""
    train_df, test_df = load_raw_data(data_dir)
    return clean_churn_dataset(train_df), clean_churn_dataset(test_df)
