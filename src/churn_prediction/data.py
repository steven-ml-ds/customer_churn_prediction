"""Data loading and validation helpers for the churn project."""

from pathlib import Path
from typing import Dict, List, Tuple, Union
import re

import pandas as pd


TRAIN_FILE = "customer_churn_dataset-training-master.csv"
TEST_FILE = "customer_churn_dataset-testing-master.csv"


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
