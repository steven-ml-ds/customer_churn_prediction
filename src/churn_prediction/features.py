"""Feature preparation helpers for churn modeling."""

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "senior_citizen",
    "tenure",
    "monthly_charges",
    "total_charges",
]
CATEGORICAL_FEATURES = [
    "gender",
    "partner",
    "dependents",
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
]
TARGET_COLUMN = "churn"
IDENTIFIER_COLUMNS = ["customer_id"]


def get_feature_columns() -> List[str]:
    """Return Telco churn model feature columns."""
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES


def split_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned churn dataframe into feature matrix and target vector."""
    feature_columns = get_feature_columns()
    return df[feature_columns].copy(), df[TARGET_COLUMN].astype("int64").copy()


def build_preprocessor() -> ColumnTransformer:
    """Build the preprocessing transformer for numeric and categorical churn features."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
