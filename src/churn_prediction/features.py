"""Feature preparation helpers for churn modeling."""

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "age",
    "tenure",
    "usage_frequency",
    "support_calls",
    "payment_delay",
    "total_spend",
    "last_interaction",
]
CATEGORICAL_FEATURES = ["gender", "subscription_type", "contract_length"]
TARGET_COLUMN = "churn"
IDENTIFIER_COLUMNS = ["customer_id"]


def get_feature_columns(include_contract_length: bool = True) -> List[str]:
    """Return model feature columns, optionally excluding contract length."""
    categorical_features = CATEGORICAL_FEATURES.copy()
    if not include_contract_length:
        categorical_features.remove("contract_length")
    return NUMERIC_FEATURES + categorical_features


def split_features_target(
    df: pd.DataFrame,
    include_contract_length: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned churn dataframe into feature matrix and target vector."""
    feature_columns = get_feature_columns(include_contract_length=include_contract_length)
    return df[feature_columns].copy(), df[TARGET_COLUMN].astype("int64").copy()


def build_preprocessor(include_contract_length: bool = True) -> ColumnTransformer:
    """Build the preprocessing transformer for numeric and categorical churn features."""
    categorical_features = [
        column
        for column in CATEGORICAL_FEATURES
        if include_contract_length or column != "contract_length"
    ]
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
