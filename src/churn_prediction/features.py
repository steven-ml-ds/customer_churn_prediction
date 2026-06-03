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
ENGINEERED_NUMERIC_FEATURES = [
    "charges_per_tenure",
    "has_long_term_contract",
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
ENGINEERED_CATEGORICAL_FEATURES = [
    "tenure_group",
]
TARGET_COLUMN = "churn"
IDENTIFIER_COLUMNS = ["customer_id"]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the dataframe with small, interpretable churn features."""
    engineered = df.copy()
    engineered["tenure_group"] = pd.cut(
        engineered["tenure"],
        bins=[-1, 12, 36, float("inf")],
        labels=["new", "established", "loyal"],
    ).astype("object")
    engineered["charges_per_tenure"] = (
        engineered["total_charges"] / engineered["tenure"].replace(0, pd.NA)
    ).fillna(engineered["monthly_charges"])
    engineered["has_long_term_contract"] = (
        engineered["contract"].isin(["One year", "Two year"]).astype("int64")
    )
    return engineered


def get_feature_columns(include_engineered: bool = False) -> List[str]:
    """Return Telco churn model feature columns."""
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    if include_engineered:
        columns = columns + ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
    return columns


def split_features_target(
    df: pd.DataFrame,
    include_engineered: bool = False,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned churn dataframe into feature matrix and target vector."""
    if include_engineered:
        df = add_engineered_features(df)
    feature_columns = get_feature_columns(include_engineered=include_engineered)
    return df[feature_columns].copy(), df[TARGET_COLUMN].astype("int64").copy()


def build_preprocessor(include_engineered: bool = False) -> ColumnTransformer:
    """Build the preprocessing transformer for numeric and categorical churn features."""
    numeric_features = NUMERIC_FEATURES.copy()
    categorical_features = CATEGORICAL_FEATURES.copy()
    if include_engineered:
        numeric_features += ENGINEERED_NUMERIC_FEATURES
        categorical_features += ENGINEERED_CATEGORICAL_FEATURES
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
