"""Utilities for training, saving, loading, and serving churn predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn_prediction.features import get_feature_columns, build_preprocessor, split_features_target
from churn_prediction.modeling import predict_positive_probability


DEFAULT_MODEL_PATH = Path("models/churn_model.joblib")
DEFAULT_MODEL_THRESHOLD = 0.54
MODEL_NAME = "logistic_regression"
MODEL_VERSION = "iteration-2.1"


def build_selected_pipeline(random_state: int = 42) -> Pipeline:
    """Build the selected Iteration 2.1 model pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_selected_model(df: pd.DataFrame, random_state: int = 42) -> Dict[str, object]:
    """Train the selected churn model and return a serializable model bundle."""
    features, target = split_features_target(df)
    pipeline = build_selected_pipeline(random_state=random_state)
    pipeline.fit(features, target)
    return {
        "model": pipeline,
        "threshold": DEFAULT_MODEL_THRESHOLD,
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "feature_columns": get_feature_columns(),
    }


def save_model_bundle(bundle: Mapping[str, object], output_path: Path) -> None:
    """Save a model bundle to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(bundle), output_path)


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, object]:
    """Load a saved model bundle from disk."""
    return joblib.load(model_path)


def payload_to_frame(payload: Mapping[str, object]) -> pd.DataFrame:
    """Convert one API payload into a feature dataframe."""
    return pd.DataFrame([dict(payload)])


def risk_label(prediction: int) -> str:
    """Return a compact risk label for a binary churn prediction."""
    return "high" if prediction == 1 else "low"


def predict_churn(bundle: Mapping[str, object], payload: Mapping[str, object]) -> Dict[str, object]:
    """Predict churn probability and label for one customer payload."""
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    features = payload_to_frame(payload)
    probability = float(predict_positive_probability(model, features)[0])
    prediction = int(probability >= threshold)
    return {
        "churn_probability": probability,
        "threshold": threshold,
        "prediction": prediction,
        "risk_label": risk_label(prediction),
        "model_name": bundle.get("model_name", MODEL_NAME),
        "model_version": bundle.get("model_version", MODEL_VERSION),
    }
