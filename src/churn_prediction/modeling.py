"""Model training and evaluation helpers for churn prediction."""

from typing import Dict, Iterable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from churn_prediction.features import build_preprocessor


DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def build_candidate_models(
    include_contract_length: bool = True,
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """Return candidate model pipelines for churn prediction."""
    return {
        "dummy_prior": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(include_contract_length)),
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(include_contract_length)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        solver="liblinear",
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(include_contract_length)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=80,
                        min_samples_leaf=25,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(include_contract_length)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=120,
                        learning_rate=0.08,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def predict_positive_probability(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return churn probability for the positive class."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(features)
        return 1 / (1 + np.exp(-scores))
    raise TypeError("Model must expose predict_proba or decision_function")


def evaluate_predictions(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate churn probabilities at a specific classification threshold."""
    y_pred = (np.asarray(y_probability) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "pr_auc": float(average_precision_score(y_true, y_probability)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def build_threshold_table(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
) -> pd.DataFrame:
    """Return precision, recall, and F1 for each threshold."""
    rows = []
    for threshold in thresholds:
        metrics = evaluate_predictions(y_true, y_probability, threshold=float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        )
    return pd.DataFrame(rows)


def select_threshold(
    threshold_table: pd.DataFrame,
    recall_floor: float = 0.75,
) -> Dict[str, float]:
    """Select the highest-F1 threshold that meets the recall floor."""
    eligible = threshold_table[threshold_table["recall"] >= recall_floor]
    meets_floor = not eligible.empty
    candidates = eligible if meets_floor else threshold_table
    selected = candidates.sort_values(
        ["f1", "recall", "precision", "threshold"],
        ascending=[False, False, False, True],
    ).iloc[0]
    return {
        "threshold": float(selected["threshold"]),
        "precision": float(selected["precision"]),
        "recall": float(selected["recall"]),
        "f1": float(selected["f1"]),
        "meets_recall_floor": bool(meets_floor),
    }
