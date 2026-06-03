"""Model training and evaluation helpers for churn prediction."""

from typing import Dict, Iterable

import numpy as np
import pandas as pd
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
from xgboost import XGBClassifier

from churn_prediction.features import build_preprocessor


DEFAULT_THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def build_candidate_models(
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """Return candidate model pipelines for churn prediction."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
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
        "xgboost": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=120,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def _format_float(value: float) -> str:
    return str(value).replace(".", "_")


def build_tuned_candidate_models(
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """Return a compact deterministic set of tuned model candidate pipelines."""
    candidates: Dict[str, Pipeline] = {}

    for c_value in [0.1, 1.0, 3.0, 10.0]:
        for class_weight in [None, "balanced"]:
            weight_label = "balanced" if class_weight == "balanced" else "none"
            candidates[f"logistic_regression__c_{_format_float(c_value)}__{weight_label}"] = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    (
                        "model",
                        LogisticRegression(
                            C=c_value,
                            max_iter=1000,
                            solver="liblinear",
                            class_weight=class_weight,
                            random_state=random_state,
                        ),
                    ),
                ]
            )

    scale_pos_weight = 2.76
    for max_depth in [2, 3]:
        for learning_rate in [0.03, 0.05]:
            for n_estimators in [120, 200, 300]:
                candidates[
                    "xgboost"
                    f"__depth_{max_depth}"
                    f"__lr_{_format_float(learning_rate)}"
                    f"__estimators_{n_estimators}"
                    f"__spw_{_format_float(scale_pos_weight)}"
                ] = Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        (
                            "model",
                            XGBClassifier(
                                n_estimators=n_estimators,
                                max_depth=max_depth,
                                learning_rate=learning_rate,
                                subsample=0.9,
                                colsample_bytree=0.9,
                                scale_pos_weight=scale_pos_weight,
                                eval_metric="logloss",
                                random_state=random_state,
                                n_jobs=1,
                            ),
                        ),
                    ]
                )
    return candidates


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


def select_best_candidate(
    results: pd.DataFrame,
    recall_floor: float = 0.75,
    preferred_model_name: str = "logistic_regression",
    simplicity_margin: float = 0.005,
) -> Dict[str, object]:
    """Select the best candidate by validation F1 among rows meeting recall floor."""
    eligible = results[results["selected_validation_recall"] >= recall_floor]
    meets_floor = not eligible.empty
    candidates = eligible if meets_floor else results
    ranked = candidates.sort_values(
        ["selected_validation_f1", "selected_validation_recall", "candidate_name"],
        ascending=[False, False, True],
    )
    selected = ranked.iloc[0]
    if preferred_model_name and "model_name" in ranked.columns:
        best_f1 = float(selected["selected_validation_f1"])
        preferred = ranked[
            (ranked["model_name"] == preferred_model_name)
            & (ranked["selected_validation_f1"] >= best_f1 - simplicity_margin)
        ]
        if not preferred.empty:
            selected = preferred.iloc[0]
    selected_dict = selected.to_dict()
    selected_dict["meets_recall_floor"] = bool(meets_floor)
    return selected_dict
