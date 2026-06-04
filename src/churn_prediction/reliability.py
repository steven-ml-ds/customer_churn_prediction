"""Model reliability and local explanation helpers."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calculate expected calibration error using equal-width probability bins."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    bins = np.linspace(0, 1, n_bins + 1)
    total = len(probabilities)
    error = 0.0
    for lower, upper in zip(bins[:-1], bins[1:]):
        if upper == 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)
        if not mask.any():
            continue
        bin_confidence = probabilities[mask].mean()
        bin_accuracy = y_true[mask].mean()
        error += mask.mean() * abs(bin_accuracy - bin_confidence)
    return float(error if total else 0.0)


def calibration_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Return compact probability calibration metrics."""
    return {
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "expected_calibration_error": expected_calibration_error(y_true, probabilities, n_bins=n_bins),
    }


def build_contribution_table(features: Iterable[str], values: np.ndarray) -> pd.DataFrame:
    """Return sorted local contribution values with business-friendly direction labels."""
    table = pd.DataFrame({"feature": list(features), "contribution": np.asarray(values)})
    table["direction"] = np.where(table["contribution"] >= 0, "risk_driver", "protective")
    table["abs_contribution"] = table["contribution"].abs()
    return table.sort_values("contribution", ascending=False).reset_index(drop=True)
