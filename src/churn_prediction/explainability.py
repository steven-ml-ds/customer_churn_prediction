"""Explainability helpers for churn models."""

from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def get_transformed_feature_names(preprocessor) -> List[str]:
    """Return readable feature names after preprocessing."""
    names = preprocessor.get_feature_names_out()
    return [name.split("__", maxsplit=1)[-1] for name in names]


def save_shap_summary_plot(
    model: Pipeline,
    background_features: pd.DataFrame,
    explain_features: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a SHAP global summary plot for a fitted model pipeline."""
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)

    background_transformed = preprocessor.transform(background_features)
    explain_transformed = preprocessor.transform(explain_features)

    explainer = shap.Explainer(estimator, background_transformed, feature_names=feature_names)
    shap_values = explainer(explain_transformed)

    values = shap_values.values
    if values.ndim == 3:
        positive_class_values = values[:, :, 1]
    else:
        positive_class_values = values

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        positive_class_values,
        features=explain_transformed,
        feature_names=feature_names,
        show=False,
        max_display=12,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def mean_absolute_shap_values(
    model: Pipeline,
    background_features: pd.DataFrame,
    explain_features: pd.DataFrame,
) -> pd.DataFrame:
    """Return mean absolute SHAP values by transformed feature."""
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)
    background_transformed = preprocessor.transform(background_features)
    explain_transformed = preprocessor.transform(explain_features)

    explainer = shap.Explainer(estimator, background_transformed, feature_names=feature_names)
    shap_values = explainer(explain_transformed)
    values = shap_values.values
    if values.ndim == 3:
        values = values[:, :, 1]
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.abs(values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
