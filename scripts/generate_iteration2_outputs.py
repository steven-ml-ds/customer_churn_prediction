"""Generate Iteration 2 modeling, evaluation, and explainability outputs."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve
from sklearn.model_selection import train_test_split

from churn_prediction.data import load_clean_data
from churn_prediction.explainability import mean_absolute_shap_values, save_shap_summary_plot
from churn_prediction.features import split_features_target
from churn_prediction.modeling import (
    DEFAULT_THRESHOLDS,
    build_candidate_models,
    build_threshold_table,
    evaluate_predictions,
    predict_positive_probability,
    select_threshold,
)


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "modeling_summary.md"
MODEL_COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
THRESHOLD_ANALYSIS_PATH = ROOT / "reports" / "threshold_analysis.csv"
NOTEBOOK_PATH = ROOT / "notebooks" / "02_modeling_explainability.ipynb"
RECALL_FLOOR = 0.75
RANDOM_STATE = 42
FEATURE_SETS = {
    "with_contract_length": True,
    "without_contract_length": False,
}


def fit_and_evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Train candidate models and return comparison tables plus selected model state."""
    train_split, validation_split = train_test_split(
        train_df,
        test_size=0.25,
        stratify=train_df["churn"],
        random_state=RANDOM_STATE,
    )

    rows = []
    threshold_tables = {}
    fitted_models = {}

    for feature_set, include_contract_length in FEATURE_SETS.items():
        x_train, y_train = split_features_target(
            train_split,
            include_contract_length=include_contract_length,
        )
        x_validation, y_validation = split_features_target(
            validation_split,
            include_contract_length=include_contract_length,
        )
        x_test, y_test = split_features_target(
            test_df,
            include_contract_length=include_contract_length,
        )

        for model_name, model in build_candidate_models(
            include_contract_length=include_contract_length,
            random_state=RANDOM_STATE,
        ).items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x_train, y_train)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                validation_probability = predict_positive_probability(model, x_validation)
                test_probability = predict_positive_probability(model, x_test)
            validation_threshold_table = build_threshold_table(
                y_validation.to_numpy(),
                validation_probability,
                thresholds=DEFAULT_THRESHOLDS,
            )
            selected_threshold = select_threshold(
                validation_threshold_table,
                recall_floor=RECALL_FLOOR,
            )
            validation_at_default = evaluate_predictions(
                y_validation.to_numpy(),
                validation_probability,
                threshold=0.5,
            )
            test_at_selected = evaluate_predictions(
                y_test.to_numpy(),
                test_probability,
                threshold=selected_threshold["threshold"],
            )

            key = f"{feature_set}::{model_name}"
            fitted_models[key] = model
            threshold_tables[key] = validation_threshold_table.assign(
                feature_set=feature_set,
                model_name=model_name,
            )
            rows.append(
                {
                    "feature_set": feature_set,
                    "model_name": model_name,
                    "validation_roc_auc": validation_at_default["roc_auc"],
                    "validation_pr_auc": validation_at_default["pr_auc"],
                    "validation_precision_0_50": validation_at_default["precision"],
                    "validation_recall_0_50": validation_at_default["recall"],
                    "validation_f1_0_50": validation_at_default["f1"],
                    "selected_threshold": selected_threshold["threshold"],
                    "selected_validation_precision": selected_threshold["precision"],
                    "selected_validation_recall": selected_threshold["recall"],
                    "selected_validation_f1": selected_threshold["f1"],
                    "meets_recall_floor": selected_threshold["meets_recall_floor"],
                    "test_roc_auc": test_at_selected["roc_auc"],
                    "test_pr_auc": test_at_selected["pr_auc"],
                    "test_precision": test_at_selected["precision"],
                    "test_recall": test_at_selected["recall"],
                    "test_f1": test_at_selected["f1"],
                    "test_true_negatives": test_at_selected["true_negatives"],
                    "test_false_positives": test_at_selected["false_positives"],
                    "test_false_negatives": test_at_selected["false_negatives"],
                    "test_true_positives": test_at_selected["true_positives"],
                }
            )

    comparison = pd.DataFrame(rows).sort_values(
        ["selected_validation_f1", "selected_validation_recall", "test_f1"],
        ascending=[False, False, False],
    )
    real_models = comparison[comparison["model_name"] != "dummy_prior"]
    selected_row = real_models.iloc[0]
    selected_key = f"{selected_row['feature_set']}::{selected_row['model_name']}"
    selected_state = {
        "model": fitted_models[selected_key],
        "row": selected_row.to_dict(),
        "validation_split": validation_split,
        "test_df": test_df,
        "fitted_models": fitted_models,
    }
    threshold_analysis = threshold_tables[selected_key].copy()
    return comparison, threshold_analysis, selected_state


def choose_business_safe_model(
    comparison: pd.DataFrame,
    fitted_models: Dict[str, object],
    test_df: pd.DataFrame,
) -> Tuple[dict, str]:
    """Apply the contract-length stability rule and return recommendation details."""
    real_models = comparison[comparison["model_name"] != "dummy_prior"].copy()
    best_by_feature_set = (
        real_models.sort_values("selected_validation_f1", ascending=False)
        .groupby("feature_set", as_index=False)
        .first()
    )
    with_contract = best_by_feature_set[
        best_by_feature_set["feature_set"] == "with_contract_length"
    ].iloc[0]
    without_contract = best_by_feature_set[
        best_by_feature_set["feature_set"] == "without_contract_length"
    ].iloc[0]

    full_key = f"{with_contract['feature_set']}::{with_contract['model_name']}"
    full_model = fitted_models[full_key]
    x_test_full, _ = split_features_target(test_df, include_contract_length=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full_probability = predict_positive_probability(full_model, x_test_full)
    monthly_mask = test_df["contract_length"] == "Monthly"
    monthly_actual_rate = test_df.loc[monthly_mask, "churn"].mean()
    monthly_predicted_rate = (
        full_probability[monthly_mask.to_numpy()] >= with_contract["selected_threshold"]
    ).mean()

    f1_drop = with_contract["test_f1"] < without_contract["test_f1"] - 0.02
    monthly_overprediction = monthly_predicted_rate > monthly_actual_rate + 0.20
    recommendation = with_contract
    reason = "Full feature set remained stable enough to keep contract_length."
    if f1_drop or monthly_overprediction:
        recommendation = without_contract
        reasons = []
        if f1_drop:
            reasons.append("full feature set lost more than 0.02 test F1")
        if monthly_overprediction:
            reasons.append(
                "full feature set overpredicted monthly-contract churn by more than 20 percentage points"
            )
        reason = "No-contract feature set is recommended because " + " and ".join(reasons) + "."
    return recommendation.to_dict(), reason


def plot_model_comparison(comparison: pd.DataFrame) -> None:
    real_models = comparison[comparison["model_name"] != "dummy_prior"].copy()
    real_models["label"] = real_models["model_name"] + "\n" + real_models["feature_set"]
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=real_models, x="label", y="test_f1", hue="feature_set", ax=ax)
    ax.set_title("Model Comparison by Test F1")
    ax.set_xlabel("Model and Feature Set")
    ax.set_ylabel("Test F1 at Selected Threshold")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Feature Set")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def plot_threshold_recall_f1(threshold_analysis: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_analysis["threshold"], threshold_analysis["recall"], marker="o", label="Recall")
    ax.plot(threshold_analysis["threshold"], threshold_analysis["f1"], marker="o", label="F1")
    ax.axhline(RECALL_FLOOR, color="#555555", linestyle="--", linewidth=1, label="Recall floor")
    ax.set_title("Validation Threshold Tradeoff")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_recall_f1.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrix(selected_state: Dict[str, object]) -> None:
    row = selected_state["row"]
    matrix = pd.DataFrame(
        [
        [row["test_true_negatives"], row["test_false_positives"]],
        [row["test_false_negatives"], row["test_true_positives"]],
        ]
    ).to_numpy()
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Retained", "Churned"],
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.set_title("Selected Model Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def plot_precision_recall_curve(selected_state: Dict[str, object]) -> None:
    model = selected_state["model"]
    row = selected_state["row"]
    include_contract_length = row["feature_set"] == "with_contract_length"
    x_test, y_test = split_features_target(
        selected_state["test_df"],
        include_contract_length=include_contract_length,
    )
    probability = predict_positive_probability(model, x_test)
    precision, recall, _ = precision_recall_curve(y_test, probability)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision)
    ax.set_title("Selected Model Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def plot_contract_length_stability(
    selected_state: Dict[str, object],
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    model = selected_state["model"]
    row = selected_state["row"]
    include_contract_length = row["feature_set"] == "with_contract_length"
    x_test, _ = split_features_target(test_df, include_contract_length=include_contract_length)
    probability = predict_positive_probability(model, x_test)
    threshold = row["selected_threshold"]
    stability = test_df[["contract_length", "churn"]].copy()
    stability["predicted_churn"] = (probability >= threshold).astype(int)
    stability_summary = (
        stability.groupby("contract_length")
        .agg(
            records=("churn", "size"),
            actual_churn_rate=("churn", "mean"),
            predicted_churn_rate=("predicted_churn", "mean"),
        )
        .reset_index()
    )
    plot_data = stability_summary.melt(
        id_vars=["contract_length"],
        value_vars=["actual_churn_rate", "predicted_churn_rate"],
        var_name="rate_type",
        value_name="rate",
    )
    plot_data["rate"] = plot_data["rate"] * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot_data, x="contract_length", y="rate", hue="rate_type", ax=ax)
    ax.set_title("Contract Length Actual vs Predicted Churn")
    ax.set_xlabel("Contract Length")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 110)
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "contract_length_stability.png", dpi=160)
    plt.close(fig)
    return stability_summary


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Render a small dataframe as a GitHub-flavored markdown table."""
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: f"{value:.4f}")
    headers = [str(column) for column in display.columns]
    rows = display.astype(str).values.tolist()
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_rows = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_row, separator_row] + body_rows)


def generate_shap_outputs(selected_state: Dict[str, object]) -> pd.DataFrame:
    model = selected_state["model"]
    row = selected_state["row"]
    include_contract_length = row["feature_set"] == "with_contract_length"
    validation_split = selected_state["validation_split"]
    features, _ = split_features_target(
        validation_split,
        include_contract_length=include_contract_length,
    )
    background = features.sample(n=min(100, len(features)), random_state=RANDOM_STATE)
    explain = features.sample(n=min(300, len(features)), random_state=RANDOM_STATE + 1)
    save_shap_summary_plot(model, background, explain, FIG_DIR / "shap_summary.png")
    return mean_absolute_shap_values(model, background, explain).head(12)


def write_modeling_summary(
    comparison: pd.DataFrame,
    threshold_analysis: pd.DataFrame,
    selected_state: Dict[str, object],
    recommendation: dict,
    recommendation_reason: str,
    stability_summary: pd.DataFrame,
    shap_summary: pd.DataFrame,
) -> None:
    selected = selected_state["row"]
    lines = [
        "# Modeling Summary",
        "",
        "## Selected Model",
        "",
        f"- Validation-selected model: `{selected['model_name']}` using `{selected['feature_set']}`.",
        f"- Selected threshold: `{selected['selected_threshold']:.2f}`.",
        f"- Validation recall/F1 at selected threshold: `{selected['selected_validation_recall']:.3f}` / `{selected['selected_validation_f1']:.3f}`.",
        f"- Test precision/recall/F1: `{selected['test_precision']:.3f}` / `{selected['test_recall']:.3f}` / `{selected['test_f1']:.3f}`.",
        f"- Test ROC-AUC / PR-AUC: `{selected['test_roc_auc']:.3f}` / `{selected['test_pr_auc']:.3f}`.",
        "",
        "## Business-Safe Recommendation",
        "",
        f"- Recommended model for the portfolio narrative: `{recommendation['model_name']}` using `{recommendation['feature_set']}`.",
        f"- Reason: {recommendation_reason}",
        "",
        "## Top Model Comparison",
        "",
        dataframe_to_markdown(comparison.head(8)),
        "",
        "## Threshold Analysis for Selected Model",
        "",
        dataframe_to_markdown(threshold_analysis),
        "",
        "## Contract Length Stability",
        "",
        dataframe_to_markdown(stability_summary),
        "",
        "## Top SHAP Drivers",
        "",
        dataframe_to_markdown(shap_summary),
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


def write_notebook() -> None:
    notebook = {
        "cells": [
            markdown(
                "# 02 Modeling and Explainability\n\n"
                "This notebook runs the Iteration 2 churn modeling workflow: model comparison, "
                "threshold selection, `contract_length` stability checks, and SHAP explainability."
            ),
            markdown("## Reproduce Iteration 2 Outputs"),
            code(
                "from pathlib import Path\n"
                "import sys\n\n"
                "PROJECT_ROOT = Path.cwd().resolve()\n"
                "if PROJECT_ROOT.name == 'notebooks':\n"
                "    PROJECT_ROOT = PROJECT_ROOT.parent\n\n"
                "sys.path.append(str(PROJECT_ROOT / 'src'))\n"
                "sys.path.append(str(PROJECT_ROOT / 'scripts'))\n\n"
                "from generate_iteration2_outputs import main\n\n"
                "main()\n"
            ),
            markdown(
                "## Outputs\n\n"
                "- `reports/model_comparison.csv`\n"
                "- `reports/threshold_analysis.csv`\n"
                "- `reports/modeling_summary.md`\n"
                "- modeling and SHAP figures under `reports/figures/`"
            ),
            markdown(
                "## Interpretation Checklist\n\n"
                "- Use validation metrics to select the model and threshold.\n"
                "- Use the test set once for final reporting.\n"
                "- Compare full-feature and no-`contract_length` variants before treating contract length as a stable driver.\n"
                "- Connect SHAP drivers to business recommendations, not causal claims."
            ),
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = load_clean_data(ROOT / "data" / "raw")

    comparison, threshold_analysis, selected_state = fit_and_evaluate_models(train_df, test_df)
    recommendation, recommendation_reason = choose_business_safe_model(
        comparison,
        selected_state["fitted_models"],
        test_df,
    )

    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    threshold_analysis.to_csv(THRESHOLD_ANALYSIS_PATH, index=False)

    plot_model_comparison(comparison)
    plot_threshold_recall_f1(threshold_analysis)
    plot_confusion_matrix(selected_state)
    plot_precision_recall_curve(selected_state)
    stability_summary = plot_contract_length_stability(selected_state, test_df)
    shap_summary = generate_shap_outputs(selected_state)

    write_modeling_summary(
        comparison,
        threshold_analysis,
        selected_state,
        recommendation,
        recommendation_reason,
        stability_summary,
        shap_summary,
    )
    write_notebook()

    print(f"Selected model: {selected_state['row']['model_name']}")
    print(f"Selected feature set: {selected_state['row']['feature_set']}")
    print(f"Selected threshold: {selected_state['row']['selected_threshold']:.2f}")
    print(f"Test F1: {selected_state['row']['test_f1']:.3f}")
    print(f"Recommended model: {recommendation['model_name']} ({recommendation['feature_set']})")
    print(f"Wrote {MODEL_COMPARISON_PATH.relative_to(ROOT)}")
    print(f"Wrote {THRESHOLD_ANALYSIS_PATH.relative_to(ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {NOTEBOOK_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
