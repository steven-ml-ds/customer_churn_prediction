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
    build_tuned_candidate_models,
    build_threshold_table,
    evaluate_predictions,
    predict_positive_probability,
    select_best_candidate,
    select_threshold,
)


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
REPORT_PATH = ROOT / "reports" / "modeling_summary.md"
MODEL_COMPARISON_PATH = ROOT / "reports" / "model_comparison.csv"
THRESHOLD_ANALYSIS_PATH = ROOT / "reports" / "threshold_analysis.csv"
TUNING_RESULTS_PATH = ROOT / "reports" / "tuning_results.csv"
NOTEBOOK_PATH = ROOT / "notebooks" / "02_modeling_explainability.ipynb"
RECALL_FLOOR = 0.75
RANDOM_STATE = 42


def make_splits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train, validation, and test splits."""
    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        stratify=df["churn"],
        random_state=RANDOM_STATE,
    )
    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["churn"],
        random_state=RANDOM_STATE,
    )
    return train_df.copy(), validation_df.copy(), test_df.copy()


def fit_and_select_model(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Train candidate models and select the best model using validation metrics only."""
    x_train, y_train = split_features_target(train_df)
    x_validation, y_validation = split_features_target(validation_df)

    rows = []
    fitted_models = {}
    threshold_tables = {}
    for candidate_name, model in build_tuned_candidate_models(random_state=RANDOM_STATE).items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_train, y_train)
            validation_probability = predict_positive_probability(model, x_validation)

        threshold_table = build_threshold_table(
            y_validation.to_numpy(),
            validation_probability,
            thresholds=DEFAULT_THRESHOLDS,
        )
        selected_threshold = select_threshold(threshold_table, recall_floor=RECALL_FLOOR)
        validation_at_default = evaluate_predictions(
            y_validation.to_numpy(),
            validation_probability,
            threshold=0.50,
        )

        model_family = candidate_name.split("__", maxsplit=1)[0]
        fitted_models[candidate_name] = model
        threshold_tables[candidate_name] = threshold_table.assign(
            candidate_name=candidate_name,
            model_name=model_family,
        )
        rows.append(
            {
                "candidate_name": candidate_name,
                "model_name": model_family,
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
            }
        )

    tuning_results = pd.DataFrame(rows).sort_values(
        ["selected_validation_f1", "selected_validation_recall", "validation_pr_auc"],
        ascending=[False, False, False],
    )
    selected_row = select_best_candidate(tuning_results, recall_floor=RECALL_FLOOR)
    selected_candidate_name = selected_row["candidate_name"]
    comparison = (
        tuning_results.sort_values(
            ["selected_validation_f1", "selected_validation_recall", "validation_pr_auc"],
            ascending=[False, False, False],
        )
        .groupby("model_name", as_index=False)
        .first()
        .sort_values(
            ["selected_validation_f1", "selected_validation_recall", "validation_pr_auc"],
            ascending=[False, False, False],
        )
    )
    selected_state = {
        "model": fitted_models[selected_candidate_name],
        "row": selected_row,
        "validation_df": validation_df,
        "fitted_models": fitted_models,
        "tuning_results": tuning_results,
    }
    threshold_analysis = threshold_tables[selected_candidate_name].copy()
    return comparison, threshold_analysis, selected_state


def evaluate_selected_on_test(
    selected_state: Dict[str, object],
    test_df: pd.DataFrame,
) -> Dict[str, object]:
    """Evaluate the validation-selected model once on the held-out test set."""
    x_test, y_test = split_features_target(test_df)
    probability = predict_positive_probability(selected_state["model"], x_test)
    threshold = selected_state["row"]["selected_threshold"]
    metrics = evaluate_predictions(y_test.to_numpy(), probability, threshold=threshold)
    return {
        **metrics,
        "threshold": threshold,
        "probability": probability,
        "y_test": y_test,
        "x_test": x_test,
    }


def plot_model_comparison(comparison: pd.DataFrame) -> None:
    plot_data = comparison.melt(
        id_vars=["model_name"],
        value_vars=["selected_validation_precision", "selected_validation_recall", "selected_validation_f1"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=plot_data, x="model_name", y="score", hue="metric", ax=ax)
    ax.set_title("Validation Model Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(title="")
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


def plot_tuning_recall_f1(tuning_results: pd.DataFrame) -> None:
    plot_data = tuning_results.copy()
    plot_data["rank"] = range(1, len(plot_data) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(
        data=plot_data,
        x="selected_validation_recall",
        y="selected_validation_f1",
        hue="model_name",
        style="model_name",
        s=80,
        ax=ax,
    )
    ax.axvline(RECALL_FLOOR, color="#555555", linestyle="--", linewidth=1, label="Recall floor")
    ax.set_title("Tuned Candidates: Validation Recall vs F1")
    ax.set_xlabel("Selected Validation Recall")
    ax.set_ylabel("Selected Validation F1")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tuning_recall_f1.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrix(test_metrics: Dict[str, object]) -> None:
    matrix = pd.DataFrame(
        [
            [test_metrics["true_negatives"], test_metrics["false_positives"]],
            [test_metrics["false_negatives"], test_metrics["true_positives"]],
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


def plot_precision_recall_curve(test_metrics: Dict[str, object]) -> None:
    precision, recall, _ = precision_recall_curve(
        test_metrics["y_test"],
        test_metrics["probability"],
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision)
    ax.set_title("Selected Model Test Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def plot_contract_actual_vs_predicted(
    test_df: pd.DataFrame,
    test_metrics: Dict[str, object],
) -> pd.DataFrame:
    stability = test_df[["contract", "churn"]].copy()
    stability["predicted_churn"] = (
        test_metrics["probability"] >= test_metrics["threshold"]
    ).astype(int)
    summary = (
        stability.groupby("contract", observed=True)
        .agg(
            records=("churn", "size"),
            actual_churn_rate=("churn", "mean"),
            predicted_churn_rate=("predicted_churn", "mean"),
        )
        .reset_index()
    )
    plot_data = summary.melt(
        id_vars=["contract"],
        value_vars=["actual_churn_rate", "predicted_churn_rate"],
        var_name="rate_type",
        value_name="rate",
    )
    plot_data["rate"] = plot_data["rate"] * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot_data, x="contract", y="rate", hue="rate_type", ax=ax)
    ax.set_title("Contract Actual vs Predicted Churn")
    ax.set_xlabel("Contract")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, max(70, plot_data["rate"].max() + 10))
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "contract_actual_vs_predicted.png", dpi=160)
    plt.close(fig)
    return summary


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: f"{value:.4f}")
    headers = [str(column) for column in display.columns]
    rows = display.astype(str).values.tolist()
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(row) + " |" for row in rows],
        ]
    )


def generate_shap_outputs(selected_state: Dict[str, object]) -> pd.DataFrame:
    validation_df = selected_state["validation_df"]
    features, _ = split_features_target(validation_df)
    background = features.sample(n=min(100, len(features)), random_state=RANDOM_STATE)
    explain = features.sample(n=min(300, len(features)), random_state=RANDOM_STATE + 1)
    save_shap_summary_plot(selected_state["model"], background, explain, FIG_DIR / "shap_summary.png")
    return mean_absolute_shap_values(selected_state["model"], background, explain).head(12)


def write_modeling_summary(
    df: pd.DataFrame,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    comparison: pd.DataFrame,
    threshold_analysis: pd.DataFrame,
    selected_state: Dict[str, object],
    test_metrics: Dict[str, object],
    contract_summary: pd.DataFrame,
    shap_summary: pd.DataFrame,
) -> None:
    selected = selected_state["row"]
    threshold_window = threshold_analysis[
        threshold_analysis["threshold"].between(
            max(0.01, selected["selected_threshold"] - 0.05),
            min(0.99, selected["selected_threshold"] + 0.05),
        )
    ]
    lines = [
        "# Modeling Summary",
        "",
        "## Dataset Split",
        "",
        f"- Clean dataset rows: `{len(df):,}`",
        f"- Train / validation / test rows: `{len(train_df):,}` / `{len(validation_df):,}` / `{len(test_df):,}`",
        "- Split strategy: stratified 60/20/20 split from the cleaned Telco dataset.",
        "",
        "## Selected Model",
        "",
        f"- Validation-selected candidate: `{selected['candidate_name']}`.",
        f"- Model family: `{selected['model_name']}`.",
        f"- Selected threshold: `{selected['selected_threshold']:.2f}`.",
        f"- Validation precision/recall/F1: `{selected['selected_validation_precision']:.3f}` / `{selected['selected_validation_recall']:.3f}` / `{selected['selected_validation_f1']:.3f}`.",
        f"- Test precision/recall/F1: `{test_metrics['precision']:.3f}` / `{test_metrics['recall']:.3f}` / `{test_metrics['f1']:.3f}`.",
        f"- Test ROC-AUC / PR-AUC: `{test_metrics['roc_auc']:.3f}` / `{test_metrics['pr_auc']:.3f}`.",
        "",
        "## Model Comparison",
        "",
        dataframe_to_markdown(comparison),
        "",
        "## Tuning Summary",
        "",
        f"- Tuned candidates evaluated: `{len(selected_state['tuning_results'])}`.",
        f"- Recall floor: `{RECALL_FLOOR:.2f}`.",
        "- Candidate selection first filters to candidates whose selected validation recall meets the recall floor.",
        "- If Logistic Regression is within 0.005 validation F1 of the best candidate, the simpler model is preferred for interpretability and stability.",
        "",
        "## Threshold Analysis Near Selected Threshold",
        "",
        dataframe_to_markdown(threshold_window),
        "",
        "## Contract Sanity Check",
        "",
        dataframe_to_markdown(contract_summary),
        "",
        "## Top SHAP Drivers",
        "",
        dataframe_to_markdown(shap_summary),
        "",
        "## Notes",
        "",
        "- Logistic Regression is the traditional benchmark; XGBoost is the modern nonlinear model.",
        "- Model and threshold selection use validation results only.",
        "- The held-out test set is used after selection to estimate final generalization performance.",
        "- SHAP is computed on a sampled validation subset, not the held-out test split, so explainability stays aligned with the validation-time model selection workflow.",
        "- SHAP values explain model behavior; they should not be presented as causal effects.",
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
                "This notebook runs the Iteration 2 churn modeling workflow for the Telco "
                "dataset: Logistic Regression vs XGBoost, validation threshold selection, "
                "held-out test evaluation, and SHAP explainability."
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
                "- `reports/tuning_results.csv`\n"
                "- `reports/threshold_analysis.csv`\n"
                "- `reports/modeling_summary.md`\n"
                "- Modeling, contract sanity-check, and SHAP figures under `reports/figures/`"
            ),
            markdown(
                "## Interpretation Checklist\n\n"
                "- Compare the traditional Logistic Regression benchmark against XGBoost.\n"
                "- Use validation metrics to select the model and threshold.\n"
                "- Use the test set once for final reporting.\n"
                "- Interpret SHAP from the sampled validation subset rather than as a held-out test explanation.\n"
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

    df = load_clean_data(ROOT / "data" / "raw")
    train_df, validation_df, test_df = make_splits(df)
    comparison, threshold_analysis, selected_state = fit_and_select_model(train_df, validation_df)
    test_metrics = evaluate_selected_on_test(selected_state, test_df)

    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    selected_state["tuning_results"].to_csv(TUNING_RESULTS_PATH, index=False)
    threshold_analysis.to_csv(THRESHOLD_ANALYSIS_PATH, index=False)
    plot_model_comparison(comparison)
    plot_tuning_recall_f1(selected_state["tuning_results"])
    plot_threshold_recall_f1(threshold_analysis)
    plot_confusion_matrix(test_metrics)
    plot_precision_recall_curve(test_metrics)
    contract_summary = plot_contract_actual_vs_predicted(test_df, test_metrics)
    shap_summary = generate_shap_outputs(selected_state)
    write_modeling_summary(
        df,
        train_df,
        validation_df,
        test_df,
        comparison,
        threshold_analysis,
        selected_state,
        test_metrics,
        contract_summary,
        shap_summary,
    )
    write_notebook()

    print(f"Selected candidate: {selected_state['row']['candidate_name']}")
    print(f"Selected model: {selected_state['row']['model_name']}")
    print(f"Selected threshold: {selected_state['row']['selected_threshold']:.2f}")
    print(f"Test F1: {test_metrics['f1']:.3f}")
    print(f"Wrote {MODEL_COMPARISON_PATH.relative_to(ROOT)}")
    print(f"Wrote {TUNING_RESULTS_PATH.relative_to(ROOT)}")
    print(f"Wrote {THRESHOLD_ANALYSIS_PATH.relative_to(ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {NOTEBOOK_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
