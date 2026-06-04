"""Generate Iteration 5 model reliability and local explanation outputs."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

from churn_prediction.data import load_clean_data
from churn_prediction.explainability import get_transformed_feature_names
from churn_prediction.features import split_features_target
from churn_prediction.modeling import predict_positive_probability
from churn_prediction.reliability import build_contribution_table, calibration_metrics
from churn_prediction.serving import DEFAULT_MODEL_THRESHOLD, build_selected_pipeline
from generate_iteration2_outputs import make_splits


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
CALIBRATION_REPORT_PATH = REPORT_DIR / "calibration_analysis.md"
CASE_STUDIES_PATH = REPORT_DIR / "customer_case_studies.md"
CALIBRATION_COMPARISON_PATH = REPORT_DIR / "calibration_comparison.csv"
RANDOM_STATE = 42


def fit_probability_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, object]:
    """Fit raw and calibrated versions of the selected pipeline."""
    raw_model = build_selected_pipeline(random_state=RANDOM_STATE)
    sigmoid_model = CalibratedClassifierCV(
        estimator=build_selected_pipeline(random_state=RANDOM_STATE),
        method="sigmoid",
        cv=3,
    )
    isotonic_model = CalibratedClassifierCV(
        estimator=build_selected_pipeline(random_state=RANDOM_STATE),
        method="isotonic",
        cv=3,
    )
    models = {
        "raw_selected_model": raw_model,
        "platt_sigmoid": sigmoid_model,
        "isotonic": isotonic_model,
    }
    for model in models.values():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_train, y_train)
    return models


def build_calibration_comparison(
    models: Dict[str, object],
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Evaluate probability calibration for all fitted probability models."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        probabilities = {
            name: predict_positive_probability(model, x_test)
            for name, model in models.items()
        }
    rows = []
    for name, probability in probabilities.items():
        metrics = calibration_metrics(y_test.to_numpy(), probability)
        rows.append(
            {
                "model_variant": name,
                "brier_score": metrics["brier_score"],
                "expected_calibration_error": metrics["expected_calibration_error"],
                "mean_predicted_probability": float(np.mean(probability)),
                "actual_churn_rate": float(y_test.mean()),
            }
        )
    comparison = pd.DataFrame(rows).sort_values(
        ["expected_calibration_error", "brier_score"],
        ascending=[True, True],
    )
    return comparison, probabilities


def plot_calibration_curve(
    y_true: pd.Series,
    probabilities: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Save a calibration curve for raw and calibrated probability variants."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1, label="Perfect calibration")
    for name, probability in probabilities.items():
        fraction_positive, mean_predicted = calibration_curve(
            y_true,
            probability,
            n_bins=10,
            strategy="quantile",
        )
        ax.plot(mean_predicted, fraction_positive, marker="o", linewidth=2, label=name.replace("_", " "))
    ax.set_title("Calibration Curve on Held-out Test Split")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_calibration_report(comparison: pd.DataFrame) -> None:
    """Write the calibration markdown report."""
    best = comparison.iloc[0]
    raw = comparison.loc[comparison["model_variant"] == "raw_selected_model"].iloc[0]
    result_table = markdown_table(
        comparison,
        columns=[
            "model_variant",
            "brier_score",
            "expected_calibration_error",
            "mean_predicted_probability",
            "actual_churn_rate",
        ],
    )
    report = f"""# Calibration Analysis

Iteration 5 checks whether churn scores should be read as literal probabilities or mainly used as a ranking signal for outreach.

## Method

- Model variants: raw selected Logistic Regression, Platt/sigmoid calibration, and isotonic calibration.
- Calibration fitting: three-fold calibration on the training split only.
- Evaluation: held-out test split only.
- Metrics: Brier score and expected calibration error (ECE), where lower is better.

## Results

{result_table}

## Interpretation

The best calibration variant by ECE is `{best["model_variant"]}` with ECE `{best["expected_calibration_error"]:.4f}` and Brier score `{best["brier_score"]:.4f}`.

The raw selected model has ECE `{raw["expected_calibration_error"]:.4f}` and Brier score `{raw["brier_score"]:.4f}`. Its scores are useful for ranking customers by churn risk and choosing outreach thresholds, but the calibration check should be reviewed before presenting a score such as `0.80` as an exact 80% churn probability.

For the current portfolio version, the deployed API keeps the raw selected model so Iteration 2, Iteration 4, and serving behavior remain consistent. A future production version could ship a calibrated model if probability wording becomes a business requirement.
"""
    CALIBRATION_REPORT_PATH.write_text(report, encoding="utf-8")


def markdown_table(df: pd.DataFrame, columns: Iterable[str]) -> str:
    """Format a small dataframe as a markdown table without optional dependencies."""
    rows = []
    labels = list(columns)
    rows.append("| " + " | ".join(labels) + " |")
    rows.append("| " + " | ".join(["---"] * len(labels)) + " |")
    for record in df[labels].to_dict(orient="records"):
        values = []
        for label in labels:
            value = record[label]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def choose_case_indices(probabilities: np.ndarray) -> Dict[str, int]:
    """Pick representative high, medium, and low risk customers."""
    return {
        "high_risk": int(np.argmax(probabilities)),
        "medium_risk": int(np.argmin(np.abs(probabilities - 0.50))),
        "low_risk": int(np.argmin(probabilities)),
    }


def local_shap_values(
    model,
    background_features: pd.DataFrame,
    explain_features: pd.DataFrame,
) -> Tuple[Iterable[str], np.ndarray]:
    """Calculate positive-class SHAP values for a small group of local cases."""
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
    return feature_names, values


def plot_local_contributions(table: pd.DataFrame, title: str, output_path: Path) -> None:
    """Save a compact local contribution bar chart."""
    plot_data = table.nlargest(12, "abs_contribution").sort_values("contribution")
    colors = np.where(plot_data["contribution"] >= 0, "#d55e00", "#0072b2")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(plot_data["feature"], plot_data["contribution"], color=colors)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("SHAP contribution to churn log-odds")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def format_driver_list(table: pd.DataFrame, direction: str) -> str:
    """Return a markdown bullet list of top local drivers."""
    if direction == "risk_driver":
        rows = table[table["contribution"] > 0].head(5)
    else:
        rows = table[table["contribution"] < 0].sort_values("contribution").head(5)
    return "\n".join(
        f"- `{row.feature}`: {row.contribution:.3f}"
        for row in rows.itertuples(index=False)
    )


def write_case_studies(
    cases: Dict[str, Dict[str, object]],
) -> None:
    """Write customer-level local explanation report."""
    sections = [
        "# Customer Case Studies",
        "",
        "These cases explain individual predictions from the selected model on the held-out test split. SHAP values describe model contributions, not causal effects.",
        "",
    ]
    for label, case in cases.items():
        customer = case["customer"]
        table = case["table"]
        sections.extend(
            [
                f"## {label.replace('_', ' ').title()}",
                "",
                f"- Customer ID: `{customer['customer_id']}`",
                f"- Predicted churn probability: `{case['probability']:.3f}`",
                f"- Decision threshold: `{DEFAULT_MODEL_THRESHOLD:.2f}`",
                f"- Predicted churn: `{case['prediction']}`",
                f"- Actual churn: `{case['actual_churn']}`",
                f"- Contract: `{customer['contract']}`",
                f"- Tenure: `{customer['tenure']}` months",
                f"- Monthly charges: `${customer['monthly_charges']:.2f}`",
                f"- Total charges: `${customer['total_charges']:.2f}`",
                "",
                "Top risk drivers:",
                "",
                format_driver_list(table, "risk_driver") or "- None among top contributions",
                "",
                "Top protective factors:",
                "",
                format_driver_list(table, "protective") or "- None among top contributions",
                "",
                f"Figure: [reports/figures/{case['figure_name']}]({(FIG_DIR / case['figure_name']).resolve()})",
                "",
            ]
        )
    CASE_STUDIES_PATH.write_text("\n".join(sections), encoding="utf-8")


def build_case_studies(
    model,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    probabilities: np.ndarray,
) -> None:
    """Generate markdown and figures for representative local predictions."""
    case_indices = choose_case_indices(probabilities)
    background_features, _ = split_features_target(train_df.sample(n=min(200, len(train_df)), random_state=RANDOM_STATE))
    explain_features = x_test.iloc[list(case_indices.values())]
    feature_names, values = local_shap_values(model, background_features, explain_features)

    cases = {}
    for position, (label, index) in enumerate(case_indices.items()):
        table = build_contribution_table(feature_names, values[position])
        figure_name = f"local_shap_{label}.png"
        plot_local_contributions(
            table,
            title=f"{label.replace('_', ' ').title()} Local SHAP Contributions",
            output_path=FIG_DIR / figure_name,
        )
        probability = float(probabilities[index])
        cases[label] = {
            "customer": test_df.iloc[index],
            "probability": probability,
            "prediction": int(probability >= DEFAULT_MODEL_THRESHOLD),
            "actual_churn": int(y_test.iloc[index]),
            "table": table,
            "figure_name": figure_name,
        }
    write_case_studies(cases)


def main() -> None:
    """Generate all Iteration 5 outputs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    clean_df = load_clean_data()
    train_df, _, test_df = make_splits(clean_df)
    x_train, y_train = split_features_target(train_df)
    x_test, y_test = split_features_target(test_df)

    models = fit_probability_models(x_train, y_train)
    comparison, probabilities = build_calibration_comparison(models, x_test, y_test)
    comparison.to_csv(CALIBRATION_COMPARISON_PATH, index=False)
    plot_calibration_curve(y_test, probabilities, FIG_DIR / "calibration_curve.png")
    write_calibration_report(comparison)

    raw_model = models["raw_selected_model"]
    build_case_studies(
        raw_model,
        train_df=train_df,
        test_df=test_df,
        x_test=x_test,
        y_test=y_test,
        probabilities=probabilities["raw_selected_model"],
    )


if __name__ == "__main__":
    main()
