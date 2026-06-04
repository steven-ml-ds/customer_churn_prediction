"""Generate business evaluation and retention strategy outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from churn_prediction.business import (
    build_prediction_outcomes,
    build_retention_strategy_table,
    build_threshold_value_table,
)
from churn_prediction.data import load_clean_data
from churn_prediction.features import split_features_target
from churn_prediction.modeling import DEFAULT_THRESHOLDS, predict_positive_probability
from churn_prediction.serving import DEFAULT_MODEL_THRESHOLD, build_selected_pipeline
from generate_iteration2_outputs import make_splits


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
ERROR_REPORT_PATH = ROOT / "reports" / "error_analysis.md"
BUSINESS_COST_REPORT_PATH = ROOT / "reports" / "business_cost_analysis.md"
RETENTION_REPORT_PATH = ROOT / "reports" / "retention_strategy_simulation.md"
THRESHOLD_PROFIT_PATH = ROOT / "reports" / "threshold_profit_analysis.csv"
RETENTION_STRATEGY_PATH = ROOT / "reports" / "retention_strategy_simulation.csv"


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


def outcome_distribution(scored: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        scored.groupby(["prediction_outcome", column], observed=True)
        .size()
        .reset_index(name="records")
        .assign(
            share=lambda frame: frame["records"]
            / frame.groupby("prediction_outcome")["records"].transform("sum")
        )
        .sort_values(["prediction_outcome", "share"], ascending=[True, False])
    )


def outcome_numeric_summary(scored: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        scored.groupby("prediction_outcome", observed=True)[column]
        .agg(records="size", mean="mean", median="median", p25=lambda values: values.quantile(0.25), p75=lambda values: values.quantile(0.75))
        .reset_index()
    )


def plot_error_distributions(scored: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=scored, x="prediction_outcome", y="tenure", ax=ax)
    ax.set_title("Tenure by Prediction Outcome")
    ax.set_xlabel("")
    ax.set_ylabel("Tenure")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_analysis_tenure.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=scored, x="prediction_outcome", y="monthly_charges", ax=ax)
    ax.set_title("Monthly Charges by Prediction Outcome")
    ax.set_xlabel("")
    ax.set_ylabel("Monthly Charges")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_analysis_monthly_charges.png", dpi=160)
    plt.close(fig)

    contract = outcome_distribution(scored, "contract")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=contract, x="prediction_outcome", y="share", hue="contract", ax=ax)
    ax.set_title("Contract Mix by Prediction Outcome")
    ax.set_xlabel("")
    ax.set_ylabel("Share")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Contract")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_analysis_contract.png", dpi=160)
    plt.close(fig)


def write_error_analysis(scored: pd.DataFrame) -> None:
    outcome_counts = (
        scored["prediction_outcome"].value_counts().rename_axis("prediction_outcome").reset_index(name="records")
    )
    contract_mix = outcome_distribution(scored, "contract")
    internet_mix = outcome_distribution(scored, "internet_service")
    tenure_summary = outcome_numeric_summary(scored, "tenure")
    monthly_summary = outcome_numeric_summary(scored, "monthly_charges")

    false_positives = scored[scored["prediction_outcome"] == "false_positive"]
    false_negatives = scored[scored["prediction_outcome"] == "false_negative"]
    lines = [
        "# Error Analysis",
        "",
        "## Outcome Counts",
        "",
        dataframe_to_markdown(outcome_counts),
        "",
        "## False Positive Characteristics",
        "",
        "- False positives are customers predicted as high churn risk who did not churn.",
        f"- Median tenure: `{false_positives['tenure'].median():.1f}` months.",
        f"- Median monthly charges: `{false_positives['monthly_charges'].median():.2f}`.",
        "- These customers often resemble true churners because of month-to-month contracts or higher monthly charges, but they remained customers.",
        "",
        "## False Negative Characteristics",
        "",
        "- False negatives are churned customers the model did not flag.",
        f"- Median tenure: `{false_negatives['tenure'].median():.1f}` months.",
        f"- Median monthly charges: `{false_negatives['monthly_charges'].median():.2f}`.",
        "- These are the most expensive misses for a retention workflow because no outreach would be triggered.",
        "",
        "## Contract Mix by Outcome",
        "",
        dataframe_to_markdown(contract_mix),
        "",
        "## Internet Service Mix by Outcome",
        "",
        dataframe_to_markdown(internet_mix),
        "",
        "## Tenure Summary by Outcome",
        "",
        dataframe_to_markdown(tenure_summary),
        "",
        "## Monthly Charges Summary by Outcome",
        "",
        dataframe_to_markdown(monthly_summary),
        "",
        "## Figures",
        "",
        "- `reports/figures/error_analysis_tenure.png`",
        "- `reports/figures/error_analysis_monthly_charges.png`",
        "- `reports/figures/error_analysis_contract.png`",
        "",
    ]
    ERROR_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def plot_threshold_profit(threshold_table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_table["threshold"], threshold_table["net_value"], marker="o")
    ax.axvline(DEFAULT_MODEL_THRESHOLD, color="#555555", linestyle="--", linewidth=1, label="F1 threshold")
    best = threshold_table.sort_values("net_value", ascending=False).iloc[0]
    ax.axvline(best["threshold"], color="#e76f51", linestyle="--", linewidth=1, label="Best value threshold")
    ax.set_title("Threshold vs Business Net Value")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Net Value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_profit_analysis.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_table["threshold"], threshold_table["precision"], label="Precision")
    ax.plot(threshold_table["threshold"], threshold_table["recall"], label="Recall")
    ax.set_title("Threshold Precision/Recall Tradeoff")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_precision_recall_business.png", dpi=160)
    plt.close(fig)


def write_business_cost_analysis(threshold_table: pd.DataFrame) -> None:
    best = threshold_table.sort_values("net_value", ascending=False).iloc[0]
    selected = threshold_table.loc[
        (threshold_table["threshold"] - DEFAULT_MODEL_THRESHOLD).abs().idxmin()
    ]
    lines = [
        "# Business Cost Analysis",
        "",
        "## Cost Matrix",
        "",
        "| Outcome | Value |",
        "| --- | ---: |",
        "| True Positive | +200 |",
        "| False Positive | -10 |",
        "| False Negative | -300 |",
        "| True Negative | 0 |",
        "",
        "## Recommendation",
        "",
        f"- Best business-value threshold: `{best['threshold']:.2f}`.",
        f"- Net value at best threshold: `{best['net_value']:.0f}`.",
        f"- Existing F1-selected threshold: `{DEFAULT_MODEL_THRESHOLD:.2f}`.",
        f"- Net value at F1-selected threshold: `{selected['net_value']:.0f}`.",
        "- This analysis makes the threshold choice explicit in business terms instead of relying only on model metrics.",
        "",
        "## Top Thresholds by Net Value",
        "",
        dataframe_to_markdown(threshold_table.sort_values("net_value", ascending=False).head(10)),
        "",
    ]
    BUSINESS_COST_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def plot_retention_strategy(strategy: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(strategy["top_share"] * 100, strategy["net_value"], marker="o")
    ax.set_title("Retention Target Population vs Net Value")
    ax.set_xlabel("Top Risk Customers Contacted (%)")
    ax.set_ylabel("Net Value")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retention_roi_simulation.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(strategy["campaign_cost"], strategy["expected_revenue_preserved"], marker="o")
    ax.set_title("Campaign Cost vs Expected Revenue Preserved")
    ax.set_xlabel("Campaign Cost")
    ax.set_ylabel("Expected Revenue Preserved")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "retention_budget_return.png", dpi=160)
    plt.close(fig)


def write_retention_strategy(strategy: pd.DataFrame) -> None:
    best = strategy.sort_values("net_value", ascending=False).iloc[0]
    lines = [
        "# Retention Strategy Simulation",
        "",
        "## Scenario",
        "",
        "- Contact cost: `20` per customer.",
        "- Retention success rate: `25%` of contacted churners.",
        "- Average customer value preserved: `500`.",
        "",
        "## Recommendation",
        "",
        f"- Best target group: top `{best['top_share'] * 100:.0f}%` highest-risk customers.",
        f"- Customers contacted: `{best['customers_contacted']:.0f}`.",
        f"- Expected retained customers: `{best['expected_retained_customers']:.1f}`.",
        f"- Net value: `{best['net_value']:.0f}`.",
        "",
        "## Strategy Table",
        "",
        dataframe_to_markdown(strategy),
        "",
    ]
    RETENTION_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_data(ROOT / "data" / "raw")
    train_df, _, test_df = make_splits(df)
    x_train, y_train = split_features_target(train_df)
    x_test, y_test = split_features_target(test_df)

    model = build_selected_pipeline()
    model.fit(x_train, y_train)
    probability = predict_positive_probability(model, x_test)
    scored = build_prediction_outcomes(test_df, probability, DEFAULT_MODEL_THRESHOLD)

    threshold_table = build_threshold_value_table(
        y_test.to_numpy(),
        probability,
        thresholds=DEFAULT_THRESHOLDS,
    )
    strategy = build_retention_strategy_table(scored)

    threshold_table.to_csv(THRESHOLD_PROFIT_PATH, index=False)
    strategy.to_csv(RETENTION_STRATEGY_PATH, index=False)

    plot_error_distributions(scored)
    plot_threshold_profit(threshold_table)
    plot_retention_strategy(strategy)
    write_error_analysis(scored)
    write_business_cost_analysis(threshold_table)
    write_retention_strategy(strategy)

    print(f"Wrote {ERROR_REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {BUSINESS_COST_REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {RETENTION_REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {THRESHOLD_PROFIT_PATH.relative_to(ROOT)}")
    print(f"Wrote {RETENTION_STRATEGY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
