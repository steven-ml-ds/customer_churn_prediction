"""Generate Iteration 6 CLV prioritization and customer segmentation outputs."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from churn_prediction.business import (
    add_clv_priority_scores,
    build_customer_segment_summary,
    build_prediction_outcomes,
)
from churn_prediction.data import load_clean_data
from churn_prediction.features import split_features_target
from churn_prediction.modeling import predict_positive_probability
from churn_prediction.serving import DEFAULT_MODEL_THRESHOLD, build_selected_pipeline
from generate_iteration4_outputs import dataframe_to_markdown
from generate_iteration2_outputs import make_splits


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
CLV_REPORT_PATH = REPORT_DIR / "clv_priority_analysis.md"
SEGMENT_REPORT_PATH = REPORT_DIR / "customer_segmentation.md"
CLV_PRIORITY_PATH = REPORT_DIR / "clv_priority_customers.csv"
SEGMENT_SUMMARY_PATH = REPORT_DIR / "customer_segment_summary.csv"
EXPECTED_REMAINING_MONTHS = 12


def build_rank_comparison(prioritized: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Compare top customer lists from risk-only and CLV-weighted prioritization."""
    risk_top = set(
        prioritized.nsmallest(top_n, "risk_rank")["customer_id"].tolist()
    )
    clv_top = set(
        prioritized.nsmallest(top_n, "clv_priority_rank")["customer_id"].tolist()
    )
    return pd.DataFrame(
        [
            {
                "strategy": "risk_only",
                "top_customers": top_n,
                "actual_churners": int(
                    prioritized[prioritized["customer_id"].isin(risk_top)]["churn"].sum()
                ),
                "avg_churn_probability": prioritized[
                    prioritized["customer_id"].isin(risk_top)
                ]["churn_probability"].mean(),
                "total_estimated_clv": prioritized[
                    prioritized["customer_id"].isin(risk_top)
                ]["estimated_clv"].sum(),
                "total_priority_score": prioritized[
                    prioritized["customer_id"].isin(risk_top)
                ]["clv_priority_score"].sum(),
            },
            {
                "strategy": "clv_weighted",
                "top_customers": top_n,
                "actual_churners": int(
                    prioritized[prioritized["customer_id"].isin(clv_top)]["churn"].sum()
                ),
                "avg_churn_probability": prioritized[
                    prioritized["customer_id"].isin(clv_top)
                ]["churn_probability"].mean(),
                "total_estimated_clv": prioritized[
                    prioritized["customer_id"].isin(clv_top)
                ]["estimated_clv"].sum(),
                "total_priority_score": prioritized[
                    prioritized["customer_id"].isin(clv_top)
                ]["clv_priority_score"].sum(),
            },
        ]
    )


def plot_priority_comparison(rank_comparison: pd.DataFrame) -> None:
    plot_data = rank_comparison.melt(
        id_vars=["strategy"],
        value_vars=["total_estimated_clv", "total_priority_score"],
        var_name="metric",
        value_name="value",
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot_data, x="strategy", y="value", hue="metric", ax=ax)
    ax.set_title("Top 20 Outreach List: Risk-only vs CLV-weighted")
    ax.set_xlabel("")
    ax.set_ylabel("Value")
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clv_priority_comparison.png", dpi=160)
    plt.close(fig)


def plot_segment_summary(segment_summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=segment_summary,
        x="avg_estimated_clv",
        y="avg_churn_probability",
        size="customers",
        hue="segment",
        sizes=(120, 700),
        ax=ax,
    )
    ax.set_title("Customer Segments by Churn Risk and Estimated CLV")
    ax.set_xlabel("Average estimated CLV")
    ax.set_ylabel("Average churn probability")
    ax.set_ylim(0, 1)
    ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "customer_segments.png", dpi=160)
    plt.close(fig)


def write_clv_report(prioritized: pd.DataFrame, rank_comparison: pd.DataFrame) -> None:
    top_customers = prioritized.nsmallest(10, "clv_priority_rank")[
        [
            "customer_id",
            "churn_probability",
            "estimated_clv",
            "clv_priority_score",
            "risk_rank",
            "clv_priority_rank",
            "priority_tier",
            "churn",
        ]
    ]
    best_strategy = rank_comparison.sort_values("total_priority_score", ascending=False).iloc[0]
    lines = [
        "# CLV Priority Analysis",
        "",
        "## Method",
        "",
        f"- Estimated CLV proxy: `monthly_charges * {EXPECTED_REMAINING_MONTHS}` expected remaining months.",
        "- CLV priority score: `churn_probability * estimated_clv`.",
        "- This is not a full finance-grade lifetime value model; it is a transparent prioritization proxy from fields available in the Telco dataset.",
        "",
        "## Strategy Comparison",
        "",
        dataframe_to_markdown(rank_comparison),
        "",
        "## Recommendation",
        "",
        f"- The strongest top-20 strategy by total priority score is `{best_strategy['strategy']}`.",
        "- Use CLV-weighted ranking when retention resources are limited and high-value accounts should be prioritized.",
        "- Use risk-only ranking when the goal is maximum churn capture regardless of customer value.",
        "",
        "## Top CLV-weighted Customers",
        "",
        dataframe_to_markdown(top_customers),
        "",
        "## Figure",
        "",
        "- `reports/figures/clv_priority_comparison.png`",
        "",
    ]
    CLV_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_segmentation_report(segment_summary: pd.DataFrame) -> None:
    recommendations = pd.DataFrame(
        [
            {
                "segment": "high_value_high_risk",
                "recommended_action": "Personalized retention outreach",
            },
            {
                "segment": "high_value_low_risk",
                "recommended_action": "Maintain relationship and monitor",
            },
            {
                "segment": "low_value_high_risk",
                "recommended_action": "Low-cost automated campaign",
            },
            {
                "segment": "low_value_low_risk",
                "recommended_action": "No immediate intervention",
            },
        ]
    )
    report = segment_summary.merge(recommendations, on="segment", how="left")
    lines = [
        "# Customer Segmentation",
        "",
        "Customers are segmented using median churn probability and median estimated CLV on the held-out test split.",
        "",
        "## Segment Summary",
        "",
        dataframe_to_markdown(report),
        "",
        "## Interpretation",
        "",
        "- `high_value_high_risk` is the priority retention segment.",
        "- `high_value_low_risk` customers are valuable but do not need urgent churn intervention.",
        "- `low_value_high_risk` customers may still merit outreach, but low-cost channels are more appropriate.",
        "- `low_value_low_risk` customers should not consume scarce retention budget first.",
        "",
        "## Figure",
        "",
        "- `reports/figures/customer_segments.png`",
        "",
    ]
    SEGMENT_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_data(ROOT / "data" / "raw")
    train_df, _, test_df = make_splits(df)
    x_train, y_train = split_features_target(train_df)
    x_test, _ = split_features_target(test_df)

    model = build_selected_pipeline()
    model.fit(x_train, y_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        probability = predict_positive_probability(model, x_test)
    scored = build_prediction_outcomes(test_df, probability, DEFAULT_MODEL_THRESHOLD)
    prioritized = add_clv_priority_scores(
        scored,
        expected_remaining_months=EXPECTED_REMAINING_MONTHS,
    )
    segment_summary = build_customer_segment_summary(prioritized)
    rank_comparison = build_rank_comparison(prioritized)

    prioritized.to_csv(CLV_PRIORITY_PATH, index=False)
    segment_summary.to_csv(SEGMENT_SUMMARY_PATH, index=False)
    plot_priority_comparison(rank_comparison)
    plot_segment_summary(segment_summary)
    write_clv_report(prioritized, rank_comparison)
    write_segmentation_report(segment_summary)

    print(f"Wrote {CLV_REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {SEGMENT_REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {CLV_PRIORITY_PATH.relative_to(ROOT)}")
    print(f"Wrote {SEGMENT_SUMMARY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
