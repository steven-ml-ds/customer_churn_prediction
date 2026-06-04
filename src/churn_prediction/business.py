"""Business evaluation helpers for churn decision support."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


SEGMENT_ORDER = [
    "high_value_high_risk",
    "high_value_low_risk",
    "low_value_high_risk",
    "low_value_low_risk",
]


def build_prediction_outcomes(
    df: pd.DataFrame,
    churn_probability: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Return a dataframe with predicted churn and confusion-matrix outcome labels."""
    scored = df.copy()
    scored["churn_probability"] = np.asarray(churn_probability)
    scored["predicted_churn"] = (scored["churn_probability"] >= threshold).astype(int)
    conditions = [
        (scored["churn"] == 1) & (scored["predicted_churn"] == 1),
        (scored["churn"] == 0) & (scored["predicted_churn"] == 1),
        (scored["churn"] == 0) & (scored["predicted_churn"] == 0),
        (scored["churn"] == 1) & (scored["predicted_churn"] == 0),
    ]
    labels = ["true_positive", "false_positive", "true_negative", "false_negative"]
    scored["prediction_outcome"] = np.select(conditions, labels, default="unknown")
    return scored


def build_threshold_value_table(
    y_true: np.ndarray,
    churn_probability: np.ndarray,
    thresholds: Iterable[float],
    true_positive_value: float = 200,
    false_positive_value: float = -10,
    false_negative_value: float = -300,
    true_negative_value: float = 0,
) -> pd.DataFrame:
    """Evaluate threshold-level classification metrics and business net value."""
    rows = []
    y_true = np.asarray(y_true)
    churn_probability = np.asarray(churn_probability)
    for threshold in thresholds:
        prediction = (churn_probability >= float(threshold)).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
        net_value = (
            tp * true_positive_value
            + fp * false_positive_value
            + fn * false_negative_value
            + tn * true_negative_value
        )
        rows.append(
            {
                "threshold": float(threshold),
                "true_positives": int(tp),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_negatives": int(tn),
                "precision": float(precision_score(y_true, prediction, zero_division=0)),
                "recall": float(recall_score(y_true, prediction, zero_division=0)),
                "f1": float(f1_score(y_true, prediction, zero_division=0)),
                "expected_profit": float(tp * true_positive_value),
                "expected_cost": float(abs(fp * false_positive_value) + abs(fn * false_negative_value)),
                "net_value": float(net_value),
            }
        )
    return pd.DataFrame(rows)


def add_clv_priority_scores(
    scored_df: pd.DataFrame,
    expected_remaining_months: int = 12,
) -> pd.DataFrame:
    """Estimate CLV proxy and rank customers by churn-risk-weighted value."""
    prioritized = scored_df.copy()
    prioritized["estimated_clv"] = (
        prioritized["monthly_charges"] * expected_remaining_months
    ).round(2)
    prioritized["clv_priority_score"] = (
        prioritized["churn_probability"] * prioritized["estimated_clv"]
    ).round(4)
    prioritized["risk_rank"] = (
        prioritized["churn_probability"].rank(method="first", ascending=False).astype(int)
    )
    prioritized["clv_priority_rank"] = (
        prioritized["clv_priority_score"].rank(method="first", ascending=False).astype(int)
    )
    top_20_cutoff = max(1, int(np.ceil(len(prioritized) * 0.20)))
    top_50_cutoff = max(1, int(np.ceil(len(prioritized) * 0.50)))
    conditions = [
        prioritized["clv_priority_rank"] <= top_20_cutoff,
        prioritized["clv_priority_rank"] <= top_50_cutoff,
    ]
    prioritized["priority_tier"] = np.select(
        conditions,
        ["top_20", "top_50"],
        default="lower_priority",
    )
    return prioritized


def build_customer_segment_summary(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize customers across risk and CLV business quadrants."""
    segmented = scored_df.copy()
    if "clv_priority_score" not in segmented.columns:
        segmented["clv_priority_score"] = (
            segmented["churn_probability"] * segmented["estimated_clv"]
        )
    risk_cutoff = segmented["churn_probability"].median()
    clv_cutoff = segmented["estimated_clv"].median()
    high_risk = segmented["churn_probability"] >= risk_cutoff
    high_value = segmented["estimated_clv"] >= clv_cutoff
    conditions = [
        high_value & high_risk,
        high_value & ~high_risk,
        ~high_value & high_risk,
        ~high_value & ~high_risk,
    ]
    segmented["segment"] = np.select(conditions, SEGMENT_ORDER, default="low_value_low_risk")
    summary = (
        segmented.groupby("segment", observed=True)
        .agg(
            customers=("customer_id", "size"),
            churners=("churn", "sum"),
            churn_rate=("churn", "mean"),
            avg_churn_probability=("churn_probability", "mean"),
            avg_estimated_clv=("estimated_clv", "mean"),
            total_estimated_clv=("estimated_clv", "sum"),
            avg_priority_score=("clv_priority_score", "mean"),
        )
        .reset_index()
    )
    summary["segment"] = pd.Categorical(
        summary["segment"],
        categories=SEGMENT_ORDER,
        ordered=True,
    )
    return summary.sort_values("segment").reset_index(drop=True)


def build_retention_strategy_table(
    scored_df: pd.DataFrame,
    top_shares: Iterable[float] = (0.05, 0.10, 0.20, 0.30),
    contact_cost: float = 20,
    retention_success_rate: float = 0.25,
    average_customer_value: float = 500,
) -> pd.DataFrame:
    """Simulate retention campaign ROI for top-risk customer segments."""
    ranked = scored_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    rows = []
    total_customers = len(ranked)
    for share in top_shares:
        contacted_count = max(1, int(round(total_customers * share)))
        contacted = ranked.head(contacted_count)
        actual_churners = int(contacted["churn"].sum())
        expected_retained = actual_churners * retention_success_rate
        campaign_cost = contacted_count * contact_cost
        revenue_preserved = expected_retained * average_customer_value
        net_value = revenue_preserved - campaign_cost
        rows.append(
            {
                "top_share": float(share),
                "customers_contacted": int(contacted_count),
                "actual_churners_contacted": actual_churners,
                "churn_capture_rate": float(actual_churners / scored_df["churn"].sum()),
                "expected_retained_customers": float(expected_retained),
                "campaign_cost": float(campaign_cost),
                "expected_revenue_preserved": float(revenue_preserved),
                "net_value": float(net_value),
                "roi_ratio": float(net_value / campaign_cost) if campaign_cost else 0.0,
            }
        )
    return pd.DataFrame(rows)
