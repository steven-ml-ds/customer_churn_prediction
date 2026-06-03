"""Generate Iteration 1 EDA notebook and portfolio figures for the Telco dataset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from churn_prediction.data import RAW_FILE, clean_churn_dataset, load_raw_data, validate_churn_dataset


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
NOTEBOOK_PATH = ROOT / "notebooks" / "01_data_cleaning_eda.ipynb"
DATA_QUALITY_PATH = ROOT / "reports" / "data_quality_summary.md"
PALETTE = {
    "retained": "#2a9d8f",
    "churned": "#e76f51",
    "primary": "#3d5a80",
    "accent": "#ee6c4d",
}


def churn_rate_summary(df: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Return churn counts and churn rate for one grouping column."""
    return (
        df.groupby(group_column, observed=True)["churn"]
        .agg(records="count", churn_rate="mean")
        .reset_index()
        .assign(churn_rate=lambda frame: frame["churn_rate"] * 100)
        .sort_values("churn_rate", ascending=False)
    )


def save_target_distribution(df: pd.DataFrame) -> None:
    target_summary = df.groupby("churn").size().reset_index(name="records")
    target_summary["status"] = target_summary["churn"].map({0: "Retained", 1: "Churned"})

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(
        data=target_summary,
        x="status",
        y="records",
        palette=[PALETTE["retained"], PALETTE["churned"]],
        hue="status",
        legend=False,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="{:,.0f}", padding=3, fontsize=9)
    ax.set_title("Target Distribution")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Customer Records")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "target_distribution.png", dpi=160)
    plt.close(fig)


def save_churn_by_contract(df: pd.DataFrame) -> None:
    contract_rate = churn_rate_summary(df, "contract")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=contract_rate, x="contract", y="churn_rate", color=PALETTE["primary"], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_title("Churn Rate by Contract Type")
    ax.set_xlabel("Contract")
    ax.set_ylabel("Churn Rate")
    ax.set_ylim(0, max(60, contract_rate["churn_rate"].max() + 10))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_by_contract.png", dpi=160)
    plt.close(fig)


def save_churn_by_service(df: pd.DataFrame) -> None:
    service_rate = churn_rate_summary(df, "internet_service")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=service_rate, x="internet_service", y="churn_rate", color=PALETTE["accent"], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_title("Churn Rate by Internet Service")
    ax.set_xlabel("Internet Service")
    ax.set_ylabel("Churn Rate")
    ax.set_ylim(0, max(60, service_rate["churn_rate"].max() + 10))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_by_internet_service.png", dpi=160)
    plt.close(fig)


def save_numeric_distribution(df: pd.DataFrame, column: str, filename: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        data=df,
        x=column,
        hue="churn",
        bins=30,
        stat="density",
        common_norm=False,
        palette=[PALETTE["retained"], PALETTE["churned"]],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel(column.replace("_", " ").title())
    ax.set_ylabel("Density")
    handles = ax.get_legend().legend_handles if ax.get_legend() else []
    if handles:
        ax.legend(handles, ["Retained", "Churned"], title="Outcome")
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=160)
    plt.close(fig)


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: f"{value:.2f}")
    headers = [str(column) for column in display.columns]
    rows = display.astype(str).values.tolist()
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(row) + " |" for row in rows],
        ]
    )


def write_data_quality_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    raw_quality = validate_churn_dataset(raw_df)
    clean_quality = validate_churn_dataset(clean_df)
    target_summary = (
        clean_df["churn"]
        .value_counts()
        .rename_axis("churn")
        .reset_index(name="records")
        .sort_values("churn")
    )
    target_summary["label"] = target_summary["churn"].map({0: "Retained", 1: "Churned"})
    target_summary["share"] = target_summary["records"] / len(clean_df) * 100

    missing_total_charges = raw_df["TotalCharges"].astype(str).str.strip().eq("").sum()
    lines = [
        "# Data Quality Summary",
        "",
        "## Dataset",
        "",
        f"- Source file: `{RAW_FILE}`",
        f"- Raw rows / columns: `{raw_quality['row_count']:,}` / `{raw_quality['column_count']}`",
        f"- Clean rows / columns: `{clean_quality['row_count']:,}` / `{clean_quality['column_count']}`",
        f"- Rows removed during cleaning: `{raw_quality['row_count'] - clean_quality['row_count']:,}`",
        f"- Blank `TotalCharges` values removed: `{missing_total_charges:,}`",
        f"- Duplicate cleaned `customer_id` values: `{clean_quality['duplicate_customer_ids']:,}`",
        "",
        "## Target Distribution",
        "",
        dataframe_to_markdown(target_summary[["label", "churn", "records", "share"]]),
        "",
        "## Cleaning Rules",
        "",
        "- Standardize source column names to snake_case.",
        "- Map `Churn`: `Yes` to `1`, `No` to `0`.",
        "- Convert `TotalCharges` to numeric and remove rows where it is blank.",
        "- Keep `customer_id` as an identifier only; it is excluded from modeling features.",
        "",
    ]
    DATA_QUALITY_PATH.write_text("\n".join(lines), encoding="utf-8")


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


def build_notebook() -> dict:
    cells = [
        markdown(
            "# 01 Data Cleaning and EDA\n\n"
            "This notebook loads the Telco customer churn CSV, applies reusable cleaning "
            "helpers, validates data quality, explores churn patterns, and saves figures "
            "under `reports/figures/`."
        ),
        markdown("## Reproduce Iteration 1 Outputs"),
        code(
            "from pathlib import Path\n"
            "import sys\n\n"
            "PROJECT_ROOT = Path.cwd().resolve()\n"
            "if PROJECT_ROOT.name == 'notebooks':\n"
            "    PROJECT_ROOT = PROJECT_ROOT.parent\n\n"
            "sys.path.append(str(PROJECT_ROOT / 'src'))\n"
            "sys.path.append(str(PROJECT_ROOT / 'scripts'))\n\n"
            "from generate_iteration1_outputs import main\n\n"
            "main()\n"
        ),
        markdown(
            "## Interpretation Notes\n\n"
            "- Churn is moderately imbalanced, so recall and precision-recall behavior matter in modeling.\n"
            "- Month-to-month contracts and fiber optic internet service show elevated churn rates.\n"
            "- Tenure, monthly charges, and total charges provide useful numeric context for churn risk.\n"
            "- These are associations in an observational dataset, not causal claims."
        ),
    ]
    return {
        "cells": cells,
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


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(ROOT / "data" / "raw")
    clean_df = clean_churn_dataset(raw_df)
    write_data_quality_summary(raw_df, clean_df)

    save_target_distribution(clean_df)
    save_churn_by_contract(clean_df)
    save_churn_by_service(clean_df)
    save_numeric_distribution(clean_df, "tenure", "churn_by_tenure.png", "Tenure Distribution by Outcome")
    save_numeric_distribution(
        clean_df,
        "monthly_charges",
        "churn_by_monthly_charges.png",
        "Monthly Charges Distribution by Outcome",
    )
    save_numeric_distribution(
        clean_df,
        "total_charges",
        "churn_by_total_charges.png",
        "Total Charges Distribution by Outcome",
    )

    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    print(f"Raw shape: {raw_df.shape}")
    print(f"Clean shape: {clean_df.shape}")
    print(f"Wrote {DATA_QUALITY_PATH.relative_to(ROOT)}")
    print(f"Wrote {NOTEBOOK_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
