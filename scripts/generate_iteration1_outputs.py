"""Generate Iteration 1 EDA notebook and portfolio figures."""

from __future__ import annotations

import json
import gc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from churn_prediction.data import clean_churn_dataset, load_raw_data, validate_churn_dataset


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
NOTEBOOK_PATH = ROOT / "notebooks" / "01_data_cleaning_eda.ipynb"
NUMERIC_FEATURES = [
    "age",
    "tenure",
    "usage_frequency",
    "support_calls",
    "payment_delay",
    "total_spend",
    "last_interaction",
]
CATEGORICAL_FEATURES = ["gender", "subscription_type", "contract_length"]
PALETTE = {
    "retained": "#2a9d8f",
    "churned": "#e76f51",
    "train": "#3d5a80",
    "test": "#ee6c4d",
}


def churn_rate_summary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    """Return a compact churn-rate summary for one grouping column."""
    frames = []
    for split, frame in [("Train", train_df), ("Test", test_df)]:
        summary = (
            frame.groupby(group_column)["churn"]
            .mean()
            .mul(100)
            .reset_index(name="churn_rate")
        )
        summary.insert(0, "split", split)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def save_target_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    frames = []
    for split, frame in [("Train", train_df), ("Test", test_df)]:
        summary = frame.groupby("churn").size().reset_index(name="records")
        summary.insert(0, "split", split)
        frames.append(summary)
    target_summary = pd.concat(frames, ignore_index=True)
    target_summary["status"] = target_summary["churn"].map({0: "Retained", 1: "Churned"})

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=target_summary,
        x="split",
        y="records",
        hue="status",
        palette=[PALETTE["retained"], PALETTE["churned"]],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="{:,.0f}", padding=3, fontsize=9)
    ax.set_title("Target Distribution by Split")
    ax.set_xlabel("Dataset Split")
    ax.set_ylabel("Customer Records")
    ax.legend(title="Outcome")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "target_distribution.png", dpi=160)
    plt.close(fig)


def save_churn_by_contract_length(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    contract_rate = churn_rate_summary(train_df, test_df, "contract_length")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=contract_rate,
        x="contract_length",
        y="churn_rate",
        hue="split",
        palette=[PALETTE["train"], PALETTE["test"]],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_title("Churn Rate by Contract Length")
    ax.set_xlabel("Contract Length")
    ax.set_ylabel("Churn Rate")
    ax.set_ylim(0, 110)
    ax.legend(title="Split")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_by_contract_length.png", dpi=160)
    plt.close(fig)


def save_churn_by_support_calls(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    support_rate = churn_rate_summary(train_df, test_df, "support_calls")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(
        data=support_rate,
        x="support_calls",
        y="churn_rate",
        hue="split",
        marker="o",
        palette=[PALETTE["train"], PALETTE["test"]],
        ax=ax,
    )
    ax.set_title("Churn Rate by Support Calls")
    ax.set_xlabel("Support Calls")
    ax.set_ylabel("Churn Rate")
    ax.set_ylim(0, 105)
    ax.legend(title="Split")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_by_support_calls.png", dpi=160)
    plt.close(fig)


def save_churn_by_payment_delay(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    payment_rate = churn_rate_summary(train_df, test_df, "payment_delay")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(
        data=payment_rate,
        x="payment_delay",
        y="churn_rate",
        hue="split",
        marker="o",
        palette=[PALETTE["train"], PALETTE["test"]],
        ax=ax,
    )
    ax.set_title("Churn Rate by Payment Delay")
    ax.set_xlabel("Payment Delay")
    ax.set_ylabel("Churn Rate")
    ax.set_ylim(0, 105)
    ax.legend(title="Split")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_by_payment_delay.png", dpi=160)
    plt.close(fig)


def save_churn_by_total_spend(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    bins = train_df["total_spend"].quantile([0, 0.2, 0.4, 0.6, 0.8, 1]).drop_duplicates()
    frames = []
    for split, frame in [("Train", train_df), ("Test", test_df)]:
        spend_frame = pd.DataFrame(
            {
                "total_spend_band": pd.cut(
                    frame["total_spend"],
                    bins=bins,
                    include_lowest=True,
                ),
                "churn": frame["churn"],
            }
        )
        summary = (
            spend_frame.groupby("total_spend_band", observed=True)["churn"]
            .mean()
            .mul(100)
            .reset_index(name="churn_rate")
        )
        summary.insert(0, "split", split)
        frames.append(summary)
    spend_rate = pd.concat(frames, ignore_index=True)
    spend_rate["total_spend_band"] = spend_rate["total_spend_band"].astype(str)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(
        data=spend_rate,
        x="total_spend_band",
        y="churn_rate",
        hue="split",
        marker="o",
        palette=[PALETTE["train"], PALETTE["test"]],
        ax=ax,
    )
    ax.set_title("Churn Rate by Total Spend Band")
    ax.set_xlabel("Total Spend Band")
    ax.set_ylabel("Churn Rate")
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylim(0, 105)
    ax.legend(title="Split")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "churn_by_total_spend.png", dpi=160)
    plt.close(fig)


def save_train_test_drift_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    rows = []
    for column in NUMERIC_FEATURES:
        train_mean = train_df[column].mean()
        test_mean = test_df[column].mean()
        train_std = train_df[column].std()
        rows.append(
            {
                "feature": f"{column} mean",
                "scaled_difference": (test_mean - train_mean) / train_std,
            }
        )

    for column in CATEGORICAL_FEATURES:
        train_dist = train_df[column].value_counts(normalize=True)
        test_dist = test_df[column].value_counts(normalize=True)
        index = train_dist.index.union(test_dist.index)
        max_diff = (
            test_dist.reindex(index, fill_value=0) - train_dist.reindex(index, fill_value=0)
        ).abs().max()
        rows.append({"feature": f"{column} max share", "scaled_difference": max_diff})

    drift = pd.DataFrame(rows).sort_values(
        "scaled_difference",
        key=lambda series: series.abs(),
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [
        PALETTE["test"] if value > 0 else PALETTE["train"]
        for value in drift["scaled_difference"]
    ]
    ax.barh(drift["feature"], drift["scaled_difference"], color=colors)
    ax.axvline(0, color="#293241", linewidth=1)
    ax.set_title("Train/Test Drift Summary")
    ax.set_xlabel("Scaled Difference")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "train_test_drift_summary.png", dpi=160)
    plt.close(fig)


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
            "This notebook loads the prepared churn training and testing CSV files, "
            "applies reusable cleaning helpers, validates data quality, explores churn "
            "patterns, checks train/test drift, and saves figures under `reports/figures/`."
        ),
        markdown(
            "## Setup\n\n"
            "Reusable cleaning logic lives in `src/churn_prediction/`. `customer_id` "
            "is retained as an identifier and excluded from feature analysis."
        ),
        code(
            "from pathlib import Path\n"
            "import sys\n\n"
            "import matplotlib.pyplot as plt\n"
            "import pandas as pd\n"
            "import seaborn as sns\n\n"
            "PROJECT_ROOT = Path.cwd().resolve()\n"
            "if PROJECT_ROOT.name == 'notebooks':\n"
            "    PROJECT_ROOT = PROJECT_ROOT.parent\n\n"
            "sys.path.append(str(PROJECT_ROOT / 'src'))\n\n"
            "from churn_prediction.data import (\n"
            "    FEATURE_COLUMNS,\n"
            "    clean_churn_dataset,\n"
            "    load_raw_data,\n"
            "    validate_churn_dataset,\n"
            ")\n\n"
            "sns.set_theme(style='whitegrid', context='notebook')\n"
            "FIG_DIR = PROJECT_ROOT / 'reports' / 'figures'\n"
            "FIG_DIR.mkdir(parents=True, exist_ok=True)\n"
        ),
        markdown("## Load and Clean Data"),
        code(
            "raw_train, raw_test = load_raw_data(PROJECT_ROOT / 'data' / 'raw')\n"
            "raw_train_shape = raw_train.shape\n"
            "raw_test_shape = raw_test.shape\n"
            "train_df = clean_churn_dataset(raw_train)\n"
            "test_df = clean_churn_dataset(raw_test)\n"
            "del raw_train, raw_test\n\n"
            "print(f'Raw train shape: {raw_train_shape}')\n"
            "print(f'Clean train shape: {train_df.shape}')\n"
            "print(f'Raw test shape: {raw_test_shape}')\n"
            "print(f'Clean test shape: {test_df.shape}')\n"
        ),
        code(
            "train_quality = validate_churn_dataset(train_df)\n"
            "test_quality = validate_churn_dataset(test_df)\n\n"
            "pd.DataFrame([\n"
            "    {\n"
            "        'split': 'train',\n"
            "        'row_count': train_quality['row_count'],\n"
            "        'fully_missing_rows': train_quality['fully_missing_rows'],\n"
            "        'duplicate_customer_ids': train_quality['duplicate_customer_ids'],\n"
            "    },\n"
            "    {\n"
            "        'split': 'test',\n"
            "        'row_count': test_quality['row_count'],\n"
            "        'fully_missing_rows': test_quality['fully_missing_rows'],\n"
            "        'duplicate_customer_ids': test_quality['duplicate_customer_ids'],\n"
            "    },\n"
            "])\n"
        ),
        code(
            "def split_churn_summary(group_column):\n"
            "    frames = []\n"
            "    for split, frame in [('Train', train_df), ('Test', test_df)]:\n"
            "        summary = (\n"
            "            frame.groupby(group_column)['churn']\n"
            "            .agg(records='count', churn_rate='mean')\n"
            "            .reset_index()\n"
            "        )\n"
            "        summary.insert(0, 'split', split)\n"
            "        summary['churn_rate'] = summary['churn_rate'].mul(100).round(2)\n"
            "        frames.append(summary)\n"
            "    return pd.concat(frames, ignore_index=True)\n"
        ),
        markdown("## Target Distribution"),
        code(
            "target_frames = []\n"
            "for split, frame in [('Train', train_df), ('Test', test_df)]:\n"
            "    summary = frame.groupby('churn').size().reset_index(name='records')\n"
            "    summary.insert(0, 'split', split)\n"
            "    target_frames.append(summary)\n"
            "target_summary = pd.concat(target_frames, ignore_index=True)\n"
            "target_summary['status'] = target_summary['churn'].map({0: 'Retained', 1: 'Churned'})\n"
            "target_summary\n"
        ),
        code(
            "fig, ax = plt.subplots(figsize=(8, 5))\n"
            "sns.barplot(data=target_summary, x='split', y='records', hue='status', ax=ax)\n"
            "for container in ax.containers:\n"
            "    ax.bar_label(container, fmt='{:,.0f}', padding=3, fontsize=9)\n"
            "ax.set_title('Target Distribution by Split')\n"
            "ax.set_xlabel('Dataset Split')\n"
            "ax.set_ylabel('Customer Records')\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'target_distribution.png', dpi=160)\n"
            "plt.show()\n"
        ),
        markdown(
            "## Categorical Churn Patterns\n\n"
            "Contract length is the strongest early categorical signal. The training "
            "split shows a suspicious pattern where every monthly-contract customer "
            "churned, while the testing split shows a much lower monthly churn rate."
        ),
        code(
            "for feature in ['gender', 'subscription_type', 'contract_length']:\n"
            "    summary = split_churn_summary(feature)\n"
            "    print(f'\\n{feature}')\n"
            "    display(summary)\n"
        ),
        code(
            "contract_rate = split_churn_summary('contract_length')\n\n"
            "fig, ax = plt.subplots(figsize=(8, 5))\n"
            "sns.barplot(data=contract_rate, x='contract_length', y='churn_rate', hue='split', ax=ax)\n"
            "for container in ax.containers:\n"
            "    ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=9)\n"
            "ax.set_title('Churn Rate by Contract Length')\n"
            "ax.set_xlabel('Contract Length')\n"
            "ax.set_ylabel('Churn Rate')\n"
            "ax.set_ylim(0, 110)\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'churn_by_contract_length.png', dpi=160)\n"
            "plt.show()\n"
        ),
        markdown(
            "## Numeric Churn Patterns\n\n"
            "Support calls, payment delay, total spend, last interaction, and age "
            "show the clearest first-pass relationships with churn."
        ),
        code(
            "numeric_features = [\n"
            "    'age',\n"
            "    'tenure',\n"
            "    'usage_frequency',\n"
            "    'support_calls',\n"
            "    'payment_delay',\n"
            "    'total_spend',\n"
            "    'last_interaction',\n"
            "]\n\n"
            "correlation_summary = (\n"
            "    train_df[numeric_features + ['churn']]\n"
            "    .corr(numeric_only=True)['churn']\n"
            "    .drop('churn')\n"
            "    .sort_values(key=lambda series: series.abs(), ascending=False)\n"
            "    .reset_index()\n"
            "    .rename(columns={'index': 'feature', 'churn': 'correlation_with_churn'})\n"
            ")\n"
            "correlation_summary\n"
        ),
        code(
            "support_rate = split_churn_summary('support_calls')\n\n"
            "fig, ax = plt.subplots(figsize=(8, 5))\n"
            "sns.lineplot(data=support_rate, x='support_calls', y='churn_rate', hue='split', marker='o', ax=ax)\n"
            "ax.set_title('Churn Rate by Support Calls')\n"
            "ax.set_xlabel('Support Calls')\n"
            "ax.set_ylabel('Churn Rate')\n"
            "ax.set_ylim(0, 105)\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'churn_by_support_calls.png', dpi=160)\n"
            "plt.show()\n"
        ),
        code(
            "payment_rate = split_churn_summary('payment_delay')\n\n"
            "fig, ax = plt.subplots(figsize=(8, 5))\n"
            "sns.lineplot(data=payment_rate, x='payment_delay', y='churn_rate', hue='split', marker='o', ax=ax)\n"
            "ax.set_title('Churn Rate by Payment Delay')\n"
            "ax.set_xlabel('Payment Delay')\n"
            "ax.set_ylabel('Churn Rate')\n"
            "ax.set_ylim(0, 105)\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'churn_by_payment_delay.png', dpi=160)\n"
            "plt.show()\n"
        ),
        code(
            "bins = train_df['total_spend'].quantile([0, 0.2, 0.4, 0.6, 0.8, 1]).drop_duplicates()\n"
            "spend_frames = []\n"
            "for split, frame in [('Train', train_df), ('Test', test_df)]:\n"
            "    spend_frame = pd.DataFrame({\n"
            "        'total_spend_band': pd.cut(frame['total_spend'], bins=bins, include_lowest=True),\n"
            "        'churn': frame['churn'],\n"
            "    })\n"
            "    summary = (\n"
            "        spend_frame.groupby('total_spend_band', observed=True)['churn']\n"
            "        .mean()\n"
            "        .mul(100)\n"
            "        .reset_index(name='churn_rate')\n"
            "    )\n"
            "    summary.insert(0, 'split', split)\n"
            "    spend_frames.append(summary)\n"
            "spend_rate = pd.concat(spend_frames, ignore_index=True)\n"
            "spend_rate['total_spend_band'] = spend_rate['total_spend_band'].astype(str)\n\n"
            "fig, ax = plt.subplots(figsize=(10, 5))\n"
            "sns.lineplot(data=spend_rate, x='total_spend_band', y='churn_rate', hue='split', marker='o', ax=ax)\n"
            "ax.set_title('Churn Rate by Total Spend Band')\n"
            "ax.set_xlabel('Total Spend Band')\n"
            "ax.set_ylabel('Churn Rate')\n"
            "ax.tick_params(axis='x', rotation=20)\n"
            "ax.set_ylim(0, 105)\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'churn_by_total_spend.png', dpi=160)\n"
            "plt.show()\n"
        ),
        markdown("## Train/Test Drift Check"),
        code(
            "numeric_drift = pd.DataFrame({\n"
            "    'train_mean': train_df[numeric_features].mean(),\n"
            "    'test_mean': test_df[numeric_features].mean(),\n"
            "})\n"
            "numeric_drift['difference'] = numeric_drift['test_mean'] - numeric_drift['train_mean']\n"
            "numeric_drift.round(3)\n"
        ),
        code(
            "contract_train_test = split_churn_summary('contract_length')\n"
            "contract_train_test\n"
        ),
        code(
            "rows = []\n"
            "for column in numeric_features:\n"
            "    rows.append({\n"
            "        'feature': f'{column} mean',\n"
            "        'scaled_difference': (\n"
            "            test_df[column].mean() - train_df[column].mean()\n"
            "        ) / train_df[column].std(),\n"
            "    })\n"
            "for column in ['gender', 'subscription_type', 'contract_length']:\n"
            "    train_dist = train_df[column].value_counts(normalize=True)\n"
            "    test_dist = test_df[column].value_counts(normalize=True)\n"
            "    index = train_dist.index.union(test_dist.index)\n"
            "    max_diff = (\n"
            "        test_dist.reindex(index, fill_value=0) - train_dist.reindex(index, fill_value=0)\n"
            "    ).abs().max()\n"
            "    rows.append({'feature': f'{column} max share', 'scaled_difference': max_diff})\n\n"
            "drift = pd.DataFrame(rows).sort_values(\n"
            "    'scaled_difference', key=lambda series: series.abs(), ascending=True\n"
            ")\n"
            "fig, ax = plt.subplots(figsize=(9, 6))\n"
            "ax.barh(drift['feature'], drift['scaled_difference'])\n"
            "ax.axvline(0, color='black', linewidth=1)\n"
            "ax.set_title('Train/Test Drift Summary')\n"
            "ax.set_xlabel('Scaled Difference')\n"
            "fig.tight_layout()\n"
            "fig.savefig(FIG_DIR / 'train_test_drift_summary.png', dpi=160)\n"
            "plt.show()\n"
        ),
        markdown(
            "## Iteration 1 Takeaways\n\n"
            "- The cleaned training set has 440,832 records after removing one fully empty row.\n"
            "- The cleaned testing set has 64,374 records.\n"
            "- Training churn rate is about 56.7%; testing churn rate is about 47.4%.\n"
            "- Support calls, payment delay, total spend, and contract length show strong first-pass churn relationships.\n"
            "- The monthly-contract pattern differs sharply between train and test, so modeling should use careful validation and avoid overclaiming causal explanations from that feature alone."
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

    raw_train, raw_test = load_raw_data(ROOT / "data" / "raw")
    raw_train_shape = raw_train.shape
    raw_test_shape = raw_test.shape
    train_df = clean_churn_dataset(raw_train)
    del raw_train
    test_df = clean_churn_dataset(raw_test)
    del raw_test
    gc.collect()
    train_quality = validate_churn_dataset(train_df)
    test_quality = validate_churn_dataset(test_df)
    print(f"Raw train shape: {raw_train_shape}")
    print(f"Clean train shape: {train_df.shape}")
    print(f"Raw test shape: {raw_test_shape}")
    print(f"Clean test shape: {test_df.shape}")
    print(f"Clean train churn counts: {train_quality['churn_counts']}")
    print(f"Clean test churn counts: {test_quality['churn_counts']}")

    for label, writer in [
        ("target_distribution", lambda: save_target_distribution(train_df, test_df)),
        ("churn_by_contract_length", lambda: save_churn_by_contract_length(train_df, test_df)),
        ("churn_by_support_calls", lambda: save_churn_by_support_calls(train_df, test_df)),
        ("churn_by_payment_delay", lambda: save_churn_by_payment_delay(train_df, test_df)),
        ("churn_by_total_spend", lambda: save_churn_by_total_spend(train_df, test_df)),
        ("train_test_drift_summary", lambda: save_train_test_drift_summary(train_df, test_df)),
    ]:
        print(f"Generating {label}...", flush=True)
        writer()
        print(f"Generated {label}", flush=True)

    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    for path in sorted(FIG_DIR.glob("*.png")):
        print(f"Generated {path.relative_to(ROOT)}")
    print(f"Generated {NOTEBOOK_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
