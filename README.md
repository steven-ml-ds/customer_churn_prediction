# Customer Churn Prediction

Business-oriented machine learning case study for predicting Telco customer churn, explaining churn drivers, and translating model scores into retention actions.

## Impact / Decision

**Question:** Which Telco customers should retention call first, and is calling them worth it?

**Decision this drives:** Rank all customers by expected value at risk and contact the
top segment. At the cost-sensitive operating threshold, the **top 30% of customers by
risk captures 69% of all churners** — so a retention team working a third of the base
reaches roughly seven of every ten churners instead of three.

**What it's worth:** Under the sample cost matrix (false negative ≫ false positive),
the optimal contact threshold is **0.10**, not the neutral 0.54 reporting point. At that
threshold the model trades precision (0.53) for recall (0.81) deliberately — missing a
churner costs more than an unnecessary call. The CLV-weighted ranking keeps the same
churn capture as risk-only ranking while steering effort toward higher-value accounts;
the high-value/high-risk segment (472 customers, 49% observed churn) is the program's
first call list.

**Trust:** Raw scores are *not* presented as probabilities — Platt calibration cuts
expected calibration error from **0.160 → 0.024**, so the ROI math above stands on
calibrated risk, not raw model output.

> Model: class-balanced Logistic Regression (chosen over XGBoost for explainability at
> equal recall) · ROC-AUC 0.849 · served via FastAPI `/predict`.

## Overview

This project goes beyond a classification score. It covers the full analysis path from data cleaning and EDA to model comparison, threshold tuning, SHAP explainability, FastAPI serving, retention ROI analysis, calibration review, CLV-weighted prioritization, and customer segmentation.

## Key Results

| Area | Result |
| --- | --- |
| Dataset | Telco Customer Churn, 7,032 cleaned customers |
| Selected model | Logistic Regression with class balancing |
| Test performance | Precision 0.527, Recall 0.807, F1 0.638, ROC-AUC 0.849 |
| Business threshold | Cost-sensitive analysis recommends threshold 0.10 under the sample cost matrix |
| Retention strategy | Top 30% risk segment captures 69.25% of churners |
| CLV prioritization | CLV-weighted top 20 keeps the same churn capture as risk-only while prioritizing higher estimated value |
| Segmentation | High-value/high-risk segment has 472 customers and 48.73% observed churn rate |
| Reliability | Platt calibration improves ECE from 0.1596 to 0.0237 |
| Serving | FastAPI `/health` and `/predict` endpoints |

## Project Highlights

- Built a reproducible data cleaning and validation pipeline.
- Compared Logistic Regression and XGBoost with recall-constrained threshold tuning.
- Selected Logistic Regression for stronger simplicity/explainability while meeting the recall objective.
- Used SHAP for global and customer-level explanations.
- Evaluated retention decisions with threshold cost analysis and ROI simulation.
- Added CLV-weighted prioritization to answer which customers should be contacted first.
- Segmented customers into business action groups by churn risk and estimated value.
- Exposed the selected model through a local FastAPI prediction service.

## Main Reports

- Data quality: [reports/data_quality_summary.md](reports/data_quality_summary.md)
- Modeling summary: [reports/modeling_summary.md](reports/modeling_summary.md)
- Business cost analysis: [reports/business_cost_analysis.md](reports/business_cost_analysis.md)
- Retention strategy simulation: [reports/retention_strategy_simulation.md](reports/retention_strategy_simulation.md)
- CLV priority analysis: [reports/clv_priority_analysis.md](reports/clv_priority_analysis.md)
- Customer segmentation: [reports/customer_segmentation.md](reports/customer_segmentation.md)
- Calibration analysis: [reports/calibration_analysis.md](reports/calibration_analysis.md)
- Customer case studies: [reports/customer_case_studies.md](reports/customer_case_studies.md)

## Model and Business Framing

The model is optimized for retention screening, where missing churners is more expensive than contacting some customers who would have stayed. The selected threshold for model reporting is `0.54`, while the sample cost matrix recommends a lower business threshold of `0.10` when false negatives are costly.

Raw churn scores are useful for ranking and thresholding, but they should not be presented as exact probabilities without calibration. The calibration report documents this explicitly.

Estimated CLV is a transparent portfolio proxy:

```text
estimated_clv = monthly_charges * 12
clv_priority_score = churn_probability * estimated_clv
```

This is not a finance-grade lifetime value model; it is used to demonstrate value-aware retention prioritization.

## Tech Stack

- Python, pandas, NumPy
- scikit-learn, XGBoost
- SHAP
- matplotlib, seaborn
- FastAPI, Uvicorn
- unittest

## Reproduce

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Regenerate reports and figures:

```bash
MPLCONFIGDIR=/private/tmp/churn_mpl PYTHONPATH=src python3 scripts/generate_iteration1_outputs.py
MPLCONFIGDIR=/private/tmp/churn_mpl PYTHONPATH=src python3 scripts/generate_iteration2_outputs.py
MPLCONFIGDIR=/private/tmp/churn_mpl PYTHONPATH=src:scripts python3 scripts/generate_iteration4_outputs.py
MPLCONFIGDIR=/private/tmp/churn_mpl PYTHONPATH=src:scripts python3 scripts/generate_iteration5_outputs.py
MPLCONFIGDIR=/private/tmp/churn_mpl PYTHONPATH=src:scripts python3 scripts/generate_iteration6_outputs.py
```

## API Demo

Train and save the local model artifact:

```bash
PYTHONPATH=src python3 scripts/train_model.py
```

Start the API:

```bash
PYTHONPATH=src python3 -m uvicorn churn_prediction.api:app --reload
```

Send an example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data @examples/predict_request.json
```

Example response:

```json
{
  "churn_probability": 0.8991,
  "threshold": 0.54,
  "prediction": 1,
  "risk_label": "high",
  "model_name": "logistic_regression",
  "model_version": "iteration-2.1"
}
```

## Notes

- The raw Telco CSV is committed because it is small enough for this portfolio repo.
- Generated model artifacts under `models/` are intentionally ignored.
- This is observational customer data, so explanations should be treated as decision support rather than causal proof.
