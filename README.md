# Customer Churn Prediction

End-to-end machine learning case study for predicting telecom customer churn, explaining churn drivers, and serving retention-risk predictions through a FastAPI endpoint.

## At a Glance

| Area | Result |
| --- | --- |
| Dataset | Telco Customer Churn, 7,032 cleaned customer records |
| Business objective | Retention screening with churn recall >= 0.75 |
| Selected model | Logistic Regression with class balancing |
| Held-out test performance | Precision 0.527, Recall 0.807, F1 0.638, ROC-AUC 0.849 |
| Business threshold | Cost-sensitive threshold analysis recommends 0.10 under the sample cost matrix |
| Retention strategy | Top 30% risk segment captures 69.25% of churners in the held-out test split |
| CLV prioritization | CLV-weighted top 20 keeps the same churn capture as risk-only while prioritizing higher estimated value |
| Customer segmentation | High-value/high-risk segment has 472 customers and 48.73% observed churn rate |
| Explainability | SHAP summary with tenure, charges, contract, and internet service as top drivers |
| Model reliability | Platt calibration improves probability calibration; raw API score is best treated as a ranking signal |
| Serving | FastAPI `/health` and `/predict` endpoints |

## Project Highlights

- Built a reproducible data cleaning and validation pipeline for the Telco churn dataset.
- Compared Logistic Regression and XGBoost with recall-constrained threshold tuning.
- Chose the simpler Logistic Regression model because it met the recall goal, stayed within the validation F1 simplicity margin, and generalized slightly better on the held-out test set.
- Generated portfolio-ready EDA, modeling, threshold, error analysis, business cost, retention ROI, calibration, and SHAP reports.
- Added customer-level local explanations for high-, medium-, and low-risk predictions.
- Added CLV-weighted prioritization and customer segmentation to connect churn risk with retention actions.
- Added a local model training script and FastAPI prediction service without committing binary model artifacts.

## Quick Demo

Train the selected model:

```bash
PYTHONPATH=src python3 scripts/train_model.py
```

Start the API:

```bash
PYTHONPATH=src python3 -m uvicorn churn_prediction.api:app --reload
```

Send an example prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data @examples/predict_request.json
```

## Project Goal

The goal is to identify customers at high risk of churn before they leave, understand which account and service factors are associated with churn risk, and choose a practical decision threshold for retention outreach.

This project demonstrates:

- Reproducible Python data cleaning
- Exploratory churn analysis
- Numeric and categorical preprocessing pipelines
- Traditional vs modern model comparison
- Recall/F1 threshold selection
- SHAP explainability
- CLV-weighted retention prioritization
- Customer segmentation for retention actions
- Portfolio reporting with saved figures and markdown summaries

## Dataset

This project uses the Telco Customer Churn dataset:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The dataset contains customer demographics, account tenure, subscribed services, billing attributes, contract type, charges, and churn outcome.

### Target

```text
Churn = 1 means the customer churned
Churn = 0 means the customer did not churn
```

During cleaning, `Churn` is mapped from `Yes` / `No` to `1` / `0`.

### Data Quality

- Raw rows: 7,043
- Clean rows: 7,032
- Rows removed: 11 records with blank `TotalCharges`
- Duplicate cleaned `customer_id` values: 0
- Churned customers: 1,869
- Retained customers: 5,163
- Churn rate: 26.58%

Full data quality notes are in [reports/data_quality_summary.md](/Users/yun/projects/customer_churn_prediction/reports/data_quality_summary.md).

## Current Results

Iteration 2 compares one traditional model and one modern model:

- Traditional model: Logistic Regression
- Modern model: XGBoost

Models are trained on a stratified 60/20/20 split:

- Train: 4,219 rows
- Validation: 1,406 rows
- Test: 1,407 rows

Model and threshold selection use validation metrics only. The selected model is then evaluated once on the held-out test set.

### Selected Model

Validation selected Logistic Regression with a threshold of `0.54`.

Held-out test metrics:

| Metric | Score |
| --- | ---: |
| Precision | 0.527 |
| Recall | 0.807 |
| F1 | 0.638 |
| ROC-AUC | 0.849 |
| PR-AUC | 0.637 |

XGBoost produced slightly stronger validation ROC-AUC, PR-AUC, and raw validation F1, but Logistic Regression was within the pre-defined 0.005 validation F1 simplicity margin while meeting the recall floor. The simpler model is recommended because it is easier to explain and produced slightly stronger held-out test F1 for the chosen outreach objective.

Full modeling details are in [reports/modeling_summary.md](/Users/yun/projects/customer_churn_prediction/reports/modeling_summary.md).

## Business Evaluation

The model is evaluated as a retention decision-support system, not only as a classifier.

Key business outputs:

- Error analysis: [reports/error_analysis.md](/Users/yun/projects/customer_churn_prediction/reports/error_analysis.md)
- Cost-sensitive threshold analysis: [reports/business_cost_analysis.md](/Users/yun/projects/customer_churn_prediction/reports/business_cost_analysis.md)
- Retention strategy simulation: [reports/retention_strategy_simulation.md](/Users/yun/projects/customer_churn_prediction/reports/retention_strategy_simulation.md)

Under the sample cost matrix, the business-value threshold is `0.10`, which prioritizes very high churn recall when false negatives are expensive. For campaign planning, targeting the top `30%` highest-risk customers captures `69.25%` of churners in the held-out test split and produces the highest simulated net value among the tested campaign sizes.

## CLV Prioritization and Segmentation

The final business layer combines churn risk with a simple customer value proxy.

Outputs:

- CLV priority analysis: [reports/clv_priority_analysis.md](/Users/yun/projects/customer_churn_prediction/reports/clv_priority_analysis.md)
- Customer segmentation: [reports/customer_segmentation.md](/Users/yun/projects/customer_churn_prediction/reports/customer_segmentation.md)
- CLV-prioritized customers: [reports/clv_priority_customers.csv](/Users/yun/projects/customer_churn_prediction/reports/clv_priority_customers.csv)
- Segment summary: [reports/customer_segment_summary.csv](/Users/yun/projects/customer_churn_prediction/reports/customer_segment_summary.csv)

Estimated CLV is defined as `monthly_charges * 12` expected remaining months, so it should be read as a transparent prioritization proxy rather than a full finance-grade CLV model. In the top-20 outreach comparison, CLV-weighted ranking captures the same number of actual churners as risk-only ranking (`14`) while increasing total estimated CLV from `22489.80` to `24605.40`.

Customer segmentation uses median churn probability and median estimated CLV to create four action groups. The `high_value_high_risk` segment is the primary retention target, with `472` customers and a `48.73%` observed churn rate in the held-out test split.

## Model Reliability

Iteration 5 checks whether churn scores should be interpreted as exact probabilities or as relative risk scores.

Reliability outputs:

- Calibration analysis: [reports/calibration_analysis.md](/Users/yun/projects/customer_churn_prediction/reports/calibration_analysis.md)
- Calibration comparison: [reports/calibration_comparison.csv](/Users/yun/projects/customer_churn_prediction/reports/calibration_comparison.csv)
- Customer case studies: [reports/customer_case_studies.md](/Users/yun/projects/customer_churn_prediction/reports/customer_case_studies.md)

The raw selected model has stronger use as a ranking and thresholding tool than as a literal probability estimator. On the held-out test split, Platt/sigmoid calibration improves expected calibration error from `0.1596` to `0.0237`. The current API keeps the raw selected model for consistency with Iteration 2 and Iteration 4, but production probability messaging should either use calibrated probabilities or describe scores as relative churn risk.

## Key Findings

- Month-to-month contracts have much higher churn rates than one-year or two-year contracts.
- Shorter tenure is strongly associated with churn risk.
- Higher monthly charges and fiber optic internet service are associated with higher churn risk.
- False positives often look like true churners: short tenure, high monthly charges, and month-to-month contracts.
- False negatives tend to include churners with lower monthly charges or longer tenure, making them less obvious outreach targets.
- CLV-weighted ranking helps prioritize high-value accounts when retention capacity is limited.
- Business segmentation separates urgent personalized outreach from lower-cost automated campaigns.
- Raw churn scores overestimate absolute churn probability on this split; calibrated probabilities are better if the business needs literal probability language.
- SHAP explanations rank tenure, total charges, monthly charges, contract type, and internet service among the strongest model drivers.
- Local SHAP case studies show why high-, medium-, and low-risk customers receive different scores, but one-hot encoded category contributions should be read as model mechanics rather than causal statements.
- SHAP is computed on a sampled validation subset, not the held-out test split, to keep explainability aligned with the validation-time model selection workflow.
- Because this is observational customer data, model explanations should be used as decision support rather than causal proof.

## Project Structure

```text
customer_churn_prediction/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
├── models/
│   └── churn_model.joblib        # generated locally, not committed
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb
│   └── 02_modeling_explainability.ipynb
├── reports/
│   ├── data_quality_summary.md
│   ├── model_comparison.csv
│   ├── modeling_summary.md
│   ├── error_analysis.md
│   ├── business_cost_analysis.md
│   ├── retention_strategy_simulation.md
│   ├── clv_priority_analysis.md
│   ├── customer_segmentation.md
│   ├── calibration_analysis.md
│   ├── customer_case_studies.md
│   ├── threshold_analysis.csv
│   ├── tuning_results.csv
│   ├── threshold_profit_analysis.csv
│   ├── retention_strategy_simulation.csv
│   ├── clv_priority_customers.csv
│   ├── customer_segment_summary.csv
│   ├── calibration_comparison.csv
│   └── figures/
├── scripts/
│   ├── generate_iteration1_outputs.py
│   ├── generate_iteration2_outputs.py
│   ├── generate_iteration4_outputs.py
│   ├── generate_iteration5_outputs.py
│   ├── generate_iteration6_outputs.py
│   └── train_model.py
├── src/
│   └── churn_prediction/
│       ├── api.py
│       ├── data.py
│       ├── explainability.py
│       ├── features.py
│       ├── modeling.py
│       ├── reliability.py
│       └── serving.py
├── examples/
│   └── predict_request.json
└── tests/
```

## Reproduce

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

On macOS, XGBoost may also require OpenMP:

```bash
brew install libomp
```

The raw Telco CSV is committed because it is small enough for this private portfolio repo. If the project later grows to larger datasets or repeated snapshots, raw data should move to external storage and the repo should keep only retrieval instructions or small samples.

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

## Run the API Locally

Train and save the selected model artifact:

```bash
PYTHONPATH=src python3 scripts/train_model.py
```

This creates `models/churn_model.joblib`. The artifact is generated locally and intentionally ignored by git.

Start the FastAPI server:

```bash
PYTHONPATH=src python3 -m uvicorn churn_prediction.api:app --reload
```

Check service health:

```bash
curl http://127.0.0.1:8000/health
```

Run one prediction:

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

## Roadmap

### Iteration 1: Data Cleaning and EDA

Completed:

- Standardized Telco column names to snake_case
- Converted churn labels to binary target
- Converted `TotalCharges` to numeric
- Removed 11 records with blank `TotalCharges`
- Produced EDA figures and data quality summary

### Iteration 2: Modeling and Explainability

Completed:

- Built reusable feature preprocessing
- Compared Logistic Regression and XGBoost
- Tuned Logistic Regression and XGBoost hyperparameters
- Selected threshold using validation F1 with recall floor >= 0.75
- Preferred Logistic Regression when it was within 0.005 validation F1 of the best candidate
- Reported held-out test metrics
- Generated SHAP summary plot and top driver table

### Iteration 3: Serving and Portfolio Polish

Completed:

- Added reproducible model training script
- Saved the selected preprocessing and model pipeline as a local generated artifact
- Built FastAPI `/health` and `/predict` endpoints
- Added request and response schemas
- Added sample prediction payload and API usage instructions
- Kept model artifacts out of git

### Iteration 4: Business Evaluation and Retention Strategy

Completed:

- Added model error analysis by prediction outcome
- Added cost-sensitive threshold analysis with a configurable cost matrix
- Added retention campaign ROI simulation for top-risk customer segments
- Updated README business framing from model reporting to retention decision support

### Iteration 5: Model Reliability and Local Explainability

Completed:

- Compared raw, Platt-calibrated, and isotonic-calibrated probabilities
- Added calibration curve and Brier/ECE reliability report
- Documented when to treat model output as ranking score vs literal probability
- Added local SHAP case studies for representative high-, medium-, and low-risk customers

### Iteration 6: CLV Prioritization and Customer Segmentation

Completed:

- Added estimated CLV proxy and churn-risk-weighted priority score
- Compared risk-only and CLV-weighted outreach rankings
- Built high/low risk by high/low CLV customer segments
- Added final business recommendations for retention actions by segment
