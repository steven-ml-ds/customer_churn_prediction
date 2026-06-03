# Customer Churn Prediction

## Project Goal

Build a portfolio-grade machine learning project that predicts customer churn risk, explains the main churn drivers, and translates model outputs into practical retention recommendations.

This project is designed to demonstrate:

- Python data cleaning and exploratory analysis
- SQL-style feature thinking
- Supervised machine learning workflow
- Model evaluation and threshold selection
- Model explainability with SHAP
- Business recommendations based on churn risk
- FastAPI model serving as a second phase

## Business Problem

Subscription businesses lose recurring revenue when customers cancel or stop using a service. The goal of this project is to identify customers with high churn risk before they leave, understand the behavioral and account-level factors behind that risk, and recommend actions that can improve retention.

This project should be framed as a business machine learning case study, not only as a generic prediction exercise. A useful model should help answer questions such as:

- Which customers are most likely to churn?
- Which customer behaviors or account attributes are associated with churn?
- What risk threshold should the business use when deciding who receives retention outreach?
- What retention actions make sense for different churn-risk segments?

## Dataset

The project uses customer churn training and testing datasets prepared as CSV files.

Current local files:

```text
data/raw/customer_churn_dataset-training-master.csv
data/raw/customer_churn_dataset-testing-master.csv
```

The dataset contains customer-level behavioral, subscription, and churn information.

### Columns

| Column | Description |
| --- | --- |
| `CustomerID` | Unique customer identifier |
| `Age` | Customer age |
| `Gender` | Customer gender |
| `Tenure` | Length of time the customer has been with the service |
| `Usage Frequency` | Frequency of product or service usage |
| `Support Calls` | Number of support calls made by the customer |
| `Payment Delay` | Customer payment delay measure |
| `Subscription Type` | Customer subscription tier |
| `Contract Length` | Contract duration category |
| `Total Spend` | Total customer spend |
| `Last Interaction` | Time since the customer's last interaction |
| `Churn` | Target variable indicating whether the customer churned |

### Dataset Size

Based on the prepared files:

- Training data: 440,833 raw rows
- Testing data: 64,374 raw rows
- Total data: 505,207 raw rows

Initial validation found one fully empty row in the training file. After removing that row during cleaning, the expected valid labeled dataset size is:

- Training data: 440,832 customer records
- Testing data: 64,374 customer records
- Total data: 505,206 customer records

### Target Distribution

Training data, excluding one fully empty row:

| Churn | Records |
| --- | ---: |
| `0` | 190,833 |
| `1` | 249,999 |

Training churn rate: 56.71%.

Testing data:

| Churn | Records |
| --- | ---: |
| `0` | 33,881 |
| `1` | 30,493 |

Testing churn rate: 47.37%.

### Target

The target variable is `Churn`.

```text
Churn = 1 means the customer churned
Churn = 0 means the customer did not churn
```

## Project Roadmap

The project will be completed in three iterations.

### Iteration 1: README, Project Skeleton, Data Cleaning, and EDA Foundation

Goal: establish the project structure, document the business framing, load the prepared data, clean it, and produce the first exploratory insights.

Main deliverables:

- Complete the project README
- Create a clean project folder structure
- Move raw CSV files into a dedicated data folder
- Load training and testing datasets
- Validate column names, data types, duplicate records, and missing values
- Clean feature names for easier Python usage
- Confirm target distribution in training and testing data
- Explore churn patterns by age, tenure, usage frequency, support calls, payment delay, subscription type, contract length, total spend, and last interaction
- Create initial visualizations for the strongest churn signals
- Summarize early business observations

Expected output:

- Clean project structure
- Data loading and cleaning notebook or script
- EDA notebook
- Initial charts saved under `reports/figures/`
- README updated with Iteration 1 findings

### Iteration 2: Modeling, Evaluation, and Explainability

Goal: train machine learning models, evaluate churn prediction performance, select a business-friendly threshold, and explain the model's key drivers.

Main deliverables:

- Build preprocessing pipelines for numeric and categorical features
- Train a baseline model
- Compare multiple model families, such as Logistic Regression, Random Forest, and Gradient Boosting
- Evaluate models with ROC-AUC, precision, recall, F1-score, confusion matrix, and precision-recall tradeoffs
- Select a churn-risk threshold based on business needs
- Use SHAP to explain global and local churn drivers
- Translate model findings into retention recommendations

Expected output:

- Reproducible modeling script or notebook
- Model comparison table
- Threshold analysis
- SHAP summary plots
- Business recommendations linked to model insights

### Iteration 3: FastAPI Serving and Final Portfolio Polish

Goal: turn the trained churn model into a small prediction service and polish the project into a portfolio-ready case study.

Main deliverables:

- Save the best preprocessing and model pipeline
- Build a FastAPI app with a `/predict` endpoint
- Define request and response schemas
- Add example API requests and responses
- Document how to run the API locally
- Add final results, visuals, and recommendations to the README
- Clean up notebooks, scripts, outputs, and project documentation

Expected output:

- Saved model artifact
- FastAPI application
- API usage examples
- Final portfolio-ready README

## Planned Repository Structure

```text
customer_churn_prediction/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── customer_churn_dataset-training-master.csv
│   │   └── customer_churn_dataset-testing-master.csv
│   └── processed/
├── docs/
│   └── superpowers/
│       └── plans/
├── models/
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb
│   └── 02_modeling_explainability.ipynb
├── reports/
│   ├── data_quality_summary.md
│   ├── model_comparison.csv
│   ├── modeling_summary.md
│   ├── threshold_analysis.csv
│   └── figures/
├── scripts/
│   ├── generate_iteration1_outputs.py
│   └── generate_iteration2_outputs.py
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       ├── data.py
│       ├── explainability.py
│       ├── features.py
│       └── modeling.py
└── tests/
    ├── test_data_utils.py
    ├── test_explainability.py
    ├── test_features.py
    └── test_modeling.py
```

## Methodology

### 1. Data Cleaning

The first step is to validate that the training and testing files are usable for modeling.

Planned checks:

- Confirm row counts and column consistency between training and testing files
- Standardize column names into Python-friendly snake case
- Check missing values
- Check duplicate `CustomerID` values
- Validate numeric ranges for age, tenure, usage frequency, support calls, payment delay, total spend, and last interaction
- Confirm categorical values for gender, subscription type, and contract length
- Confirm target values are limited to `0` and `1`

### 2. Exploratory Data Analysis

EDA will focus on identifying churn patterns that can later inform model features and business recommendations.

Key questions:

- Is churn balanced or imbalanced in the training data?
- Do customers with more support calls churn more often?
- Does payment delay increase churn risk?
- How does churn vary by subscription type?
- How does contract length affect churn?
- Do lower usage frequency or longer time since last interaction indicate churn risk?
- How does total spend relate to churn?

### 3. Feature Engineering

Initial features will use the provided customer attributes directly. Additional derived features may be added if they improve interpretability or model performance.

Possible derived features:

- Support intensity relative to tenure
- Spend per tenure period
- Engagement risk based on usage frequency and last interaction
- Payment risk segment based on payment delay
- Contract and subscription risk groups

### 4. Modeling

The modeling phase will start with simple, interpretable baselines before moving to more flexible models.

Candidate models:

- Logistic Regression
- Random Forest
- Gradient Boosting

The final model will be selected based on both predictive performance and usefulness for business decision-making.

### 5. Evaluation

Because churn prevention usually depends on finding at-risk customers early, evaluation should consider more than accuracy.

Primary metrics:

- ROC-AUC
- Recall
- Precision
- F1-score
- Confusion matrix

Threshold selection will compare the tradeoff between:

- Catching more churners
- Avoiding unnecessary retention outreach
- Creating an actionable high-risk customer segment

### 6. Explainability

SHAP will be used to explain the final model.

Explainability goals:

- Identify the strongest global churn drivers
- Explain individual high-risk predictions
- Connect model behavior back to business actions
- Avoid treating the model as a black box

## Iteration 1 Findings

Iteration 1 completed the reproducible data cleaning and first-pass EDA foundation. The cleaned training set contains 440,832 records after removing one fully empty row, and the cleaned testing set contains 64,374 records.

Reusable cleaning logic is implemented in `src/churn_prediction/data.py`, while `notebooks/01_data_cleaning_eda.ipynb` focuses on analysis and presentation. The script `scripts/generate_iteration1_outputs.py` regenerates the notebook and the portfolio figures.

### Initial Churn Signals

The strongest first-pass relationships in the training data are:

| Feature | Direction | Training Signal |
| --- | --- | ---: |
| `support_calls` | More calls, higher churn | Correlation 0.5743 |
| `total_spend` | Higher spend, lower churn | Correlation -0.4294 |
| `payment_delay` | More delay, higher churn | Correlation 0.3121 |
| `age` | Older customers, higher churn | Correlation 0.2184 |
| `last_interaction` | Longer gap, higher churn | Correlation 0.1496 |

Support calls show a particularly sharp pattern in training data: churn rises from about 30% for customers with 0-2 support calls to 94.71% at 5 support calls, and reaches 100% for 6 or more support calls.

Payment delay also becomes a strong warning sign at the high end. In training data, churn is near 46-47% for delays from 0 to 20, then reaches 100% at delays of 25 and 30.

### Train/Test Drift Note

The most important data reliability finding is the `contract_length` split difference:

| Contract Length | Training Records | Training Churn Rate | Testing Records | Testing Churn Rate |
| --- | ---: | ---: | ---: | ---: |
| Monthly | 87,104 | 100.00% | 22,130 | 51.61% |
| Annual | 177,198 | 46.08% | 21,410 | 46.22% |
| Quarterly | 176,530 | 46.03% | 20,834 | 44.05% |

Because monthly contracts behave very differently across train and test, Iteration 2 should avoid overclaiming that `contract_length` is a stable causal driver. Modeling should compare validation behavior carefully and check whether the model leans too heavily on this feature.

### EDA Figures

![Target distribution](reports/figures/target_distribution.png)

![Churn by contract length](reports/figures/churn_by_contract_length.png)

![Churn by support calls](reports/figures/churn_by_support_calls.png)

![Churn by payment delay](reports/figures/churn_by_payment_delay.png)

![Churn by total spend](reports/figures/churn_by_total_spend.png)

![Train/test drift summary](reports/figures/train_test_drift_summary.png)

## Iteration 2 Findings

Iteration 2 completed the first reproducible modeling workflow. The project now includes reusable preprocessing, model training, threshold selection, model comparison, and SHAP explainability code under `src/churn_prediction/`.

The script `scripts/generate_iteration2_outputs.py` regenerates the modeling notebook, model comparison CSV, threshold analysis CSV, modeling summary report, and modeling figures.

### Model Selection Summary

The validation-selected model was `hist_gradient_boosting` using the full feature set, including `contract_length`.

| Metric | Value |
| --- | ---: |
| Selected threshold | 0.05 |
| Validation recall | 1.000 |
| Validation F1 | 1.000 |
| Test precision | 0.488 |
| Test recall | 0.999 |
| Test F1 | 0.656 |
| Test ROC-AUC | 0.679 |
| Test PR-AUC | 0.562 |

This result confirms the concern found in Iteration 1: validation performance is extremely strong, but the test set shows much weaker precision and broad overprediction.

### Contract Length Stability Conclusion

The full-feature model overpredicted churn for contract groups in the test set:

| Contract Length | Actual Churn Rate | Predicted Churn Rate |
| --- | ---: | ---: |
| Annual | 46.22% | 95.44% |
| Monthly | 51.61% | 100.00% |
| Quarterly | 44.05% | 95.19% |

Because the full-feature model overpredicted monthly-contract churn by more than 20 percentage points, the portfolio narrative recommends the `hist_gradient_boosting` model **without `contract_length`** as the more business-safe version.

Recommended no-contract model metrics:

| Metric | Value |
| --- | ---: |
| Selected threshold | 0.30 |
| Validation recall | 0.979 |
| Validation F1 | 0.989 |
| Test precision | 0.495 |
| Test recall | 0.999 |
| Test F1 | 0.662 |

This remains a recall-heavy threshold. It catches nearly all churners, but creates many false positives, so Iteration 3 should expose the threshold as a business-tunable setting in the API.

### SHAP Drivers

Top global SHAP drivers for the validation-selected model were:

| Feature | Mean Absolute SHAP |
| --- | ---: |
| `support_calls` | 2.6436 |
| `age` | 1.8964 |
| `total_spend` | 1.7964 |
| `contract_length_Monthly` | 1.2730 |
| `payment_delay` | 1.2354 |
| `last_interaction` | 1.0593 |

Because `contract_length_Monthly` is affected by train/test drift, it should be treated as an unstable model signal, not as a causal churn explanation.

### Modeling Figures

![Model comparison](reports/figures/model_comparison.png)

![Threshold recall and F1](reports/figures/threshold_recall_f1.png)

![Confusion matrix](reports/figures/confusion_matrix.png)

![Precision recall curve](reports/figures/precision_recall_curve.png)

![Contract length stability](reports/figures/contract_length_stability.png)

![SHAP summary](reports/figures/shap_summary.png)

## Retention Recommendation Framework

Model outputs should be translated into customer retention actions.

Example recommendation logic:

| Churn Signal | Possible Retention Action |
| --- | --- |
| High support calls | Proactive customer success outreach |
| High payment delay | Billing support or flexible payment reminder |
| Low usage frequency | Product education or re-engagement campaign |
| Short contract length | Renewal incentive or longer-term plan offer |
| Long time since last interaction | Win-back message or personalized check-in |

The final project should connect recommendations to observed data patterns and model explanations.

## FastAPI Phase

After the core machine learning workflow is complete, the project will add a lightweight API for serving churn predictions.

Planned endpoint:

```text
POST /predict
```

Example input:

```json
{
  "age": 41,
  "gender": "Female",
  "tenure": 28,
  "usage_frequency": 28,
  "support_calls": 7,
  "payment_delay": 13,
  "subscription_type": "Standard",
  "contract_length": "Monthly",
  "total_spend": 584,
  "last_interaction": 20
}
```

Example output:

```json
{
  "churn_prediction": 0,
  "churn_probability": 0.37,
  "risk_segment": "medium"
}
```

## Current Status

Current iteration: Iteration 2.

Completed:

- Project direction selected
- Three-iteration roadmap defined
- Training and testing CSV files prepared
- README converted from the initial draft into a project plan
- Project folder structure created
- Raw CSV files moved into `data/raw/`
- Data loading and validation utilities created under `src/churn_prediction/`
- Unit tests added for data utility behavior
- Initial validation identified one fully empty row in the training data
- Initial data quality summary created at `reports/data_quality_summary.md`
- Reproducible cleaning pipeline added with `clean_churn_dataset()` and `load_clean_data()`
- EDA notebook completed at `notebooks/01_data_cleaning_eda.ipynb`
- Iteration 1 figures generated under `reports/figures/`
- Train/test drift documented for the monthly contract pattern
- Reusable modeling, feature, and explainability utilities added
- Modeling notebook completed at `notebooks/02_modeling_explainability.ipynb`
- Candidate models compared with and without `contract_length`
- Recall/F1 threshold selection implemented
- SHAP summary plot generated
- Business-safe recommendation documented for the no-contract model variant

Next steps:

- Start Iteration 3 FastAPI model serving
- Save the selected pipeline artifact
- Add `/predict` request and response schemas
- Make churn threshold configurable for business tradeoffs
- Polish final portfolio narrative

## Success Criteria

This project will be considered complete when it includes:

- A clear business problem and project narrative
- Reproducible data cleaning and EDA workflow
- Meaningful churn insights supported by visuals
- Trained and evaluated churn prediction models
- Threshold selection tied to business tradeoffs
- SHAP-based model explanations
- Retention recommendations linked to model findings
- A working FastAPI prediction endpoint
- A polished README suitable for a portfolio project
