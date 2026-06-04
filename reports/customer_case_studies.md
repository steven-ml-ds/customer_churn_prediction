# Customer Case Studies

These cases explain individual predictions from the selected model on the held-out test split. SHAP values describe model contributions, not causal effects.

## High Risk

- Customer ID: `5178-LMXOP`
- Predicted churn probability: `0.935`
- Decision threshold: `0.54`
- Predicted churn: `1`
- Actual churn: `1`
- Contract: `Month-to-month`
- Tenure: `1` months
- Monthly charges: `$95.10`
- Total charges: `$95.10`

Top risk drivers:

- `tenure`: 1.659
- `contract_Month-to-month`: 0.330
- `internet_service_Fiber optic`: 0.319
- `contract_Two year`: 0.181
- `internet_service_DSL`: 0.160

Top protective factors:

- `total_charges`: -0.617
- `monthly_charges`: -0.460
- `gender_Male`: -0.045
- `partner_Yes`: -0.040
- `device_protection_Yes`: -0.025

Figure: [reports/figures/local_shap_high_risk.png](/Users/yun/projects/customer_churn_prediction/reports/figures/local_shap_high_risk.png)

## Medium Risk

- Customer ID: `4612-THJBS`
- Predicted churn probability: `0.500`
- Decision threshold: `0.54`
- Predicted churn: `0`
- Actual churn: `1`
- Contract: `One year`
- Tenure: `56` months
- Monthly charges: `$104.75`
- Total charges: `$5510.65`

Top risk drivers:

- `total_charges`: 0.857
- `internet_service_Fiber optic`: 0.319
- `contract_Two year`: 0.181
- `internet_service_DSL`: 0.160
- `streaming_tv_Yes`: 0.153

Top protective factors:

- `tenure`: -1.130
- `monthly_charges`: -0.613
- `contract_Month-to-month`: -0.343
- `payment_method_Bank transfer (automatic)`: -0.158
- `payment_method_Electronic check`: -0.086

Figure: [reports/figures/local_shap_medium_risk.png](/Users/yun/projects/customer_churn_prediction/reports/figures/local_shap_medium_risk.png)

## Low Risk

- Customer ID: `0794-YVSGE`
- Predicted churn probability: `0.004`
- Decision threshold: `0.54`
- Predicted churn: `0`
- Actual churn: `0`
- Contract: `Two year`
- Tenure: `72` months
- Monthly charges: `$20.30`
- Total charges: `$1401.15`

Top risk drivers:

- `monthly_charges`: 0.724
- `internet_service_DSL`: 0.160
- `streaming_tv_No`: 0.076
- `streaming_movies_No`: 0.056
- `gender_Female`: 0.053

Top protective factors:

- `tenure`: -1.941
- `contract_Two year`: -0.607
- `contract_Month-to-month`: -0.343
- `internet_service_Fiber optic`: -0.283
- `total_charges`: -0.261

Figure: [reports/figures/local_shap_low_risk.png](/Users/yun/projects/customer_churn_prediction/reports/figures/local_shap_low_risk.png)
