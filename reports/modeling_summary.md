# Modeling Summary

## Dataset Split

- Clean dataset rows: `7,032`
- Train / validation / test rows: `4,219` / `1,406` / `1,407`
- Split strategy: stratified 60/20/20 split from the cleaned Telco dataset.

## Selected Model

- Validation-selected model: `logistic_regression`.
- Selected threshold: `0.55`.
- Validation precision/recall/F1: `0.533` / `0.773` / `0.631`.
- Test precision/recall/F1: `0.530` / `0.794` / `0.636`.
- Test ROC-AUC / PR-AUC: `0.849` / `0.637`.

## Model Comparison

| model_name | validation_roc_auc | validation_pr_auc | validation_precision_0_50 | validation_recall_0_50 | validation_f1_0_50 | selected_threshold | selected_validation_precision | selected_validation_recall | selected_validation_f1 | meets_recall_floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.8343 | 0.6246 | 0.5000 | 0.7995 | 0.6152 | 0.5500 | 0.5332 | 0.7727 | 0.6310 | True |
| xgboost | 0.8377 | 0.6395 | 0.6439 | 0.4786 | 0.5491 | 0.3000 | 0.5299 | 0.7594 | 0.6242 | True |

## Threshold Analysis for Selected Model

| threshold | precision | recall | f1 | model_name |
| --- | --- | --- | --- | --- |
| 0.0500 | 0.3112 | 0.9920 | 0.4738 | logistic_regression |
| 0.1000 | 0.3414 | 0.9813 | 0.5066 | logistic_regression |
| 0.1500 | 0.3588 | 0.9652 | 0.5232 | logistic_regression |
| 0.2000 | 0.3790 | 0.9545 | 0.5426 | logistic_regression |
| 0.2500 | 0.3957 | 0.9385 | 0.5567 | logistic_regression |
| 0.3000 | 0.4159 | 0.9251 | 0.5738 | logistic_regression |
| 0.3500 | 0.4326 | 0.9091 | 0.5862 | logistic_regression |
| 0.4000 | 0.4488 | 0.8556 | 0.5888 | logistic_regression |
| 0.4500 | 0.4727 | 0.8342 | 0.6035 | logistic_regression |
| 0.5000 | 0.5000 | 0.7995 | 0.6152 | logistic_regression |
| 0.5500 | 0.5332 | 0.7727 | 0.6310 | logistic_regression |
| 0.6000 | 0.5510 | 0.7219 | 0.6250 | logistic_regression |
| 0.6500 | 0.5812 | 0.6604 | 0.6183 | logistic_regression |
| 0.7000 | 0.5929 | 0.5802 | 0.5865 | logistic_regression |
| 0.7500 | 0.6441 | 0.5080 | 0.5680 | logistic_regression |
| 0.8000 | 0.6901 | 0.3930 | 0.5009 | logistic_regression |
| 0.8500 | 0.7339 | 0.2139 | 0.3313 | logistic_regression |
| 0.9000 | 0.8000 | 0.0535 | 0.1003 | logistic_regression |
| 0.9500 | 0.0000 | 0.0000 | 0.0000 | logistic_regression |

## Contract Sanity Check

| contract | records | actual_churn_rate | predicted_churn_rate |
| --- | --- | --- | --- |
| Month-to-month | 798 | 0.4223 | 0.6842 |
| One year | 291 | 0.1100 | 0.0481 |
| Two year | 318 | 0.0157 | 0.0000 |

## Top SHAP Drivers

| feature | mean_abs_shap |
| --- | --- |
| tenure | 1.0974 |
| total_charges | 0.5099 |
| monthly_charges | 0.3932 |
| contract_Month-to-month | 0.3329 |
| internet_service_Fiber optic | 0.2947 |
| contract_Two year | 0.2720 |
| internet_service_DSL | 0.2643 |
| paperless_billing_No | 0.1190 |
| streaming_tv_Yes | 0.1106 |
| multiple_lines_No | 0.1071 |
| tech_support_No | 0.1060 |
| streaming_movies_Yes | 0.1011 |

## Notes

- Logistic Regression is the traditional benchmark; XGBoost is the modern nonlinear model.
- Model and threshold selection use validation results only.
- The held-out test set is used after selection to estimate final generalization performance.
- SHAP is computed on a sampled validation subset, not the held-out test split, so explainability stays aligned with the validation-time model selection workflow.
- SHAP values explain model behavior; they should not be presented as causal effects.
