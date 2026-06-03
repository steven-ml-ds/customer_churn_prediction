# Modeling Summary

## Dataset Split

- Clean dataset rows: `7,032`
- Train / validation / test rows: `4,219` / `1,406` / `1,407`
- Split strategy: stratified 60/20/20 split from the cleaned Telco dataset.

## Selected Model

- Validation-selected candidate: `logistic_regression__c_1_0__balanced`.
- Model family: `logistic_regression`.
- Selected threshold: `0.54`.
- Validation precision/recall/F1: `0.529` / `0.786` / `0.632`.
- Test precision/recall/F1: `0.527` / `0.807` / `0.638`.
- Test ROC-AUC / PR-AUC: `0.849` / `0.637`.

## Model Comparison

| model_name | candidate_name | validation_roc_auc | validation_pr_auc | validation_precision_0_50 | validation_recall_0_50 | validation_f1_0_50 | selected_threshold | selected_validation_precision | selected_validation_recall | selected_validation_f1 | meets_recall_floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | xgboost__depth_2__lr_0_03__estimators_300__spw_2_76 | 0.8391 | 0.6501 | 0.5108 | 0.8235 | 0.6305 | 0.5100 | 0.5205 | 0.8155 | 0.6354 | True |
| logistic_regression | logistic_regression__c_1_0__balanced | 0.8343 | 0.6246 | 0.5000 | 0.7995 | 0.6152 | 0.5400 | 0.5288 | 0.7861 | 0.6323 | True |

## Tuning Summary

- Tuned candidates evaluated: `20`.
- Recall floor: `0.75`.
- Candidate selection first filters to candidates whose selected validation recall meets the recall floor.
- If Logistic Regression is within 0.005 validation F1 of the best candidate, the simpler model is preferred for interpretability and stability.

## Threshold Analysis Near Selected Threshold

| threshold | precision | recall | f1 | candidate_name | model_name |
| --- | --- | --- | --- | --- | --- |
| 0.5000 | 0.5000 | 0.7995 | 0.6152 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5100 | 0.5103 | 0.7941 | 0.6213 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5200 | 0.5149 | 0.7861 | 0.6222 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5300 | 0.5194 | 0.7861 | 0.6255 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5400 | 0.5288 | 0.7861 | 0.6323 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5500 | 0.5332 | 0.7727 | 0.6310 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5600 | 0.5370 | 0.7567 | 0.6282 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5700 | 0.5373 | 0.7513 | 0.6265 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5800 | 0.5439 | 0.7460 | 0.6291 | logistic_regression__c_1_0__balanced | logistic_regression |
| 0.5900 | 0.5437 | 0.7326 | 0.6241 | logistic_regression__c_1_0__balanced | logistic_regression |

## Contract Sanity Check

| contract | records | actual_churn_rate | predicted_churn_rate |
| --- | --- | --- | --- |
| Month-to-month | 798 | 0.4223 | 0.6980 |
| One year | 291 | 0.1100 | 0.0550 |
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
