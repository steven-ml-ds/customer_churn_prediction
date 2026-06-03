# Modeling Summary

## Selected Model

- Validation-selected model: `hist_gradient_boosting` using `with_contract_length`.
- Selected threshold: `0.05`.
- Validation recall/F1 at selected threshold: `1.000` / `1.000`.
- Test precision/recall/F1: `0.488` / `0.999` / `0.656`.
- Test ROC-AUC / PR-AUC: `0.679` / `0.562`.

## Business-Safe Recommendation

- Recommended model for the portfolio narrative: `hist_gradient_boosting` using `without_contract_length`.
- Reason: No-contract feature set is recommended because full feature set overpredicted monthly-contract churn by more than 20 percentage points.

## Top Model Comparison

| feature_set | model_name | validation_roc_auc | validation_pr_auc | validation_precision_0_50 | validation_recall_0_50 | validation_f1_0_50 | selected_threshold | selected_validation_precision | selected_validation_recall | selected_validation_f1 | meets_recall_floor | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 | test_true_negatives | test_false_positives | test_false_negatives | test_true_positives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| with_contract_length | hist_gradient_boosting | 1.0000 | 1.0000 | 0.9997 | 0.9998 | 0.9998 | 0.0500 | 0.9997 | 1.0000 | 0.9998 | True | 0.6794 | 0.5622 | 0.4881 | 0.9988 | 0.6557 | 1942 | 31939 | 38 | 30455 |
| with_contract_length | random_forest | 1.0000 | 1.0000 | 0.9998 | 0.9913 | 0.9955 | 0.3500 | 0.9986 | 0.9981 | 0.9983 | True | 0.6547 | 0.5707 | 0.4888 | 0.9986 | 0.6563 | 2035 | 31846 | 42 | 30451 |
| without_contract_length | hist_gradient_boosting | 0.9895 | 0.9946 | 0.9997 | 0.9788 | 0.9891 | 0.3000 | 0.9997 | 0.9788 | 0.9891 | True | 0.6616 | 0.5726 | 0.4954 | 0.9988 | 0.6623 | 2863 | 31018 | 38 | 30455 |
| without_contract_length | random_forest | 0.9895 | 0.9946 | 0.9999 | 0.9767 | 0.9882 | 0.4000 | 0.9997 | 0.9778 | 0.9886 | True | 0.6654 | 0.5791 | 0.4957 | 0.9986 | 0.6625 | 2905 | 30976 | 44 | 30449 |
| with_contract_length | logistic_regression | 0.9594 | 0.9742 | 0.9397 | 0.8712 | 0.9042 | 0.4500 | 0.9283 | 0.8832 | 0.9052 | True | 0.6895 | 0.6395 | 0.5263 | 0.9899 | 0.6872 | 6707 | 27174 | 307 | 30186 |
| without_contract_length | logistic_regression | 0.9283 | 0.9537 | 0.9021 | 0.8300 | 0.8646 | 0.4000 | 0.8675 | 0.8669 | 0.8672 | True | 0.7744 | 0.7286 | 0.5304 | 0.9852 | 0.6896 | 7287 | 26594 | 451 | 30042 |
| with_contract_length | dummy_prior | 0.5000 | 0.5671 | 0.5671 | 1.0000 | 0.7238 | 0.0500 | 0.5671 | 1.0000 | 0.7238 | True | 0.5000 | 0.4737 | 0.4737 | 1.0000 | 0.6429 | 0 | 33881 | 0 | 30493 |
| without_contract_length | dummy_prior | 0.5000 | 0.5671 | 0.5671 | 1.0000 | 0.7238 | 0.0500 | 0.5671 | 1.0000 | 0.7238 | True | 0.5000 | 0.4737 | 0.4737 | 1.0000 | 0.6429 | 0 | 33881 | 0 | 30493 |

## Threshold Analysis for Selected Model

| threshold | precision | recall | f1 | feature_set | model_name |
| --- | --- | --- | --- | --- | --- |
| 0.0500 | 0.9997 | 1.0000 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.1000 | 0.9997 | 1.0000 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.1500 | 0.9997 | 1.0000 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.2000 | 0.9997 | 1.0000 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.2500 | 0.9997 | 1.0000 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.3000 | 0.9997 | 0.9999 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.3500 | 0.9997 | 0.9999 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.4000 | 0.9997 | 0.9999 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.4500 | 0.9997 | 0.9998 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.5000 | 0.9997 | 0.9998 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.5500 | 0.9998 | 0.9997 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.6000 | 0.9998 | 0.9997 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.6500 | 0.9999 | 0.9997 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.7000 | 0.9999 | 0.9997 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.7500 | 0.9999 | 0.9997 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.8000 | 0.9999 | 0.9996 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.8500 | 1.0000 | 0.9996 | 0.9998 | with_contract_length | hist_gradient_boosting |
| 0.9000 | 1.0000 | 0.9995 | 0.9997 | with_contract_length | hist_gradient_boosting |
| 0.9500 | 1.0000 | 0.9993 | 0.9996 | with_contract_length | hist_gradient_boosting |

## Contract Length Stability

| contract_length | records | actual_churn_rate | predicted_churn_rate |
| --- | --- | --- | --- |
| Annual | 21410 | 0.4622 | 0.9544 |
| Monthly | 22130 | 0.5161 | 1.0000 |
| Quarterly | 20834 | 0.4405 | 0.9519 |

## Top SHAP Drivers

| feature | mean_abs_shap |
| --- | --- |
| support_calls | 2.6436 |
| age | 1.8964 |
| total_spend | 1.7964 |
| contract_length_Monthly | 1.2730 |
| payment_delay | 1.2354 |
| last_interaction | 1.0593 |
| gender_Female | 0.7828 |
| tenure | 0.4584 |
| usage_frequency | 0.3502 |
| gender_Male | 0.2710 |
| subscription_type_Basic | 0.1571 |
| contract_length_Annual | 0.0033 |
