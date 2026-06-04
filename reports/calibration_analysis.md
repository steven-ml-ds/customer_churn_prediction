# Calibration Analysis

Iteration 5 checks whether churn scores should be read as literal probabilities or mainly used as a ranking signal for outreach.

## Method

- Model variants: raw selected Logistic Regression, Platt/sigmoid calibration, and isotonic calibration.
- Calibration fitting: three-fold calibration on the training split only.
- Evaluation: held-out test split only.
- Metrics: Brier score and expected calibration error (ECE), where lower is better.

## Results

| model_variant | brier_score | expected_calibration_error | mean_predicted_probability | actual_churn_rate |
| --- | --- | --- | --- | --- |
| platt_sigmoid | 0.1351 | 0.0237 | 0.2768 | 0.2658 |
| isotonic | 0.1361 | 0.0265 | 0.2746 | 0.2658 |
| raw_selected_model | 0.1691 | 0.1596 | 0.4254 | 0.2658 |

## Interpretation

The best calibration variant by ECE is `platt_sigmoid` with ECE `0.0237` and Brier score `0.1351`.

The raw selected model has ECE `0.1596` and Brier score `0.1691`. Its scores are useful for ranking customers by churn risk and choosing outreach thresholds, but the calibration check should be reviewed before presenting a score such as `0.80` as an exact 80% churn probability.

For the current portfolio version, the deployed API keeps the raw selected model so Iteration 2, Iteration 4, and serving behavior remain consistent. A future production version could ship a calibrated model if probability wording becomes a business requirement.
