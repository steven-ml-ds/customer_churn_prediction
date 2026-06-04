# Error Analysis

## Outcome Counts

| prediction_outcome | records |
| --- | --- |
| true_negative | 762 |
| true_positive | 302 |
| false_positive | 271 |
| false_negative | 72 |

## False Positive Characteristics

- False positives are customers predicted as high churn risk who did not churn.
- Median tenure: `15.0` months.
- Median monthly charges: `82.75`.
- These customers often resemble true churners because of month-to-month contracts or higher monthly charges, but they remained customers.

## False Negative Characteristics

- False negatives are churned customers the model did not flag.
- Median tenure: `22.5` months.
- Median monthly charges: `53.77`.
- These are the most expensive misses for a retention workflow because no outreach would be triggered.

## Contract Mix by Outcome

| prediction_outcome | contract | records | share |
| --- | --- | --- | --- |
| false_negative | Month-to-month | 40 | 0.5556 |
| false_negative | One year | 27 | 0.3750 |
| false_negative | Two year | 5 | 0.0694 |
| false_positive | Month-to-month | 260 | 0.9594 |
| false_positive | One year | 11 | 0.0406 |
| true_negative | Two year | 313 | 0.4108 |
| true_negative | One year | 248 | 0.3255 |
| true_negative | Month-to-month | 201 | 0.2638 |
| true_positive | Month-to-month | 297 | 0.9834 |
| true_positive | One year | 5 | 0.0166 |

## Internet Service Mix by Outcome

| prediction_outcome | internet_service | records | share |
| --- | --- | --- | --- |
| false_negative | No | 30 | 0.4167 |
| false_negative | DSL | 25 | 0.3472 |
| false_negative | Fiber optic | 17 | 0.2361 |
| false_positive | Fiber optic | 196 | 0.7232 |
| false_positive | DSL | 75 | 0.2768 |
| true_negative | DSL | 312 | 0.4094 |
| true_negative | No | 281 | 0.3688 |
| true_negative | Fiber optic | 169 | 0.2218 |
| true_positive | Fiber optic | 242 | 0.8013 |
| true_positive | DSL | 59 | 0.1954 |
| true_positive | No | 1 | 0.0033 |

## Tenure Summary by Outcome

| prediction_outcome | records | mean | median | p25 | p75 |
| --- | --- | --- | --- | --- | --- |
| false_negative | 72 | 26.2917 | 22.5000 | 2.0000 | 49.2500 |
| false_positive | 271 | 20.6900 | 15.0000 | 5.5000 | 32.0000 |
| true_negative | 762 | 43.8294 | 48.0000 | 24.0000 | 65.0000 |
| true_positive | 302 | 13.4669 | 7.0000 | 2.0000 | 20.0000 |

## Monthly Charges Summary by Outcome

| prediction_outcome | records | mean | median | p25 | p75 |
| --- | --- | --- | --- | --- | --- |
| false_negative | 72 | 52.4847 | 53.7750 | 20.0875 | 80.4750 |
| false_positive | 271 | 78.3321 | 82.7500 | 67.6750 | 94.1500 |
| true_negative | 762 | 55.8424 | 55.3750 | 20.4500 | 82.9250 |
| true_positive | 302 | 77.4184 | 79.8750 | 69.8250 | 91.1500 |

## Figures

- `reports/figures/error_analysis_tenure.png`
- `reports/figures/error_analysis_monthly_charges.png`
- `reports/figures/error_analysis_contract.png`
