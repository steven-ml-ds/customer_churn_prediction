# Data Quality Summary

## Dataset

- Source file: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Raw rows / columns: `7,043` / `21`
- Clean rows / columns: `7,032` / `21`
- Rows removed during cleaning: `11`
- Blank `TotalCharges` values removed: `11`
- Duplicate cleaned `customer_id` values: `0`

## Target Distribution

| label | churn | records | share |
| --- | --- | --- | --- |
| Retained | 0 | 5163 | 73.42 |
| Churned | 1 | 1869 | 26.58 |

## Cleaning Rules

- Standardize source column names to snake_case.
- Map `Churn`: `Yes` to `1`, `No` to `0`.
- Convert `TotalCharges` to numeric and remove rows where it is blank.
- Keep `customer_id` as an identifier only; it is excluded from modeling features.
