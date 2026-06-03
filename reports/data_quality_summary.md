# Data Quality Summary

## Source Files

| Split | Path | Raw Rows | Columns |
| --- | --- | ---: | ---: |
| Training | `data/raw/customer_churn_dataset-training-master.csv` | 440,833 | 12 |
| Testing | `data/raw/customer_churn_dataset-testing-master.csv` | 64,374 | 12 |

## Initial Validation Findings

- Training and testing files have the same 12 source columns.
- Training data contains one fully empty row.
- Testing data has no missing values in the initial validation pass.
- No duplicate `CustomerID` values were found in either split after column standardization.
- Target values are limited to `0` and `1`, excluding the fully empty training row.

## Target Distribution

Training data, excluding the fully empty row:

| Split | Churn | Records | Churn Rate |
| --- | --- | ---: | ---: |
| Training | `0` | 190,833 | 43.29% |
| Training | `1` | 249,999 | 56.71% |

Testing data:

| Split | Churn | Records | Churn Rate |
| --- | --- | ---: | ---: |
| Testing | `0` | 33,881 | 52.63% |
| Testing | `1` | 30,493 | 47.37% |

## Cleaning Action

The reusable cleaning pipeline now:

- Standardizes source column names to snake case.
- Removes fully empty rows.
- Enforces the expected 12-column order.
- Converts `customer_id` and `churn` to integer dtype.
- Rejects churn values outside `0` and `1`.
- Keeps `customer_id` as an identifier, not a model feature.

Cleaned row counts:

| Split | Clean Rows | Columns |
| --- | ---: | ---: |
| Training | 440,832 | 12 |
| Testing | 64,374 | 12 |

## Numeric Range Check

Training data after cleaning:

| Feature | Min | Mean | Max |
| --- | ---: | ---: | ---: |
| `age` | 18 | 39.37 | 65 |
| `tenure` | 1 | 31.26 | 60 |
| `usage_frequency` | 1 | 15.81 | 30 |
| `support_calls` | 0 | 3.60 | 10 |
| `payment_delay` | 0 | 12.97 | 30 |
| `total_spend` | 100 | 631.62 | 1,000 |
| `last_interaction` | 1 | 14.48 | 30 |

## Train/Test Drift Observation

The most important Iteration 1 data reliability issue is the `contract_length` pattern:

| Contract Length | Training Records | Training Churn Rate | Testing Records | Testing Churn Rate |
| --- | ---: | ---: | ---: | ---: |
| Monthly | 87,104 | 100.00% | 22,130 | 51.61% |
| Annual | 177,198 | 46.08% | 21,410 | 46.22% |
| Quarterly | 176,530 | 46.03% | 20,834 | 44.05% |

This suggests possible train/test drift or a data-generation artifact. Iteration 2 modeling should monitor whether `contract_length` dominates model behavior and whether validation metrics remain stable when this feature is included.
