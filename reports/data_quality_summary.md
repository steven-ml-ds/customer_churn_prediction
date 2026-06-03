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

| Churn | Records |
| --- | ---: |
| `0` | 190,833 |
| `1` | 249,999 |

Testing data:

| Churn | Records |
| --- | ---: |
| `0` | 33,881 |
| `1` | 30,493 |

## Cleaning Action

The first data cleaning step should remove the fully empty training row before feature analysis or modeling.
