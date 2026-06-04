# CLV Priority Analysis

## Method

- Estimated CLV proxy: `monthly_charges * 12` expected remaining months.
- CLV priority score: `churn_probability * estimated_clv`.
- This is not a full finance-grade lifetime value model; it is a transparent prioritization proxy from fields available in the Telco dataset.

## Strategy Comparison

| strategy | top_customers | actual_churners | avg_churn_probability | total_estimated_clv | total_priority_score |
| --- | --- | --- | --- | --- | --- |
| risk_only | 20 | 14 | 0.9116 | 22489.8000 | 20506.3962 |
| clv_weighted | 20 | 14 | 0.8834 | 24605.4000 | 21702.9960 |

## Recommendation

- The strongest top-20 strategy by total priority score is `clv_weighted`.
- Use CLV-weighted ranking when retention resources are limited and high-value accounts should be prioritized.
- Use risk-only ranking when the goal is maximum churn capture regardless of customer value.

## Top CLV-weighted Customers

| customer_id | churn_probability | estimated_clv | clv_priority_score | risk_rank | clv_priority_rank | priority_tier | churn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6496-SLWHQ | 0.9186 | 1260.0000 | 1157.4587 | 4 | 1 | top_20 | 1 |
| 4587-VVTOX | 0.8965 | 1263.6000 | 1132.8703 | 25 | 2 | top_20 | 1 |
| 2027-FECZV | 0.8837 | 1280.4000 | 1131.5471 | 41 | 3 | top_20 | 1 |
| 6023-YEBUP | 0.9209 | 1211.4000 | 1115.6270 | 2 | 4 | top_20 | 1 |
| 5956-YHHRX | 0.8869 | 1252.2000 | 1110.5661 | 36 | 5 | top_20 | 0 |
| 9681-OXGVC | 0.9165 | 1206.0000 | 1105.3345 | 5 | 6 | top_20 | 1 |
| 6892-XPFPU | 0.8771 | 1251.0000 | 1097.2546 | 58 | 7 | top_20 | 1 |
| 5995-SNNEW | 0.8749 | 1253.4000 | 1096.6050 | 64 | 8 | top_20 | 0 |
| 4078-SAYYN | 0.9051 | 1209.0000 | 1094.2908 | 17 | 9 | top_20 | 1 |
| 0365-BZUWY | 0.8793 | 1230.6000 | 1082.0687 | 50 | 10 | top_20 | 0 |

## Figure

- `reports/figures/clv_priority_comparison.png`
