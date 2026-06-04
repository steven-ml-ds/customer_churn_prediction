# Customer Segmentation

Customers are segmented using median churn probability and median estimated CLV on the held-out test split.

## Segment Summary

| segment | customers | churners | churn_rate | avg_churn_probability | avg_estimated_clv | total_estimated_clv | avg_priority_score | recommended_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high_value_high_risk | 472 | 230 | 0.4873 | 0.7321 | 1070.7025 | 505371.6000 | 779.3805 | Personalized retention outreach |
| high_value_low_risk | 233 | 12 | 0.0515 | 0.1720 | 1102.9931 | 256997.4000 | 194.7381 | Maintain relationship and monitor |
| low_value_high_risk | 232 | 95 | 0.4095 | 0.6356 | 575.7543 | 133575.0000 | 375.3719 | Low-cost automated campaign |
| low_value_low_risk | 470 | 37 | 0.0787 | 0.1392 | 415.5868 | 195325.8000 | 57.9597 | No immediate intervention |

## Interpretation

- `high_value_high_risk` is the priority retention segment.
- `high_value_low_risk` customers are valuable but do not need urgent churn intervention.
- `low_value_high_risk` customers may still merit outreach, but low-cost channels are more appropriate.
- `low_value_low_risk` customers should not consume scarce retention budget first.

## Figure

- `reports/figures/customer_segments.png`
