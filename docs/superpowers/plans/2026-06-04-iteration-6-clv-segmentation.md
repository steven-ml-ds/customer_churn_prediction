# Iteration 6 Plan: CLV Prioritization and Customer Segmentation

## Summary

Finish the churn portfolio project with a business-facing layer that combines churn risk with customer value. This iteration adds a transparent CLV proxy, CLV-weighted retention prioritization, customer segmentation, saved reports, figures, and README updates.

## Milestones

1. Add reusable business helpers for estimated CLV, churn-risk-weighted priority score, priority ranks, and high/low risk by high/low value segments.
2. Generate portfolio outputs:
   - `reports/clv_priority_analysis.md`
   - `reports/customer_segmentation.md`
   - `reports/clv_priority_customers.csv`
   - `reports/customer_segment_summary.csv`
   - `reports/figures/clv_priority_comparison.png`
   - `reports/figures/customer_segments.png`
3. Update README with the final project story, CLV prioritization result, customer segmentation result, reproduction command, and Iteration 6 roadmap entry.

## Assumptions

- Estimated CLV is a transparent proxy: `monthly_charges * 12`, not a full financial CLV model.
- CLV priority score is `churn_probability * estimated_clv`.
- Segments are built from median churn probability and median estimated CLV on the held-out test split.
- No model artifacts are committed.
