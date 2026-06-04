# Business Cost Analysis

## Cost Matrix

| Outcome | Value |
| --- | ---: |
| True Positive | +200 |
| False Positive | -10 |
| False Negative | -300 |
| True Negative | 0 |

## Recommendation

- Best business-value threshold: `0.10`.
- Net value at best threshold: `65730`.
- Existing F1-selected threshold: `0.54`.
- Net value at F1-selected threshold: `36090`.
- This analysis makes the threshold choice explicit in business terms instead of relying only on model metrics.

## Top Thresholds by Net Value

| threshold | true_positives | false_positives | false_negatives | true_negatives | precision | recall | f1 | expected_profit | expected_cost | net_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 370 | 707 | 4 | 326 | 0.3435 | 0.9893 | 0.5100 | 74000.0000 | 8270.0000 | 65730.0000 |
| 0.0700 | 371 | 766 | 3 | 267 | 0.3263 | 0.9920 | 0.4911 | 74200.0000 | 8560.0000 | 65640.0000 |
| 0.0900 | 370 | 725 | 4 | 308 | 0.3379 | 0.9893 | 0.5037 | 74000.0000 | 8450.0000 | 65550.0000 |
| 0.1100 | 369 | 688 | 5 | 345 | 0.3491 | 0.9866 | 0.5157 | 73800.0000 | 8380.0000 | 65420.0000 |
| 0.0600 | 371 | 793 | 3 | 240 | 0.3187 | 0.9920 | 0.4824 | 74200.0000 | 8830.0000 | 65370.0000 |
| 0.0800 | 370 | 749 | 4 | 284 | 0.3307 | 0.9893 | 0.4956 | 74000.0000 | 8690.0000 | 65310.0000 |
| 0.0500 | 371 | 820 | 3 | 213 | 0.3115 | 0.9920 | 0.4741 | 74200.0000 | 9100.0000 | 65100.0000 |
| 0.0200 | 373 | 940 | 1 | 93 | 0.2841 | 0.9973 | 0.4422 | 74600.0000 | 9700.0000 | 64900.0000 |
| 0.0100 | 374 | 997 | 0 | 36 | 0.2728 | 1.0000 | 0.4287 | 74800.0000 | 9970.0000 | 64830.0000 |
| 0.0400 | 371 | 857 | 3 | 176 | 0.3021 | 0.9920 | 0.4632 | 74200.0000 | 9470.0000 | 64730.0000 |
