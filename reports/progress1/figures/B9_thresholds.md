# B9b: dedup thresholds

Leak = share of val/test posts with a train post at cosine >= threshold (these are removed). Label mismatch = share of pairs >= threshold with different labels.

| threshold | pairs | label_mismatch | val_leak | test_leak | val_kept | test_kept | clusters_gt1 | posts_in_clusters_gt1 | largest_cluster |
|---|---|---|---|---|---|---|---|---|---|
| >= 0.7 | 7960 | 0.351 | 0.17 | 0.176 | 1000 | 1988 | 794 | 2499 | 157 |
| >= 0.8 | 5142 | 0.368 | 0.116 | 0.121 | 1065 | 2121 | 575 | 1696 | 97 |
| >= 0.9 | 1487 | 0.356 | 0.048 | 0.047 | 1147 | 2298 | 247 | 682 | 75 |
| >= 0.95 | 385 | 0.377 | 0.019 | 0.019 | 1182 | 2365 | 98 | 276 | 34 |

Label distribution of removed val/test posts (current threshold) vs all val/test:

| label | removed | all val+test |
|---|---|---|
| clean | 0.307 | 0.424 |
| seeding | 0.281 | 0.249 |
| warning | 0.412 | 0.327 |

Macro F1 before/after dedup: see B9_dedup_f1.md and B9_dedup_thresholds.md.
