# B9: baseline Macro F1 before and after dedup (train v2 -> original val)

Hypothesis (registry, written before running): Macro F1 của baseline B8 trên val sau khử trùng (1.000 tin) sẽ thấp hơn trên val gốc trước khử trùng (1.205 tin), tức điểm trước khử trùng bị thổi phồng vì 205 tin val có tin gần trùng trong train

Model: TF-IDF syllable 1-2gram + LR class_weight=balanced (text), fit once on train (v2); one prediction on the original ViReCAX val (`val.csv` + the `split == "val"` rows of `removed.csv`). Dedup threshold of v2: cosine >= 0.7 with a train post. 95% CI: percentile bootstrap over posts (1000 resamples, seed 42).

## 1. Before / after (numbers for #9)

| Val set | Posts | Macro F1 [95% CI] | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|
| Before dedup (original ViReCAX val) | 1,205 | 0.6574 [0.6291, 0.6839] | 0.7203 | 0.6389 | 0.6130 |
| After dedup (val.csv) | 1,000 | 0.6548 [0.6246, 0.6846] | 0.7239 | 0.6239 | 0.6166 |
| Removed posts only | 205 | 0.6613 [0.5919, 0.7219] | 0.6935 | 0.6918 | 0.5984 |

Before - after = +0.0026, 95% CI [-0.0104, +0.0153]: the CI contains 0, so there is no evidence that the near-duplicates inflate Macro F1 (0.6613 on the removed posts against 0.6548 on the kept ones).
The delta CI is a paired bootstrap: each resample redraws the whole original val and scores both the resample and its kept part.

Check: after-dedup Macro F1 matches the B8 val row (0.6548).

## 2. Macro F1 on the val posts kept at each threshold (same predictions)

A post removed at the frozen threshold is kept again at a higher threshold when its train similarity is below that threshold (`max_sim_train`). `n_val` should match `val_kept` in `B9_thresholds.md`.

| Threshold | n_val | Macro F1 [95% CI] | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|
| none (original val) | 1,205 | 0.6574 [0.6291, 0.6839] | 0.7203 | 0.6389 | 0.6130 |
| >= 0.7 (frozen, = after) | 1,000 | 0.6548 [0.6246, 0.6846] | 0.7239 | 0.6239 | 0.6166 |
| >= 0.8 | 1,065 | 0.6524 [0.6221, 0.6810] | 0.7207 | 0.6273 | 0.6093 |
| >= 0.9 | 1,147 | 0.6521 [0.6238, 0.6793] | 0.7213 | 0.6248 | 0.6101 |
| >= 0.95 | 1,182 | 0.6551 [0.6285, 0.6829] | 0.7213 | 0.6331 | 0.6108 |

## 3. Removed posts

205 posts; labels: clean 62, warning 87, seeding 56. Confusion matrix of the model on them (rows: true, columns: predicted):

| true \ pred | clean | warning | seeding |
|---|---|---|---|
| clean | 43 | 7 | 12 |
| warning | 11 | 55 | 21 |
| seeding | 8 | 10 | 38 |

## Nhận xét

Điểm trước khử trùng không bị thổi phồng rõ rệt: Macro F1 trên val gốc là 0,6574, trên val sau khử trùng là 0,6548; hiệu +0,0026 có KTC 95% [−0,0104; +0,0153] chứa 0, nên chưa có bằng chứng khác biệt. 205 tin bị loại cũng không dễ hơn hẳn (0,6613, KTC [0,5919; 0,7219] chồng lên KTC của val giữ lại), và ở các ngưỡng 0,8 / 0,9 / 0,95 Macro F1 chỉ dao động trong khoảng 0,652–0,655. Vậy giả thuyết B9 (điểm trước khử trùng bị thổi phồng) là sai: với baseline TF-IDF + LR, tin gần trùng với train không làm điểm val cao lên đáng kể.
