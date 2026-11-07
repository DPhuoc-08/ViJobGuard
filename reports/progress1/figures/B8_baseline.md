# B8: TF-IDF + LR baseline (train v2 → val v2)

Hypothesis (registry, written before running): Cấu hình tốt nhất theo CV (n-gram (1,2), C=1, class_weight=balanced; Macro F1 CV 0,6336 ± 0,0157) sẽ đạt Macro F1 trên val trong khoảng 0,60–0,66. Lý do: khoảng này bằng CV ± 2 độ lệch chuẩn giữa các fold. SEEDING và WARNING hay bị đoán thành CLEAN, như phân tích lỗi của ViReCAX.

## 1. Grid search (5-fold CV on train, `fold` column, everything refit inside each fold)

12 configurations; selected by mean CV Macro F1. Text column `text`, syllable n-grams, `min_df=2`, `sublinear_tf`. Sorted by Macro F1.

| # | n-gram | C | class_weight | Macro F1 CV (mean ± sd) | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|---|---|
| 10 **(best)** | (1,2) | 1 | balanced | 0.6336 ± 0.0157 | 0.7148 | 0.6081 | 0.5778 |
| 12 | (1,2) | 10 | balanced | 0.6290 ± 0.0167 | 0.7127 | 0.6099 | 0.5645 |
| 11 | (1,2) | 10 | None | 0.6237 ± 0.0171 | 0.7191 | 0.6143 | 0.5377 |
| 9 | (1,2) | 1 | None | 0.6212 ± 0.0188 | 0.7274 | 0.6101 | 0.5262 |
| 4 | (1,1) | 1 | balanced | 0.6164 ± 0.0148 | 0.6927 | 0.5816 | 0.5749 |
| 3 | (1,1) | 1 | None | 0.6128 ± 0.0182 | 0.7160 | 0.5886 | 0.5337 |
| 8 | (1,2) | 0.1 | balanced | 0.5983 ± 0.0216 | 0.6775 | 0.5726 | 0.5449 |
| 2 | (1,1) | 0.1 | balanced | 0.5941 ± 0.0199 | 0.6686 | 0.5539 | 0.5599 |
| 6 | (1,1) | 10 | balanced | 0.5884 ± 0.0161 | 0.6587 | 0.5694 | 0.5373 |
| 5 | (1,1) | 10 | None | 0.5868 ± 0.0139 | 0.6747 | 0.5688 | 0.5169 |
| 1 | (1,1) | 0.1 | None | 0.5539 ± 0.0188 | 0.6996 | 0.5429 | 0.4193 |
| 7 | (1,2) | 0.1 | None | 0.5229 ± 0.0225 | 0.6939 | 0.5646 | 0.3102 |

Best: n-gram (1,2), C=1, class_weight=balanced. 4 of 12 configurations are within one sd of the best (0.6178), so the CV ranking among them is not decisive.

## 2. B8 table (val v2, 1,000 posts, run once)

Macro F1 CV = mean ± sd over the 5 folds. Val: Macro F1 with 95% bootstrap CI (1000 resamples, seed 42); per-class F1 on val.

| Model | Macro F1 CV | Macro F1 val [95% CI] | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|
| Majority class | 0.2015 ± 0.0001 | 0.2059 [0.1962, 0.2153] | 0.6178 | 0.0000 | 0.0000 |
| Stratified random | 0.3281 ± 0.0133 | 0.3298 [0.3000, 0.3587] | 0.4390 | 0.3254 | 0.2250 |
| TF-IDF + LR (best: (1,2), C=1, balanced) | 0.6336 ± 0.0157 | 0.6548 [0.6246, 0.6846] | 0.7239 | 0.6239 | 0.6166 |

## 3. Confusion matrix (val, best LR)

![B8 confusion matrix](B8_confusion.png)

Rows: true label, columns: predicted. Each cell: count (share of the row).

| true \ pred | clean | warning | seeding |
|---|---|---|---|
| clean | 333 (74.5%) | 50 (11.2%) | 64 (14.3%) |
| warning | 83 (27.0%) | 175 (57.0%) | 49 (16.0%) |
| seeding | 57 (23.2%) | 29 (11.8%) | 160 (65.0%) |

Errors, largest share of the true class first:

- true warning predicted as clean: 83 of 307 (27.0%)
- true seeding predicted as clean: 57 of 246 (23.2%)
- true warning predicted as seeding: 49 of 307 (16.0%)
- true clean predicted as seeding: 64 of 447 (14.3%)
- true seeding predicted as warning: 29 of 246 (11.8%)
- true clean predicted as warning: 50 of 447 (11.2%)

ViReCAX error analysis reports SEEDING and WARNING often predicted as CLEAN. Here: seeding → clean 23.2%, warning → clean 27.0%, warning → seeding 16.0%, seeding → warning 11.8%.

## Nhận xét

Cấu hình được chọn là n-gram (1,2), C = 1, `balanced`, nhưng chỉ hơn cấu hình cùng tham số không `balanced` 0,0124 Macro F1 CV, nhỏ hơn độ lệch chuẩn giữa các fold (0,0157), nên chưa đủ để nói `balanced` tốt hơn; thay đổi rõ nhất là F1 seeding trên CV tăng từ 0,5262 lên 0,5778. Trên val, Macro F1 đạt 0,6548 (KTC 95%: 0,6246–0,6846), ước lượng nằm trong khoảng dự đoán 0,60–0,66 và KTC không giao với hai mốc so sánh. Lỗi lớn nhất là WARNING bị đoán thành CLEAN (27,0%) và SEEDING bị đoán thành CLEAN (23,2%), cùng chiều với phân tích lỗi của ViReCAX, nên cả hai phần của giả thuyết đều đúng. Vì vậy khi so với PhoBERT cần xem riêng F1 của WARNING và SEEDING, không chỉ Macro F1.
