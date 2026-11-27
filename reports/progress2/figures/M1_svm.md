# M1: TF-IDF + calibrated Linear SVM (train v2 → val v2)

Hypothesis (registry, written before running): TF-IDF (cùng cách tách như B8) + LinearSVC bọc CalibratedClassifierCV (sigmoid, cv=3 trong phần train của từng fold) cho Macro F1 val tương đương B8 (LR): hai mô hình tuyến tính trên cùng đặc trưng n-gram thường cho kết quả gần nhau, nên chưa kỳ vọng SVM hơn LR.

## 1. Parameters tried (5-fold CV on train, `fold` column, TF-IDF and calibration refit inside each fold)

12 configurations (same grid as B8); selected by mean CV Macro F1. Text column `text`, syllable n-grams, `min_df=2`, `sublinear_tf`; `LinearSVC` wrapped in `CalibratedClassifierCV` (`sigmoid`, cv=3) so it outputs probabilities; predicted label = argmax. Sorted by Macro F1.

| # | n-gram | C | class_weight | Macro F1 CV (mean ± sd) | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|---|---|
| 9 **(selected)** | (1,2) | 1 | None | 0.6303 ± 0.0160 | 0.7276 | 0.6188 | 0.5446 |
| 10 | (1,2) | 1 | balanced | 0.6298 ± 0.0161 | 0.7285 | 0.6195 | 0.5414 |
| 8 | (1,2) | 0.1 | balanced | 0.6182 ± 0.0241 | 0.7183 | 0.6019 | 0.5344 |
| 7 | (1,2) | 0.1 | None | 0.6170 ± 0.0234 | 0.7189 | 0.6016 | 0.5303 |
| 11 | (1,2) | 10 | None | 0.6144 ± 0.0137 | 0.7185 | 0.6080 | 0.5168 |
| 12 | (1,2) | 10 | balanced | 0.6141 ± 0.0120 | 0.7187 | 0.6076 | 0.5161 |
| 2 | (1,1) | 0.1 | balanced | 0.6076 ± 0.0194 | 0.7110 | 0.5791 | 0.5328 |
| 1 | (1,1) | 0.1 | None | 0.6075 ± 0.0175 | 0.7108 | 0.5799 | 0.5317 |
| 3 | (1,1) | 1 | None | 0.6036 ± 0.0150 | 0.7066 | 0.5879 | 0.5162 |
| 4 | (1,1) | 1 | balanced | 0.6015 ± 0.0151 | 0.7060 | 0.5862 | 0.5124 |
| 6 | (1,1) | 10 | balanced | 0.5541 ± 0.0164 | 0.6804 | 0.5564 | 0.4255 |
| 5 | (1,1) | 10 | None | 0.5538 ± 0.0168 | 0.6789 | 0.5557 | 0.4266 |

Selected: n-gram (1,2), C=1, class_weight=None. 5 of 12 configurations are within one sd of the best (0.6144), so the CV ranking among them is not decisive.

## 2. Val (1,000 posts, run once)

Macro F1 with 95% bootstrap CI (1000 resamples, seed 42): **0.6364 [0.6050, 0.6674]**. Per-class F1: clean 0.7297, warning 0.6138, seeding 0.5657.

Difference SVM − B8 (TF-IDF + LR, val Macro F1 0.6548): -0.0184 [-0.0374, +0.0018] (paired bootstrap).

## 3. Confusion matrix (val)

![M1 confusion matrix](M1_confusion.png)

Each cell: count (share of the row).

| true \ pred | clean | warning | seeding |
|---|---|---|---|
| clean | 359 (80.3%) | 49 (11.0%) | 39 (8.7%) |
| warning | 96 (31.3%) | 174 (56.7%) | 37 (12.1%) |
| seeding | 82 (33.3%) | 37 (15.0%) | 127 (51.6%) |

Errors, largest share of the true class first:

- true seeding predicted as clean: 82 of 246 (33.3%)
- true warning predicted as clean: 96 of 307 (31.3%)
- true seeding predicted as warning: 37 of 246 (15.0%)
- true warning predicted as seeding: 37 of 307 (12.1%)
- true clean predicted as warning: 49 of 447 (11.0%)
- true clean predicted as seeding: 39 of 447 (8.7%)

## 4. Input formats (OOF of the selected configuration, prediction only)

Same fold models, held-out fold rendered as `page` / `post` (plan v4); no val run for these. Macro F1 is the mean ± sd over the 5 folds (same as section 1 and B24); difference = format − structured, computed inside each fold. No bootstrap CI (near-duplicate clusters).

| input format | Macro F1 CV (mean ± sd) | difference vs structured | folds worse |
|---|---|---|---|
| structured | 0.6303 ± 0.0160 | — | — |
| page | 0.6095 ± 0.0137 | -0.0208 ± 0.0037 | 5/5 |
| post | 0.5881 ± 0.0208 | -0.0422 ± 0.0064 | 5/5 |

## Nhận xét

SVM chọn (n-gram (1,2), C=1, không class_weight) đạt Macro F1 CV 0,6303 ± 0,0160, thấp hơn B8 (LR, 0,6336 ± 0,0157) 0,003, tức nhỏ hơn một sd. Trên val SVM đạt 0,6364 [0,6050; 0,6674] so với 0,6548 của B8; hiệu số −0,0184 có KTC [−0,0374; +0,0018] chứa 0, nên chưa có bằng chứng khác biệt giữa hai mô hình. Năm trong 12 cấu hình nằm trong một sd của cấu hình tốt nhất (bigram, C từ 0,1 đến 10), vì vậy thứ hạng giữa chúng chưa quyết định. Trong lưới, bigram luôn tốt hơn unigram cùng C (ví dụ C=1: 0,6303 so với 0,6036), và C=10 kém nhất ở unigram (0,554), phù hợp với việc dữ liệu nhiều chiều, ít mẫu nên phạt yếu dễ quá khớp. class_weight gần như không đổi kết quả (chênh dưới 0,001 ở mọi cặp C, n-gram).
Về lỗi, SVM cũng nhầm WARNING và SEEDING sang CLEAN nhiều nhất (31,3% và 33,3% số tin thật của từng lớp), giống B8 và giống phân tích lỗi của ViReCAX.
Dạng phụ (OOF, chỉ dự đoán, thăm dò; trung bình ± sd qua 5 fold, hiệu số tính trong từng fold): Macro F1 page 0,6095 ± 0,0137 và post 0,5881 ± 0,0208 so với 0,6303 ± 0,0160 của dạng có cấu trúc, tức giảm 0,0208 ± 0,0037 và 0,0422 ± 0,0064, kém hơn ở 5/5 fold. Cùng chiều giảm như B8 trong B24 (page 0,6152 ± 0,0160, post 0,5665 ± 0,0137; giảm 0,0184 và 0,0670, 5/5 fold).
Giả thuyết đã đăng ký đúng: CV trong ±0,02 của B8, val trong ±0,03 của 0,6548, KTC hiệu số chứa 0, và C=10 không thắng.
