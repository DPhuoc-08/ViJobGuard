# B19 (RQ1): PhoBERT so với TF-IDF + LR

Sinh bởi `python -m src.eval.phobert_rq1` từ `preds/` (CV: `phobert_lr3e5`; val: `phobert_ens`, trung bình xác suất ba seed; gốc so sánh: `b8_lr`). Không huấn luyện lại, không chọn gì trên val.

## CV: Macro F1 từng fold

| Fold | `b8_lr` | `phobert_lr3e5` | Hiệu số (PhoBERT - LR) |
|---|---|---|---|
| 0 | 0.6525 | 0.7137 | +0.0612 |
| 1 | 0.6364 | 0.6916 | +0.0552 |
| 2 | 0.6403 | 0.7009 | +0.0606 |
| 3 | 0.6283 | 0.6748 | +0.0465 |
| 4 | 0.6102 | 0.6793 | +0.0691 |
| Trung bình | 0.6336 | 0.6921 | +0.0585 |
| Độ lệch chuẩn | 0.0157 | 0.0159 | 0.0084 |

Số fold PhoBERT cao hơn: 5/5.

## CV: F1 từng lớp (trung bình qua fold)

| Lớp | `b8_lr` | `phobert_lr3e5` | Hiệu số |
|---|---|---|---|
| clean | 0.7148 | 0.7762 | +0.0614 |
| warning | 0.6081 | 0.6321 | +0.0241 |
| seeding | 0.5778 | 0.6679 | +0.0901 |

## Val: Macro F1 từng hạt giống

| Hạt giống | Macro F1 val |
|---|---|
| 42 | 0.6892 |
| 43 | 0.6634 |
| 44 | 0.6812 |
| Trung bình | 0.6779 |
| Độ lệch chuẩn | 0.0132 |

## Val: hiệu số Macro F1 (paired bootstrap theo tin)

| Hiệu số | Giá trị | KTC 95% dưới | KTC 95% trên |
|---|---|---|---|
| `phobert_ens` - `b8_lr` | +0.0280 | -0.0015 | +0.0581 |

## Val: ma trận nhầm lẫn

Hàng là nhãn thật, cột là nhãn dự đoán; mỗi ô: số tin (tỉ lệ theo hàng).

| Mô hình, nhãn thật | đoán clean | đoán warning | đoán seeding |
|---|---|---|---|
| `b8_lr`, clean | 333 (74.5%) | 50 (11.2%) | 64 (14.3%) |
| `b8_lr`, warning | 83 (27.0%) | 175 (57.0%) | 49 (16.0%) |
| `b8_lr`, seeding | 57 (23.2%) | 29 (11.8%) | 160 (65.0%) |
| `phobert_ens`, clean | 370 (82.8%) | 24 (5.4%) | 53 (11.9%) |
| `phobert_ens`, warning | 85 (27.7%) | 156 (50.8%) | 66 (21.5%) |
| `phobert_ens`, seeding | 44 (17.9%) | 24 (9.8%) | 178 (72.4%) |

![Ma trận nhầm lẫn](B19_phobert_confusion.png)

## Nhận xét

PhoBERT có Macro F1 cao hơn ở cả năm fold khi cross-validation, nhưng trên val khoảng tin cậy của hiệu số chứa 0 nên chưa có bằng chứng khác biệt. Trên val, PhoBERT nhận ra CLEAN và SEEDING nhiều tin hơn nhưng WARNING ít tin hơn, nên bước phân tích lỗi cần xem riêng lớp WARNING.
