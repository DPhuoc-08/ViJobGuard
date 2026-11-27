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

## CV: hai tốc độ học của PhoBERT theo từng fold

| Fold | lr 2e-5 | lr 3e-5 | Hiệu số |
|---|---|---|---|
| 0 | 0.7050 | 0.7137 | +0.0087 |
| 1 | 0.6851 | 0.6916 | +0.0065 |
| 2 | 0.6947 | 0.7009 | +0.0062 |
| 3 | 0.6633 | 0.6748 | +0.0114 |
| 4 | 0.6707 | 0.6793 | +0.0086 |
| Trung bình | 0.6838 | 0.6921 | +0.0083 |
| Độ lệch chuẩn | 0.0170 | 0.0159 | 0.0021 |

Số fold lr 3e-5 cao hơn: 5/5.

## Val: từng hạt giống so với gốc

| Hạt giống | Macro F1 val | KTC 95% dưới | KTC 95% trên | Hiệu số so với gốc | Hiệu số: dưới | Hiệu số: trên |
|---|---|---|---|---|---|---|
| 42 | 0.6892 | 0.6586 | 0.7193 | +0.0344 | +0.0047 | +0.0646 |
| 43 | 0.6634 | 0.6331 | 0.6924 | +0.0086 | -0.0210 | +0.0412 |
| 44 | 0.6812 | 0.6524 | 0.7093 | +0.0264 | -0.0061 | +0.0555 |

| Qua ba hạt giống | Macro F1 val |
|---|---|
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

PhoBERT có Macro F1 cao hơn ở cả năm fold khi cross-validation. Trên val, kết quả phụ thuộc hạt giống và cách gộp: KTC của hiệu số không chứa 0 với hạt giống 42 nhưng chứa 0 với hạt giống 43, 44 và mô hình gộp. PhoBERT gộp nhận ra WARNING ít tin hơn, nên bước phân tích lỗi cần xem riêng lớp này.
