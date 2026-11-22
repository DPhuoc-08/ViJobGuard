# B19: PhoBERT theo CV 5 fold, chọn cấu hình (#124)

Chỉ dùng train (5 fold theo cột `fold`, tách theo cụm tin gần trùng); không đọc val và test. Dự đoán OOF ở `preds/<model_id>/{oof,oof_page,oof_post}.csv`; Macro F1 từng fold tính lại từ file `oof.csv` đã gộp. Độ lệch chuẩn là giữa 5 fold (ddof = 1).

## Tham số

| Mô hình | lr | Epoch | Batch | `max_len` | Seed | fp16 | Weight decay | Warmup | Dạng đầu vào |
|---|---|---|---|---|---|---|---|---|---|
| `phobert_lr2e5` | 2e-5 | 4 | 16 | 256 | 42 | True | 0 | 0 | structured, page, post |
| `phobert_lr3e5` | 3e-5 | 4 | 16 | 256 | 42 | True | 0 | 0 | structured, page, post |

Mô hình: `vinai/phobert-base`, tách từ VnCoreNLP, GPU: Kaggle T4, 1 GPU. Mỗi fold huấn luyện trên 4 fold còn lại.

## Thời gian huấn luyện (phút, mỗi fold)

| Mô hình | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Tổng |
|---|---|---|---|---|---|---|
| `phobert_lr2e5` | 6.0 | 6.1 | 6.1 | 6.1 | 6.1 | 30.3 |
| `phobert_lr3e5` | 6.1 | 6.1 | 6.1 | 6.1 | 6.1 | 30.5 |

## Macro F1 theo epoch (trung bình ± độ lệch chuẩn giữa 5 fold)

| Mô hình | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---|---|---|---|
| `phobert_lr2e5` | 0.6067 ± 0.0160 | 0.6700 ± 0.0181 | 0.6818 ± 0.0204 | 0.6838 ± 0.0170 |
| `phobert_lr3e5` | 0.6151 ± 0.0264 | 0.6736 ± 0.0318 | 0.6824 ± 0.0185 | 0.6921 ± 0.0159 |

## Macro F1 từng fold (epoch cuối, từ `oof.csv`)

| Mô hình | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|---|---|---|---|
| `phobert_lr2e5` | 0.7050 | 0.6851 | 0.6947 | 0.6633 | 0.6707 | 0.6838 ± 0.0170 | 0.7717 | 0.6177 | 0.6619 |
| `phobert_lr3e5` | 0.7137 | 0.6916 | 0.7009 | 0.6748 | 0.6793 | 0.6921 ± 0.0159 | 0.7762 | 0.6321 | 0.6679 |

## Cấu hình chọn

`phobert_lr3e5` (lr 3e-5), epoch 4: Macro F1 CV 0.6921 ± 0.0159. Luật (registry M3): cặp (lr, epoch) có trung bình cao nhất (0.6921); hòa trong 0.002 thì chọn lr thấp, rồi epoch ít (1 cặp trong ngưỡng).

## Nhận xét

- Macro F1 ở epoch 4: lr 2e-5 đạt 0.6838; lr 3e-5 đạt 0.6921.
- lr 2e-5: đường trung bình còn tăng ở epoch cuối (đỉnh 0.6838).
- lr 3e-5: đường trung bình còn tăng ở epoch cuối (đỉnh 0.6921).
- So với baseline TF-IDF + LR (B8, CV 0.6336), cấu hình chọn cao hơn 0.0585; chênh lệch này chưa so với độ lệch chuẩn giữa fold (0.0159) bằng kiểm định có cặp.

## Hạn chế

- Epoch 4 là biên của lưới epoch (lưới chỉ chạy tới epoch 4) và đường Macro F1 trung bình chưa giảm, nên chưa biết số epoch tốt nhất có lớn hơn không. Không huấn luyện thêm (ngoài kế hoạch #124); báo cáo ghi đây là hạn chế.
- Lưới chỉ có 2 giá trị lr; chênh giữa các lr nhỏ hơn độ lệch chuẩn giữa fold nên lựa chọn lr không chắc chắn.
