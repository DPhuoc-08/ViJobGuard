# H6 (CV, có đường train): `phobert_lr3e5` chạy lại, trung bình 5 fold

| Epoch | Loss train (± sd) | Loss fold giữ lại (± sd) | Macro F1 train (± sd) | Macro F1 fold giữ lại (± sd) | Loss Trainer ghi |
|---|---|---|---|---|---|
| 1 | 0.7817 ± 0.0361 | 0.8249 ± 0.0478 | 0.6480 ± 0.0218 | 0.6288 ± 0.0154 | 0.9378 |
| 2 | 0.6234 ± 0.0185 | 0.7311 ± 0.0346 | 0.7362 ± 0.0103 | 0.6801 ± 0.0199 | 0.7554 |
| 3 | 0.5417 ± 0.0176 | 0.7435 ± 0.0499 | 0.7763 ± 0.0148 | 0.6892 ± 0.0204 | 0.6408 |
| 4 | 0.4831 ± 0.0171 | 0.7632 ± 0.0412 | 0.8090 ± 0.0113 | 0.6894 ± 0.0179 | 0.5402 |

Hình vẽ loss và Macro F1 train đo ở cuối mỗi epoch trên toàn bộ phần train của fold khi dropout tắt, cùng cách đo với fold giữ lại. Cột "Loss Trainer ghi" là trung bình các mốc ghi log (mỗi 50 bước) trong epoch, đo khi dropout bật và trọng số còn đang đổi; chỉ để đối chiếu, không vẽ.

![Loss và Macro F1 theo epoch](H6_phobert_curve_cv.png)

## Khoảng cách và thay đổi theo epoch (trung bình 5 fold)

| Epoch | Macro F1 train - fold giữ lại | Đổi Macro F1 train | Đổi Macro F1 fold giữ lại | Đổi loss fold giữ lại |
|---|---|---|---|---|
| 1 | +0.0192 | | | |
| 2 | +0.0561 | +0.0882 | +0.0513 | -0.0938 |
| 3 | +0.0871 | +0.0401 | +0.0091 | +0.0124 |
| 4 | +0.1196 | +0.0327 | +0.0001 | +0.0197 |

## Thay đổi từ epoch 3 sang epoch 4 trong từng fold

| Fold | Đổi loss giữ lại | Đổi Macro F1 |
|---|---|---|
| 0 | +0.0270 | -0.0032 |
| 1 | +0.0173 | +0.0051 |
| 2 | +0.0296 | -0.0038 |
| 3 | +0.0041 | +0.0014 |
| 4 | +0.0204 | +0.0013 |
| Trung bình | +0.0197 | +0.0001 |

Số fold loss tăng: 5/5; số fold Macro F1 tăng: 3/5.

## So với lần CV gốc (Macro F1 fold giữ lại, epoch cuối, tính từ `oof.csv`)

| Fold | Lần gốc | Chạy lại | Hiệu số |
|---|---|---|---|
| 0 | 0.7137 | 0.7153 | +0.0016 |
| 1 | 0.6916 | 0.6869 | -0.0047 |
| 2 | 0.7009 | 0.6962 | -0.0046 |
| 3 | 0.6748 | 0.6673 | -0.0075 |
| 4 | 0.6793 | 0.6811 | +0.0018 |
| Trung bình | 0.6921 | 0.6894 | -0.0027 |
| Độ lệch chuẩn | 0.0159 | 0.0179 | |

## Nhận xét

Khoảng cách Macro F1 giữa train và fold giữ lại là +0.0192 ở epoch 1 và +0.1196 ở epoch 4; ở epoch cuối Macro F1 train là 0.8090, fold giữ lại là 0.6894. Từ epoch 3 sang epoch 4, Macro F1 train đổi +0.0327 còn fold giữ lại đổi +0.0001. Lần chạy lại chỉ để vẽ đường train: số CV trích trong báo cáo vẫn là của lần gốc (0.6921), lần này lệch -0.0027.
