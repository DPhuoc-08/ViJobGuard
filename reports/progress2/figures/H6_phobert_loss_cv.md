# H6 (CV): loss và Macro F1 theo epoch, `phobert_lr3e5`, trung bình 5 fold

| Epoch | Loss huấn luyện | Loss fold giữ lại (± sd) | Macro F1 fold giữ lại (± sd) |
|---|---|---|---|
| 1 | 0.9436 | 0.8385 ± 0.0334 | 0.6151 ± 0.0264 |
| 2 | 0.7748 | 0.7471 ± 0.0492 | 0.6736 ± 0.0318 |
| 3 | 0.6612 | 0.7449 ± 0.0391 | 0.6824 ± 0.0185 |
| 4 | 0.5623 | 0.7555 ± 0.0293 | 0.6921 ± 0.0159 |

Loss huấn luyện của một epoch là trung bình các mốc ghi log (mỗi 50 bước) rơi vào epoch đó, nên là giá trị gần đúng. Nguồn: `train_log.json` của 5 fold (output kernel Kaggle, không commit).

![Loss theo epoch](H6_phobert_loss_cv.png)

## Thay đổi từ epoch 3 sang epoch 4 trong từng fold

| Fold | Đổi loss giữ lại | Đổi Macro F1 |
|---|---|---|
| 0 | +0.0241 | +0.0071 |
| 1 | +0.0069 | +0.0066 |
| 2 | +0.0167 | +0.0088 |
| 3 | -0.0180 | +0.0090 |
| 4 | +0.0232 | +0.0169 |
| Trung bình | +0.0106 | +0.0097 |

Số fold loss tăng: 4/5; số fold Macro F1 tăng: 5/5.

## Nhận xét

Loss huấn luyện giảm đều, còn loss giữ lại ở epoch cuối tăng ở phần lớn fold trong khi Macro F1 vẫn tăng ở mọi fold (bảng trên). Hai dấu hiệu ngược chiều nên chưa kết luận được huấn luyện thêm có lợi hay hại; xác suất nên được hiệu chuẩn.
