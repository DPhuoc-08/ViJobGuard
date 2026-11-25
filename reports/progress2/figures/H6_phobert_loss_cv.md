# H6 (CV): loss và Macro F1 theo epoch, `phobert_lr3e5`, trung bình 5 fold

| Epoch | Loss huấn luyện | Loss fold giữ lại (± sd) | Macro F1 fold giữ lại (± sd) |
|---|---|---|---|
| 1 | 0.9436 | 0.8385 ± 0.0334 | 0.6151 ± 0.0264 |
| 2 | 0.7748 | 0.7471 ± 0.0492 | 0.6736 ± 0.0318 |
| 3 | 0.6612 | 0.7449 ± 0.0391 | 0.6824 ± 0.0185 |
| 4 | 0.5623 | 0.7555 ± 0.0293 | 0.6921 ± 0.0159 |

Loss huấn luyện của một epoch là trung bình các mốc ghi log (mỗi 50 bước) rơi vào epoch đó, nên là giá trị gần đúng. Nguồn: `train_log.json` của 5 fold (output kernel Kaggle, không commit).

![Loss theo epoch](H6_phobert_loss_cv.png)

## Nhận xét

Loss huấn luyện giảm đều, còn loss trên fold giữ lại gần như phẳng từ epoch 2 và nhích lên ở epoch 4 (mức tăng nhỏ hơn độ lệch giữa fold), trong khi Macro F1 vẫn tăng. Đây là dấu hiệu nên thận trọng nếu huấn luyện thêm epoch và nên hiệu chuẩn xác suất trước khi dùng ngưỡng.
