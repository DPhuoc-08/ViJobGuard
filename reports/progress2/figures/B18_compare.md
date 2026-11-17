# B18: So sánh các mô hình trên val

Mọi mô hình chấm trên cùng 1,000 tin val, từ file `preds/<model_id>/val.csv` (định dạng ở `docs/pred_format.md`). KTC 95%: bootstrap 1,000 lần theo tin, seed 42.

| Mô hình | Macro F1 [KTC 95%] | Accuracy | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|
| `b8_lr` | 0.6548 [0.6246, 0.6846] | 0.6680 | 0.7239 | 0.6239 | 0.6166 |

## Precision và recall từng lớp

| Mô hình | P clean | R clean | P warning | R warning | P seeding | R seeding |
|---|---|---|---|---|---|---|
| `b8_lr` | 0.7040 | 0.7450 | 0.6890 | 0.5700 | 0.5861 | 0.6504 |

![H12 confusion matrices](H12_confusion.png)

