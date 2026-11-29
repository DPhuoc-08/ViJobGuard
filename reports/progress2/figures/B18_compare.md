# B18: So sánh các mô hình trên val

Mọi mô hình chấm trên cùng 1,000 tin val, từ file `preds/<model_id>/val.csv` (định dạng ở `docs/pred_format.md`). KTC 95%: bootstrap 1,000 lần theo tin, seed 42.

- `svm`: TF-IDF + Linear SVM đã hiệu chuẩn (M1); là mô hình gốc của paired bootstrap.
- `b8_lr`: TF-IDF + Logistic Regression (B8).
- `phobert`: PhoBERT, một lần huấn luyện, seed 42; mô hình đóng băng (D14).
- `phobert_ens`: PhoBERT, ensemble 3 seed (42, 43, 44); số chính cho RQ1.

| Mô hình | Macro F1 [KTC 95%] | Accuracy | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|
| `svm` | 0.6364 [0.6050, 0.6674] | 0.6600 | 0.7297 | 0.6138 | 0.5657 |
| `b8_lr` | 0.6548 [0.6246, 0.6846] | 0.6680 | 0.7239 | 0.6239 | 0.6166 |
| `phobert` | 0.6892 [0.6586, 0.7193] | 0.7070 | 0.7785 | 0.6274 | 0.6618 |
| `phobert_ens` | 0.6828 [0.6536, 0.7122] | 0.7040 | 0.7822 | 0.6106 | 0.6556 |

## Precision và recall từng lớp

| Mô hình | P clean | R clean | P warning | R warning | P seeding | R seeding |
|---|---|---|---|---|---|---|
| `svm` | 0.6685 | 0.8031 | 0.6692 | 0.5668 | 0.6256 | 0.5163 |
| `b8_lr` | 0.7040 | 0.7450 | 0.6890 | 0.5700 | 0.5861 | 0.6504 |
| `phobert` | 0.7495 | 0.8098 | 0.7534 | 0.5375 | 0.6040 | 0.7317 |
| `phobert_ens` | 0.7415 | 0.8277 | 0.7647 | 0.5081 | 0.5993 | 0.7236 |

## Hiệu số Macro F1 so với mô hình gốc (paired bootstrap)

Cùng mẫu tin cho cả hai mô hình; hiệu số = mô hình - gốc. KTC chứa 0 thì chưa kết luận hai mô hình khác nhau.

| Mô hình | Gốc | Hiệu số Macro F1 | KTC 95% | KTC không chứa 0 |
|---|---|---|---|---|
| `b8_lr` | `svm` | +0.0184 | [-0.0018, +0.0374] | không |
| `phobert` | `svm` | +0.0528 | [+0.0218, +0.0834] | có |
| `phobert_ens` | `svm` | +0.0464 | [+0.0149, +0.0770] | có |

![H12 confusion matrices](H12_confusion.png)

