# B18-test: So sánh các mô hình đã đóng băng trên test (G4)

Mọi mô hình chấm trên cùng 1,988 tin test, từ file `preds/<model_id>/test.csv` (ghi một lần bởi `src.eval.lock`) (định dạng ở `docs/pred_format.md`). KTC 95%: bootstrap 1,000 lần theo tin, seed 42.

- `b8_lr`: TF-IDF + Logistic Regression (B8); là mô hình gốc của paired bootstrap.
- `svm`: TF-IDF + Linear SVM đã hiệu chuẩn (M1).
- `phobert`: PhoBERT, một lần huấn luyện, seed 42; mô hình đóng băng (D14).

| Mô hình | Macro F1 [KTC 95%] | Accuracy | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|
| `b8_lr` | 0.6316 [0.6084, 0.6532] | 0.6489 | 0.7192 | 0.5841 | 0.5914 |
| `svm` | 0.6121 [0.5896, 0.6328] | 0.6424 | 0.7234 | 0.5740 | 0.5389 |
| `phobert` | 0.6921 [0.6706, 0.7132] | 0.7103 | 0.7800 | 0.6185 | 0.6778 |

## Precision và recall từng lớp

| Mô hình | P clean | R clean | P warning | R warning | P seeding | R seeding |
|---|---|---|---|---|---|---|
| `b8_lr` | 0.6952 | 0.7450 | 0.6605 | 0.5235 | 0.5564 | 0.6310 |
| `svm` | 0.6486 | 0.8177 | 0.6583 | 0.5089 | 0.6042 | 0.4864 |
| `phobert` | 0.7495 | 0.8132 | 0.7625 | 0.5203 | 0.6097 | 0.7631 |

## Hiệu số Macro F1 so với mô hình gốc (paired bootstrap)

Cùng mẫu tin cho cả hai mô hình; hiệu số = mô hình - gốc. KTC chứa 0 thì chưa kết luận hai mô hình khác nhau.

| Mô hình | Gốc | Hiệu số Macro F1 | KTC 95% | KTC không chứa 0 |
|---|---|---|---|---|
| `svm` | `b8_lr` | -0.0194 | [-0.0338, -0.0040] | có |
| `phobert` | `b8_lr` | +0.0606 | [+0.0398, +0.0822] | có |

![H12 confusion matrices](H12_confusion_test.png)


## Ma trận nhầm lẫn (số tin; hàng = nhãn thật, cột = nhãn dự đoán)

**`b8_lr`**

| Thật \ Dự đoán | clean | warning | seeding |
|---|---|---|---|
| clean | 666 | 108 | 120 |
| warning | 174 | 323 | 120 |
| seeding | 118 | 58 | 301 |

**`svm`**

| Thật \ Dự đoán | clean | warning | seeding |
|---|---|---|---|
| clean | 731 | 93 | 70 |
| warning | 221 | 314 | 82 |
| seeding | 175 | 70 | 232 |

**`phobert`**

| Thật \ Dự đoán | clean | warning | seeding |
|---|---|---|---|
| clean | 727 | 54 | 113 |
| warning | 176 | 321 | 120 |
| seeding | 67 | 46 | 364 |

## Dạng đầu vào page và post (cùng tin test)

| Mô hình | Dạng | Macro F1 [KTC 95%] | Accuracy |
|---|---|---|---|
| `b8_lr` | page | 0.6111 [0.5897, 0.6333] | 0.6363 |
| `svm` | page | 0.5859 [0.5644, 0.6086] | 0.6237 |
| `phobert` | page | 0.6361 [0.6139, 0.6568] | 0.6700 |
| `b8_lr` | post | 0.5488 [0.5269, 0.5709] | 0.5523 |
| `svm` | post | 0.5691 [0.5465, 0.5922] | 0.5941 |
| `phobert` | post | 0.5946 [0.5716, 0.6169] | 0.6112 |

Test chỉ để báo cáo; mô hình được chọn vẫn là mô hình đã chọn trên CV và val (mục chọn mô hình).
