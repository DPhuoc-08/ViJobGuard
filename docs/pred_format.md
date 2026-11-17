# Định dạng file dự đoán (#112)

Mọi mô hình ghi dự đoán theo một định dạng chung. `src/eval/compare.py` chỉ đọc định dạng này, nên người làm mô hình
không phải tự viết phần đánh giá và số giữa các mô hình so được với nhau.

## Vị trí

```
preds/<model_id>/oof.csv    # dự đoán out-of-fold trên train (5-fold theo cột `fold`)
preds/<model_id>/val.csv    # dự đoán val, mô hình fit trên toàn bộ train
```

- `<model_id>`: chữ thường, số, gạch dưới, ví dụ `b8_lr`, `svm`, `phobert`, `combined`. Mỗi cấu hình đã chốt một id.
- Không ghi dự đoán test ở đây. Test chạy đúng một lần ở #136 theo luật khóa test (#114).
- Mỗi file chỉ có id và xác suất, **không có văn bản và không có nhãn thật**. Nhãn thật lấy từ `data/splits/v2/` lúc so sánh.
- `.gitignore` có ngoại lệ `!preds/**/*.csv`, nên các file này được commit.

## Cột

| File | Cột (đúng thứ tự) |
|---|---|
| `val.csv` | `recruitment_id,p_clean,p_warning,p_seeding` |
| `oof.csv` | `recruitment_id,p_clean,p_warning,p_seeding,fold` |

- `recruitment_id`: chuỗi, khớp cột cùng tên của `train.csv` / `val.csv`.
- `p_<nhãn>`: xác suất của từng nhãn, thứ tự nhãn cố định `clean, warning, seeding` (`LABELS`). Ghi ít nhất 6 chữ số thập phân.
  Mỗi dòng phải có tổng bằng 1 (sai số 1e-3), mỗi giá trị trong [0, 1]. Mô hình không có xác suất (SVM thuần) thì ghi
  xác suất đã hiệu chuẩn, hoặc one-hot, và nói rõ trong `registry.csv`.
- `fold`: số nguyên 0–4, đúng bằng cột `fold` của `train.csv`.
- File có đúng một dòng cho mỗi tin của tập tương ứng (train cho `oof`, val cho `val`), thứ tự tùy ý, không trùng id.

## Nhãn dự đoán

Nhãn dự đoán là `argmax` của ba xác suất; hòa thì lấy nhãn đứng trước trong `clean, warning, seeding`. Ngưỡng riêng
(#126) áp trong bước so sánh, không ghi vào file này.

## Ghi và kiểm tra

```python
from src.eval.preds import write_preds, read_preds
write_preds("svm", "val", ids, proba)          # proba: (n, 3), cột theo thứ tự LABELS
write_preds("svm", "oof", ids, proba, fold=folds)
read_preds("svm", "val")                       # kiểm tra định dạng, trả DataFrame
```

`proba` của scikit-learn có cột theo `model.classes_` (thứ tự chữ cái: clean, seeding, warning). Phải sắp lại theo
`LABELS` trước khi ghi; `write_preds(..., classes=model.classes_)` làm việc này.

Mô hình tự sinh file (PhoBERT trên Kaggle) chép file về `preds/<model_id>/` và chạy `python -m src.eval.preds <model_id>`
để kiểm tra đúng định dạng và đủ tin so với `data/splits/v2/`.
