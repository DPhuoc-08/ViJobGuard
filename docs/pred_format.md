# Định dạng file dự đoán (#112)

Mọi mô hình ghi dự đoán theo một định dạng chung. `src/eval/compare.py` chỉ đọc định dạng này, nên người làm mô hình
không phải tự viết phần đánh giá và số giữa các mô hình so được với nhau.

## Vị trí

```
preds/<model_id>/oof.csv    # dự đoán out-of-fold trên train (5-fold theo cột `fold`)
preds/<model_id>/val.csv    # dự đoán val, mô hình fit trên toàn bộ train
preds/<model_id>/test.csv        # dạng structured; chỉ do src/eval/lock.py ghi, một lần, sau khi đóng băng (#114)
preds/<model_id>/test_page.csv   # cùng mô hình, đầu vào dạng page
preds/<model_id>/test_post.csv   # cùng mô hình, đầu vào dạng post
```

- `<model_id>`: chữ thường, số, gạch dưới, ví dụ `b8_lr`, `svm`, `phobert`, `combined`. Mỗi cấu hình đã chốt một id.
- Chủ mô hình không tự ghi `test.csv`. Test chạy đúng một lần ở #136 qua `src/eval/lock.py` (#114); lúc đó `lock.py` ghi
  `preds/<model_id>/test.csv`, `test_page.csv`, `test_post.csv` cho mọi mô hình trong `freeze_manifest.yaml`, cùng cột với
  `val.csv`, không có nhãn. Ba file ứng với ba dạng đầu vào `structured`, `page`, `post` (`format_texts(df, input_format)`);
  `predictor` được gọi ba lần trong cùng lần mở khóa, bảng B24 bản cuối đọc ba file này.
  Nhãn test chỉ lấy bằng `lock.read_test_labels()`, xác suất test bằng `lock.read_test_preds(model_id, input_format)` (mặc định `structured`); cả hai từ chối khi
  `reports/progress2/test_lock.yaml` chưa có. B18 bản cuối, H12 (#136) và ΔMacro F1 OCR (#129) dùng hai hàm này, không đọc test ở chỗ khác.
- Mỗi file chỉ có id và xác suất, **không có văn bản và không có nhãn thật**. Nhãn thật lấy từ `data/splits/v2/` lúc so sánh.
- `.gitignore` có ngoại lệ `!preds/**/*.csv`, nên các file này được commit.

## Cột

| File | Cột (đúng thứ tự) |
|---|---|
| `val.csv` | `recruitment_id,p_clean,p_warning,p_seeding` |
| `oof.csv` | `recruitment_id,p_clean,p_warning,p_seeding,fold` |

- `recruitment_id`: chuỗi, khớp cột cùng tên của `train.csv` / `val.csv`.
- `p_<nhãn>`: xác suất của từng nhãn, thứ tự nhãn cố định `clean, warning, seeding` (`LABELS`). Ghi ít nhất 6 chữ số thập phân.
  Mỗi dòng phải có tổng bằng 1 (sai số 1e-3), mỗi giá trị trong [0, 1]. Mọi mô hình phải ghi xác suất, không ghi one-hot: hiệu chuẩn (#126) và confident learning (#127) chạy trên các xác suất này.
  Mô hình không có sẵn xác suất (SVM) thì hiệu chuẩn trước khi ghi, ví dụ bọc `CalibratedClassifierCV` như #123.
- `fold`: số nguyên 0–4, đúng bằng cột `fold` của `train.csv`.
- File có đúng một dòng cho mỗi tin của tập tương ứng (train cho `oof`, val cho `val`), thứ tự tùy ý, không trùng id.

## Nhãn dự đoán

Nhãn dự đoán là `argmax` của ba xác suất; hòa thì lấy nhãn đứng trước trong `clean, warning, seeding`.

Ngưỡng rà soát của #126 (tin có độ chắc dưới ngưỡng thì chuyển người xem) được tính trong `src/eval/calibration.py`
từ các file này và không đổi nhãn dự đoán; nhãn dự đoán trong so sánh luôn là `argmax`.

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
