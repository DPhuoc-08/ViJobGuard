# Baseline TF-IDF + LR (`run_baseline.py`, #16)

```bash
python -m src.models.run_baseline --mode cv  --nguoi <tên> --ma <mã>   # 5-fold theo cột fold: mean ± std
python -m src.models.run_baseline --mode val --nguoi <tên> --ma <mã>   # fit train, val một lần, KTC 95%
```
Mặc định chạy 3 mô hình (`--models lr majority stratified`), mỗi mô hình ghi một dòng `results.csv`; `--no-log` chỉ dùng cho `cv` để chạy thử (val luôn phải ghi). Dữ liệu v2 ở `data/splits/v2/` (Kaggle: `--splits-dir /kaggle/input/vijobguard-data`).
Biến thể không cần sửa lõi (Python): `run_cv(train, text_col=..., transform=fn, extra=transformer)`, `run_val(train, val_khac)`. `extra` được fit lại trong từng fold và không thấy các cột nhãn.
LR Macro F1 gần 0,33 (script in WARNING) → báo Phước: nhiều khả năng dữ liệu hoặc nhãn bị ghép sai.
