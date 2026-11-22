# Baseline TF-IDF + LR (`run_baseline.py`, #16)

```bash
python -m src.models.run_baseline --mode cv  --nguoi <tên> --ma <mã>   # 5-fold theo cột fold: mean ± std
python -m src.models.run_baseline --mode val --nguoi <tên> --ma <mã>   # fit train, val một lần, KTC 95%
```
Mặc định chạy 3 mô hình (`--models lr majority stratified`), mỗi mô hình ghi một dòng `results.csv`; `--no-log` chỉ dùng cho `cv` để chạy thử (val luôn phải ghi). Dữ liệu v2 ở `data/splits/v2/` (Kaggle: `--splits-dir /kaggle/input/vijobguard-data`).
Biến thể không cần sửa lõi (Python): `run_cv(train, text_col=..., transform=fn, extra=transformer)`, `run_val(train, val_khac)`. `extra` được fit lại trong từng fold và không thấy các cột nhãn.
LR Macro F1 gần 0,33 (script in WARNING) → báo Phước: nhiều khả năng dữ liệu hoặc nhãn bị ghép sai.
B8 (#20): `python -m src.models.b8_baseline --nguoi <tên> --gia-thuyet "..."` chọn 1/12 cấu hình (n-gram, C, class_weight) bằng CV rồi chạy val một lần, ghi `B8_baseline.md`, `B8_confusion.png`; `--cv-only` để xem trước lưới (không đọc val, không ghi gì).
B9 (#21): `python -m src.models.b9_dedup_f1 --nguoi <tên> --gia-thuyet "..."` fit cấu hình B8 một lần, dự đoán val gốc (val.csv + tin val trong removed.csv) một lần, báo Macro F1 trước / sau khử trùng / riêng tin bị loại kèm KTC, hiệu trước − sau (bootstrap có cặp) và F1 ở ngưỡng 0,8 / 0,9 / 0,95; ghi `B9_dedup_f1.md` và 2 dòng `results.csv`. F1 sau khử trùng phải bằng dòng val B8.
#23 (P0 + chuẩn hóa tiền): `python -m src.prep.currency` xem trước các phép đổi trên train (chỉ in đoạn tiền); `python -m src.models.currency_variant --nguoi <tên> --gia-thuyet "..."` chạy CV P0 và biến thể trên cùng fold, báo ΔMacro F1 (trung bình, từng fold, paired bootstrap OOF) và ghi 1 dòng `results.csv` có `delta_f1_p0`; `--no-log` để chạy thử.

# Mô hình kết hợp PhoBERT + đặc trưng rủi ro (`hybrid.py`, #116; chạy ở #125)

`src/features/build_matrix.py`: `FeatureMatrix(groups=...)` sinh 4 nhóm đặc trưng (`missing`, `salary`, `keyword`, `obfuscation`, đúng bốn nhóm ablation của M4). `fit` trên phần train của fold (từ vựng obfuscation, trung vị lương theo ngành, scaler), `transform(df, input_format=...)` cho fold giữ lại ở dạng `structured`/`page`/`post`, `transform_free_text(texts)` cho app và OCR (không qua `build_text()`). Nhóm `missing` chỉ có ở `structured`; dạng `post` và văn bản tự do không thấy trường lương.

`hybrid.py`: h(`<s>`) của PhoBERT ghép với vector đặc trưng → MLP (Gu & Budhkar, 2021). Huấn luyện bằng cùng HF `Trainer` như `train_phobert.py`: `make_trainer(model, TrainingArguments(...), HybridDataset(...))`, nên M4 truyền đúng cấu hình đã chốt của M3. `fold_features()` fit đặc trưng theo fold; `kinds_for(groups)` cho biết biến thể nào được ghi `oof_page`, `oof_post`; `predict_proba()` trả xác suất theo thứ tự `LABELS` để ghi bằng `src.eval.preds.write_preds`. Test chạy trên CPU với encoder RoBERTa 1 lớp, không tải PhoBERT: `pytest tests/test_build_matrix.py tests/test_hybrid.py`.
