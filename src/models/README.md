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

# Fine-tune PhoBERT trên một fold (`train_phobert.py`, #31, dùng lại cho CV ở #124)

```bash
python -m src.models.train_phobert --config configs/phobert_fold0.json          # H6: huấn luyện fold 1-4, đánh giá fold 0
python -m src.models.train_phobert --config configs/phobert_fold0.json --fold 2 --model-id phobert_f2 --no-log   # fold khác: bắt buộc --model-id mới và --no-log; out_dir tự thành checkpoints/phobert_f2
```
Mọi tham số ở file JSON (`Config` trong `train_phobert.py`); mặc định theo #31: lr 2e-5, 3 epoch, `max_len` 256, batch 16, seed 42, fp16 (tự tắt nếu không có GPU). Script chỉ đọc `train.csv`, **không đọc val và test**; số epoch cố định, không chọn epoch tốt nhất theo fold giữ lại.
Đầu ra: `preds/<model_id>/oof.csv` (chỉ tin của fold này; `formats` có `page`, `post` thì thêm `oof_page.csv`, `oof_post.csv` cho #124; thư mục `preds/*_f<k>/` bị `.gitignore`, không commit), `reports/progress2/figures/H6_phobert_loss.png` + `.md` (bảng theo epoch; `model_id` khác `phobert_f0` thì thêm hậu tố `_<model_id>`; phần `## Nhận xét` viết tay được giữ khi chạy lại), một dòng `che_do=cv` ở `results.csv` (điền `ktc95` bằng KTC bootstrap theo cụm; tắt bằng `--no-log`), và `checkpoints/<model_id>/` (metrics, log, trọng số; bị `.gitignore`, **không commit**).
File `oof.csv` của một fold chỉ có tin của fold đó nên không qua `python -m src.eval.preds` (cần đủ 8.437 tin): vì vậy không commit. Muốn có `preds/<id>/oof.csv` hợp lệ, đặt `model_id` mỗi fold là `<id>_f<k>` rồi gộp 5 fold bằng `python -m src.models.phobert_cv --models <id>` (#124); số Macro F1 của một fold nằm ở `checkpoints/<model_id>/metrics.json` và `results.csv`.

**Kaggle** (GPU T4/P100, bật Internet để tải `vinai/phobert-base`):
1. Dataset **private** `vijobguard-data` chứa `train.csv`, `val.csv`, `test.csv`, `removed.csv`, `MD5SUMS` của `data/splits/v2/`; dataset **private** thứ hai chứa thư mục `data/segmented/` (cache tách từ, khóa theo md5 nên dùng chung; có cache thì không cần Java).
2. Clone code (`git clone` repo private bằng token trong Kaggle Secrets, hoặc tải zip mã nguồn lên dataset), rồi `pip install -r requirements.txt` nếu thiếu.
3. Chạy:
   ```bash
   python -m src.models.train_phobert --config configs/phobert_fold0.json \
       --splits-dir /kaggle/input/vijobguard-data --segmented-dir /kaggle/input/vijobguard-segmented \
       --out-dir /kaggle/working/phobert_f0
   ```
   (`--segmented-dir` chỉ đọc; tin chưa có trong cache sẽ cần Java + `vncorenlp/`.)
4. Tải `metrics.json`, `train_log.json`, `H6_phobert_loss.png`, dòng `results.csv`, `preds/phobert_f0/oof.csv` (chỉ giữ ở Drive) và thư mục `model/` về Drive. Không đưa dữ liệu hay trọng số lên GitHub.
Chạy thử nhanh (không dùng làm số liệu): thêm `"debug_rows": 24, "log_results": false` vào cấu hình.

# Mô hình kết hợp PhoBERT + đặc trưng rủi ro (`hybrid.py`, #116; chạy ở #125)

`src/features/build_matrix.py`: `FeatureMatrix(groups=...)` sinh 4 nhóm đặc trưng (`missing`, `salary`, `keyword`, `obfuscation`, đúng bốn nhóm ablation của M4). `fit` trên phần train của fold (từ vựng obfuscation, trung vị lương theo ngành, scaler), `transform(df, input_format=...)` cho fold giữ lại ở dạng `structured`/`page`/`post`, `transform_free_text(texts)` cho app và OCR (không qua `build_text()`). Nhóm `missing` chỉ có ở `structured`; dạng `post` và văn bản tự do không thấy trường lương.

`hybrid.py`: h(`<s>`) của PhoBERT ghép với vector đặc trưng → MLP (Gu & Budhkar, 2021). Huấn luyện bằng cùng HF `Trainer` như `train_phobert.py`: `make_trainer(model, TrainingArguments(...), HybridDataset(...))`, nên M4 truyền đúng cấu hình đã chốt của M3. `fold_features()` fit đặc trưng theo fold; `kinds_for(groups)` cho biết biến thể nào được ghi `oof_page`, `oof_post`; `predict_proba()` trả xác suất theo thứ tự `LABELS` để ghi bằng `src.eval.preds.write_preds`. Test chạy trên CPU với encoder RoBERTa 1 lớp, không tải PhoBERT: `pytest tests/test_build_matrix.py tests/test_hybrid.py`.
