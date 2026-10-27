# ViJobGuard

Phân loại tin tuyển dụng tiếng Việt thành CLEAN / WARNING / SEEDING trên dữ liệu ViReCAX (CSC14005, HCMUS).

## Cài đặt

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

Tải `train.csv`, `dev.csv`, `test.csv` từ Drive nhóm vào `data/raw/`. **Không commit dữ liệu.**

## Cấu trúc

- `src/data`: đọc, làm sạch, khử trùng lặp, chia tập (Phước)
- `src/eval`, `src/models`: đánh giá, baseline (Hiệp), PhoBERT (Khang)
- `src/features`: đặc trưng rủi ro (Phúc), lương (Hiệp), chữ che giấu (Đạt)
- `src/prep`: tách từ VnCoreNLP (Khang)
- `src/ocr`: OCR và tập cặp ảnh–văn bản (Đạt)
- `reports/progress1/`: hình, bảng, `results.csv` (mỗi lần chạy một dòng)
