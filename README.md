# ViJobGuard

Phân loại tin tuyển dụng tiếng Việt thành CLEAN / WARNING / SEEDING trên dữ liệu ViReCAX (CSC14005, HCMUS).

## Cài đặt

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

Tải `train.csv`, `dev.csv`, `test.csv` từ Drive nhóm vào `data/raw/`. **Không commit dữ liệu.**

Bộ chia đã đóng băng nằm ở Kaggle dataset private `dphuoc08/vijobguard-data` (nhờ Phước thêm tài khoản Kaggle của bạn). Tải về:

```bash
uv pip install kaggle
# kaggle.com → Settings → API → Create New Token, lưu giá trị token vào ~/.kaggle/access_token, chmod 600
kaggle datasets download dphuoc08/vijobguard-data -p data/splits/v2 --unzip
```

Đọc bằng `load_data("train")` (`src/data/split.py`; bản hiện hành là v2, `load_v1()` vẫn đọc được v1). Mô tả cột và checksum: [docs/data_card.md](docs/data_card.md).

Tách từ (`src/prep/segment.py`) cần Java 17 (đặt `JAVA_HOME`) và mô hình VnCoreNLP trong `vncorenlp/`:

```bash
mkdir vncorenlp
python -c "import py_vncorenlp; py_vncorenlp.download_model(save_dir='vncorenlp')"   # cần wget; không có thì tải tay từ github.com/vncorenlp/VnCoreNLP
python -m src.prep.segment   # lần đầu khoảng 6,5 phút trên CPU, cache ở data/segmented/
```

## Cấu trúc

- `src/data`: đọc, làm sạch, khử trùng lặp, chia tập (Phước)
- `src/eval`, `src/models`: đánh giá, baseline (Hiệp), PhoBERT (Khang)
- `src/features`: đặc trưng rủi ro `risk.py` (Phúc, Hiệp; đặc tả ở [docs/feature_spec.md](docs/feature_spec.md)), lương (Hiệp), chữ che giấu (Đạt)
- `src/prep`: tách từ VnCoreNLP (Khang)
- `src/ocr`: OCR và tập cặp ảnh–văn bản (Đạt)
- `app/`: web app FastAPI + Gradio, deploy Render (Phước); URL, cách chạy local và deploy ở [app/README.md](app/README.md)
- `reports/progress1/`: hình, bảng, `results.csv` (mỗi lần chạy một dòng)
