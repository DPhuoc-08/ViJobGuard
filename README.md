# ViJobGuard

Phân loại tin tuyển dụng tiếng Việt thành CLEAN / WARNING / SEEDING trên dữ liệu ViReCAX (CSC14005, HCMUS).

## Dùng thử ứng dụng

| Bản | Địa chỉ | Dán văn bản | Đọc ảnh |
|---|---|---|---|
| **Azure (bản chính)** | <https://vijobguard.agreeablemeadow-f880f696.eastasia.azurecontainerapps.io/ui> | Có | Có |
| Render (bản dự phòng) | <https://vijobguard.onrender.com/ui> | Có | Không, vì gói miễn phí chỉ có 512 MB bộ nhớ |

Hai bản chạy cùng một mô hình và tự tắt khi không có người dùng, nên lần mở đầu phải chờ. Ảnh đầu tiên cũng lâu hơn các ảnh sau. Nhãn chỉ để hỗ trợ người đọc: tin được gán CLEAN chưa chắc đã an toàn.

Cách chạy trên máy và cách triển khai: [app/README.md](app/README.md).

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

**Tái lập từng số trong báo cáo** (thứ tự lệnh, lệnh nào cần GPU hay dữ liệu gốc, kết quả chạy thử trên bản checkout sạch) và **đóng ZIP nộp bài**: [docs/reproduce.md](docs/reproduce.md).

## Cấu trúc

- `src/data`: đọc, làm sạch, khử trùng lặp, chia tập (Phước)
- `src/eda`: thống kê mô tả, khám phá dữ liệu và độ dài văn bản
- `src/eval`, `src/models`: đánh giá, khóa tập test (`lock.py`), hiệu chuẩn, baseline (Hiệp), PhoBERT và mô hình kết hợp (Khang)
- `src/features`: đặc trưng rủi ro `risk.py` (Phúc, Hiệp; đặc tả ở [docs/feature_spec.md](docs/feature_spec.md)), lương (Hiệp), chữ che giấu (Đạt)
- `src/prep`: tách từ VnCoreNLP (Khang)
- `src/ocr`: OCR và tập cặp ảnh–văn bản (Đạt)
- `app/`: web app FastAPI + Gradio, deploy Render và Azure Container Apps (Phước); URL, cách chạy local và deploy ở [app/README.md](app/README.md)
- `scripts/`: script chạy trên Kaggle, đóng gói ZIP nộp bài (`make_zip.py`), deploy Azure và rà dữ liệu
- `qa/`: tiêu chí chấm, bộ kiểm cơ học (`mech_check.py`), ca biên và đo độ trễ app (`app_cases.yaml`, `app_bench.py`)
- `docs/`: thẻ dữ liệu, thẻ mô hình, hướng dẫn tái lập ([docs/reproduce.md](docs/reproduce.md)), ghi chú OCR và vấn đáp (`docs/viva/`)
- `reports/progress1/`, `reports/progress2/`, `reports/final/`: hình, bảng, `results.csv`, `registry.csv`, `facts.yaml` và bản thảo báo cáo

## App OCR (#117)

`src.ocr.pipeline.ocr_image(image_bytes)` returns `text`, `lines: [{text, conf}]`
and `mean_conf`, using the shared PP-OCRv5 mobile detector + VietOCR
`vgg_transformer` engine. Set `VIJOBGUARD_OCR_MODELS_DIR` to your local prepared
assets before the first call; models are loaded lazily and reused on CPU.
Catch `OCRInputError` for bad/oversized images and `OCRRuntimeError` for runtime
failures. Defaults: 20 MiB encoded, 25M decoded pixels, 32,768 pixels per axis.
See [OCR app usage, validation and reproducible CPU measurements](docs/ocr_notes.md#app-api-and-cpu-benchmark-117).

Measured on an i5-11400H CPU (Torch/Paddle one thread, MKL-DNN off, batch 8):
three real images averaged **24.30 s/image**, three synthetic dataset images
**11.72 s/image** (three warm calls each). Fresh-process model loading took
**5.36 s**, then first generated-image inference **0.67 s**. Cumulative process
peak RSS was **1,327.8 MiB**, measured with Linux `ru_maxrss`, reached during
model loading. OS file caches were warm; see the notes for CPU seconds, sample
counts, runtime versions, measurement limits and full-suite environment failures.
