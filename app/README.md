# App ViJobGuard (#115, A1)

FastAPI + giao diện Gradio gắn vào cùng app, chạy bằng Docker trên Render (gói free). Trọng số nằm ở repo private trên Hugging Face Hub.

- **URL công khai:** https://vijobguard.onrender.com (giao diện `/ui`; gói free ngủ sau 15 phút, lần mở đầu chờ khoảng 1 phút)
- Giao diện `/ui` · Tài liệu API `/docs` · Trạng thái `/health`
- Mô hình bản A1: TF-IDF âm tiết 1–2gram + LR `class_weight=balanced` (cấu hình B8), fit trên train v2. Sau G2 đổi sang mô hình tốt nhất (#130).

## API

| Phương thức | Đường dẫn | Vào | Ra |
|---|---|---|---|
| GET | `/health` | | `{"status": "ok", "model_id", "model_sha256"}` |
| POST | `/predict` | `{"text": "<toàn bộ tin>"}` | `{"label": "clean"\|"warning"\|"seeding", "probs": {...}}` |

Lỗi đầu vào: thiếu trường `text`, có trường lạ, chuỗi rỗng, hoặc chỉ có emoji/khoảng trắng → **422**; dài hơn 50.000 ký tự → **413**. Thông báo lỗi ở trường `detail`.

## Chạy local

```bash
uv pip install -r requirements-app.txt     # trong .venv của repo (Python 3.12)
python -m app.export_model                 # cần data/splits/v2/; ghi models/b8_lr/ (không commit)
uvicorn app.main:app --port 7860           # mở http://127.0.0.1:7860
python -m qa.scripts.mech_check --only app --app-url http://127.0.0.1:7860
pytest tests/test_app.py
```

Không có `data/` thì đặt `HF_MODEL_REPO=<user>/vijobguard-models` và `HF_TOKEN=<token đọc>`; app tải mô hình từ repo private.

## Deploy lên Render (gói free)

Hugging Face Spaces chạy Docker/Gradio trên CPU miễn phí nay cần gói PRO (lỗi 402 ngày 18/11/2026), nên app chạy trên Render. Gói free: 512 MB RAM (app dùng khoảng 220 MB), **ngủ sau 15 phút không có truy cập**, lần gọi đầu sau đó mất khoảng 1 phút. Trước buổi demo, mở `/health` trước vài phút.

Trọng số **chỉ** ở repo model private (docs/data_card.md, mục "Mô hình đã huấn luyện và app công khai"); ảnh Docker chỉ chứa code (Dockerfile chép đúng các file liệt kê, kèm `.dockerignore`). App tải mô hình lúc khởi động.

1. `hf auth login` bằng token có quyền write (chạy trong terminal của bạn; token không đưa vào chat hay repo).
2. `python -m app.export_model --push DPhuoc-08/vijobguard-models`: tạo repo model **private** nếu chưa có rồi tải `b8_lr/` lên (script từ chối nếu repo không private).
3. Tạo token **fine-grained chỉ đọc** repo ở bước 2.
4. render.com → New → **Blueprint** → chọn repo GitHub này (cấp quyền cho Render GitHub App) → Render đọc `render.yaml`, hỏi giá trị `HF_TOKEN`: dán token ở bước 3.
5. Đợi build xong, mở `https://<tên service>.onrender.com/health`.
6. Điền URL vào đầu file này và `base_url` trong `qa/app_cases.yaml`, rồi chạy `python -m qa.scripts.mech_check --only app`.

Chạy ảnh Docker ở máy: `docker build -t vijobguard . && docker run -p 7860:7860 -e HF_MODEL_REPO=DPhuoc-08/vijobguard-models -e HF_TOKEN=<token đọc> vijobguard`.

`/health` trả `model_sha256`; số này phải trùng `sha256` trong `meta.json` của mô hình đã đóng băng (G4).

## Văn bản tự do và dạng đầu vào

Mô hình học trên văn bản ghép bằng `build_text()` ở dạng có cấu trúc (`tiêu đề: … | mô tả: … | điện thoại: (trống)`). Người dùng và OCR đưa vào văn bản tự do, nên app dùng `src.data.clean.preprocess_free_text()` (làm sạch nền + P0), **không** qua `build_text()`. Quy ước và ba dạng đầu vào: plan-to-w10 v4 mục 5, issue #149.

Đo trên train, 5-fold theo `fold` (không dùng val hay test): fit trên dạng có cấu trúc, dự đoán fold giữ lại ở từng dạng.

| Dạng khi dự đoán | Macro F1 OOF | Dự đoán CLEAN / WARNING / SEEDING |
|---|---|---|
| Có cấu trúc (`structured`, đối chứng) | 0,6337 | 0,459 / 0,264 / 0,277 |
| Trang tuyển dụng (`page`) | 0,6154 | 0,484 / 0,196 / 0,320 |
| Bài đăng (`post`, chỉ tiêu đề + mô tả) | 0,5667 | 0,318 / 0,338 / 0,344 |
| Cách sai cũ: cả tin vào trường Mô tả qua `build_text()`, các trường khác `(trống)` | 0,3126 | 0,031 / 0,892 / 0,077 |

Phân bố nhãn thật trên train: 0,433 / 0,328 / 0,239. Tái tạo bằng `python -m app.export_model --check-format`.

**Giới hạn của bản A1:** tin càng ít thông tin (chỉ tiêu đề + mô tả) thì mô hình càng kém; giao diện nhắc người dùng dán đủ tin. Bản huấn luyện trộn nhiều dạng được cân nhắc ở A2.

**Hash mô hình:** mỗi lần chạy `export_model` cho file `model.joblib` có sha256 khác (xác suất giống hệt). Hash trong `meta.json` là của đúng file đã tải lên repo private; sau khi đóng băng (G4) thì không xuất lại.

## Quyền riêng tư

- Không ghi log nội dung người dùng nhập (log của uvicorn chỉ có đường dẫn và mã trạng thái), không ghi file.
- Không trả văn bản ViReCAX. Gradio tắt gửi thống kê (`GRADIO_ANALYTICS_ENABLED=False`).
- Ảnh Docker không chứa dữ liệu hay trọng số (Dockerfile chỉ chép các file liệt kê, kèm `.dockerignore`).
