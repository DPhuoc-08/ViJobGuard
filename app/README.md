# App ViJobGuard (#115, A1)

FastAPI + giao diện Gradio gắn vào cùng app, chạy bằng Docker. Bản chính có đọc ảnh chạy trên Azure Container Apps; bản dự phòng chỉ xử lý văn bản chạy trên Render (gói free). Trọng số nằm ở repo private trên Hugging Face Hub.

- **URL chính (Azure, có đọc ảnh):** https://vijobguard.agreeablemeadow-f880f696.eastasia.azurecontainerapps.io (giao diện `/ui`; tự tắt khi không có người dùng, lần mở đầu chờ khoảng 12–18 giây theo hai lần đo 20/12 và 29/12/2026)
- **URL dự phòng (Render, chỉ văn bản):** https://vijobguard.onrender.com (gói free ngủ sau 15 phút, lần mở đầu chờ khoảng 1 phút; `/ocr` trả 503)
- Giao diện `/ui` · Tài liệu API `/docs` · Trạng thái `/health`
- Mô hình: `b8_lr`, TF-IDF âm tiết 1–2gram + LR `class_weight=balanced` (cấu hình B8), xuất từ file đóng băng đã chấm trên test (#220). `/health` của cả hai nơi phải trả cùng `model_sha256`.
- Trước buổi trình diễn: làm theo [docs/demo_checklist.md](../docs/demo_checklist.md).

## API

| Phương thức | Đường dẫn | Vào | Ra |
|---|---|---|---|
| POST | `/ocr` | Dữ liệu nhị phân của một ảnh | `text`, `mean_conf`, `model_id`, `threshold`, `needs_review` |
| GET | `/health` | | `{"status": "ok", "model_id", "model_sha256"}` |
| POST | `/explain` | `{"text": "<toàn bộ tin>"}` | `{"signals": [{"signal", "title", "quotes", "advice", "source", "url"}]}` |
| POST | `/predict` | `{"text": "<toàn bộ tin>"}` | `{"label": "clean"\|"warning"\|"seeding", "probs": {...}}` |

Lỗi đầu vào: thiếu trường `text`, có trường lạ, chuỗi rỗng, hoặc chỉ có emoji/khoảng trắng → **422**; dài hơn 50.000 ký tự → **413**. Thông báo lỗi ở trường `detail`.

## Giao diện `/ui` (A2, #217)

- **Luồng ảnh:** tải hoặc dán ảnh → OCR bằng cùng hàm `transcribe()` với `POST /ocr` → văn bản vào ô sửa được → người dùng sửa rồi bấm **Phân loại**. App không tự phân loại từ ảnh. Khi OCR lỗi (410, 413, 422, 503), giao diện báo bằng tiếng Việt và giữ nguyên văn bản đang có; luồng văn bản vẫn dùng được. `POST /ocr` nhận tối đa 2 yêu cầu cùng lúc, yêu cầu thêm nhận 429.
- **Khuyến nghị rà soát P1:** chỉ hiện khi `model_id` đang phục vụ có T và τ trong [p1_thresholds.yaml](../reports/progress2/p1_thresholds.yaml); độ chắc sau hiệu chuẩn nhỏ hơn τ thì nhắc xem lại. Mô hình chưa có ngưỡng thì không hiện gì và không mượn ngưỡng của mô hình khác. Với `b8_lr`, ngưỡng chọn trên OOF dạng có cấu trúc, nên tỉ lệ bị nhắc trên văn bản tự do có thể khác ngân sách 20%. `POST /predict` không đổi.
- **`b8_lr_mix`:** đã có ngưỡng P1 (chọn trên OOF gộp page + post) nhưng chưa có ngưỡng O4, nên khi phục vụ mô hình này, đọc ảnh báo không dùng được cho đến khi có ngưỡng đăng ký.
- **Điểm nên tự kiểm tra (#218):** sau khi phân loại, giao diện liệt kê các dấu hiệu tìm bằng luật ([explain.py](explain.py)), mỗi dấu hiệu kèm câu trích từ chính văn bản người dùng, gợi ý xác minh và nguồn. Lớp này tách riêng với mô hình: không đổi nhãn và không giải thích vì sao mô hình chọn nhãn. Bảng khuyến nghị: [docs/explanation_advice.md](../docs/explanation_advice.md), sinh từ [advice.yaml](advice.yaml) bằng `python -m app.explain`.

## Chạy local

```bash
uv pip install -r requirements-app.txt     # trong .venv của repo (Python 3.12)
python -m app.export_model                 # HUẤN LUYỆN LẠI để thử khi phát triển, không phải file của bản cuối; cần data/splits/v2/; ghi models/b8_lr/ (không commit)
uvicorn app.main:app --port 7860           # mở http://127.0.0.1:7860
python -m qa.scripts.mech_check --only app --app-url http://127.0.0.1:7860
pytest tests/test_app.py
```

Không có `data/` thì đặt `HF_MODEL_REPO=vijobguard/vijobguard-models` và `HF_TOKEN=<token đọc>`; app tải mô hình từ repo private. App ưu tiên thư mục `models/b8_lr/` nếu có, nên muốn chạy đúng mô hình của bản cuối thì thư mục này phải trống hoặc chứa đúng file tải từ repo model.

## OCR trên CPU (#221, tùy chọn)

Endpoint nhận trực tiếp byte ảnh, không bọc JSON hoặc multipart. Chỉ dùng ảnh đã che thông tin cá nhân. Sau khi chạy lệnh xuất mô hình ở trên, dùng môi trường Python 3.12 riêng cho app kèm OCR, với đủ RAM và trọng số cục bộ.

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements-app.txt -r requirements-ocr.txt
python -m src.ocr.prepare_models
uvicorn app.main:app --port 7860 --workers 1
# Từ terminal khác
curl --fail-with-body -H 'Content-Type: application/octet-stream' --data-binary @masked.png http://127.0.0.1:7860/ocr
```

Có thể đặt `VIJOBGUARD_OCR_MODELS_DIR` tới thư mục đã chuẩn bị và `VIJOBGUARD_OCR_CACHE_DIR` tới thư mục cache ghi được. Engine chỉ nạp khi ảnh hợp lệ đầu tiên đến. Docker mặc định cho Render A1 chỉ cài phụ thuộc văn bản. Khi thiếu engine, trọng số hoặc ngưỡng cho mô hình đang phục vụ, OCR trả **503**, còn `/predict` vẫn dùng được. Ảnh vượt 20 MiB trả **413**. Ảnh rỗng, hỏng, nhiều khung, ngoài PNG/JPEG/WebP/BMP, quá 25 triệu pixel hoặc cạnh quá 32.768 pixel trả **422**.

`mean_conf` là trung bình điểm các dòng có điểm. Dùng đúng ngưỡng O4 của `model_id` trong [manifest B21](../reports/progress2/b21_selection_manifest.json), chọn trên nửa chọn của ảnh thật. Điểm thiếu hoặc nhỏ hơn ngưỡng bật `needs_review`. Khi bằng ngưỡng thì không bật. Đây là lời nhắc kiểm tra bản chép, độc lập với độ chắc phân loại P1. Giao diện hiển thị văn bản để người dùng sửa rồi mới phân loại. Không tự gán nhãn cho ảnh.

### Đo thử để chọn máy chạy A2

CPU i5-11400H, một tiến trình FastAPI với B8 LR, PaddleOCR 3.7.0 và VietOCR 0.3.13, một luồng cho mỗi engine. Gọi tuần tự bằng FastAPI TestClient trên bốn PNG đã che `real_001` đến `real_004` trong thư mục `redacted`. Đo bằng `perf_counter` quanh mỗi POST, không tính đọc file và truyền qua mạng. Thời gian lần đầu gồm nạp OCR là **20,72 giây**. Ba lần sau lần lượt **15,66 / 39,14 / 7,12 giây**. Cả bốn trả 200 và có văn bản, ba ảnh đầu được đề nghị rà soát.

Đỉnh RSS của cả tiến trình Linux (`ru_maxrss / 1024`) tăng từ **237,0 MiB** sau khi nạp LR lên **1.499,1 MiB** sau bốn ảnh. Gói 512 MB không đủ. Mẫu nhỏ này chưa đo tải đồng thời, ảnh lớn nhất hay mô hình PhoBERT. Cần đo lại khi chốt cấu hình triển khai.

## Deploy lên Render (gói free, dự phòng)

Hugging Face Spaces chạy Docker/Gradio trên CPU miễn phí nay cần gói PRO (lỗi 402 ngày 18/11/2026), nên bản đầu tiên của app chạy trên Render; nay Render là bản dự phòng chỉ xử lý văn bản, vì không đủ bộ nhớ cho OCR. Gói free: 512 MB RAM (app dùng khoảng 220 MB), **ngủ sau 15 phút không có truy cập**, lần gọi đầu sau đó mất khoảng 1 phút. Trước buổi demo, mở `/health` trước vài phút.

Trọng số **chỉ** ở repo model private (docs/data_card.md, mục "Mô hình đã huấn luyện và app công khai"); ảnh Docker chỉ chứa code (Dockerfile chép đúng các file liệt kê, kèm `.dockerignore`). App tải mô hình lúc khởi động.

1. `hf auth login` bằng token có quyền write (chạy trong terminal của bạn; token không đưa vào chat hay repo).
2. Repo model đã có `b8_lr/` của bản cuối thì **bỏ qua bước này**. Mỗi lần xuất cho một `sha256` khác, đẩy lại sẽ làm mã trên app lệch với báo cáo. Chỉ khi dựng kho mới: `python -m app.export_model --from-joblib checkpoints/b8_lr.joblib --model-id b8_lr --push <repo>` (script tạo repo **private** nếu chưa có và từ chối nếu repo không private). Không bỏ `--from-joblib`: thiếu cờ này script huấn luyện lại.
3. Tạo token **fine-grained chỉ đọc** repo ở bước 2.
4. render.com → New → **Blueprint** → chọn repo GitHub này (cấp quyền cho Render GitHub App) → Render đọc `render.yaml`, hỏi giá trị `HF_TOKEN`: dán token ở bước 3. Trong Settings của service, đặt **Branch** là `main`; nếu còn gắn nhánh cũ, Render sẽ build mã cũ (gặp ngày 28/12/2026).
5. Đợi build xong, mở `https://<tên service>.onrender.com/health`.
6. Chạy `python -m qa.scripts.mech_check --only app --app-url https://<tên service>.onrender.com`. Bản này không cài OCR, nên các ca đọc ảnh không áp dụng.

Bản đang chạy: `MODEL_ID` không đặt trong `render.yaml` nên dùng mặc định `b8_lr`. Render chỉ tải file mô hình mới khi khởi động lại. Service gắn nhánh `main`, nên mỗi lần merge vào `main` có thể làm Render build lại.

Chạy ảnh Docker ở máy: `docker build -t vijobguard . && docker run -p 7860:7860 -e HF_MODEL_REPO=vijobguard/vijobguard-models -e HF_TOKEN=<token đọc> vijobguard`.

`/health` trả `model_sha256`; số này phải trùng `sha256` trong `meta.json` trên repo model. Mã của file đóng băng (G4) nằm ở `source_sha256` trong cùng file.

## Deploy bản có OCR lên Azure Container Apps (bản chính)

Bản này dùng `Dockerfile.ocr`, cấu hình 2 vCPU và 4 GiB RAM, tự tắt khi không có người dùng. Lệnh build, push và deploy nằm ở đầu `scripts/deploy_azure.sh`:

```bash
bash scripts/deploy_azure.sh <tag>                       # đổi ảnh, giữ nguyên token và mô hình đang chạy
MODEL_ID=b8_lr_mix bash scripts/deploy_azure.sh <tag>    # đổi mô hình, sau khi mô hình có trên repo model
```

- Script chỉ hỏi `HF_TOKEN` (chỉ đọc) ở lần tạo app đầu tiên và không hiện khi gõ. Token lưu thành secret trên Azure, không ghi ra file.
- Build phải có `--provenance=false --sbom=false`. Thiếu hai cờ này, Azure Container Apps Express báo "Authentication failed" khi kéo ảnh dù quyền đúng.
- Biến môi trường trên Azure: `HF_MODEL_REPO`, `MODEL_ID` và secret `HF_TOKEN` (chỉ đọc). Không ghi giá trị token vào repo.
- Sau khi deploy, script chỉ so `model_id`, mà bản cũ có thể cùng `model_id`. Phải tự so `model_sha256` ở `/health` với `sha256` trong `meta.json` trên repo model, gọi thử một chức năng mới của ảnh, rồi chạy `python -m qa.scripts.mech_check --only app`.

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

**Hash mô hình:** mỗi lần chạy `export_model` cho file `model.joblib` có sha256 khác (xác suất giống hệt). Hash trong `meta.json` là của đúng file đã tải lên repo private; từ khi đóng băng (G4), chỉ xuất bằng `--from-joblib` từ file đóng băng, không huấn luyện lại.

**Mô hình của app cuối kỳ: `b8_lr` xuất từ file đóng băng (#220).** Không fit lại. File nguồn là `b8_lr.joblib` đã chấm trên test (SHA-256 `4d7d868f…1ff9`, ghi trong [freeze_manifest.yaml](../reports/progress2/freeze_manifest.yaml) và `KNOWN_SHA256` của `app/export_model.py`):

```bash
python -m app.export_model --from-joblib checkpoints/b8_lr.joblib --model-id b8_lr   # ghi models/b8_lr/
python -m app.export_model --from-joblib checkpoints/b8_lr.joblib --model-id b8_lr --push vijobguard/vijobguard-models
```

**Lệnh `--push` đã chạy ngày 28/12/2026, không chạy lại.** Mỗi lần xuất cho một `sha256` khác, nên đẩy lại sẽ làm mã ở `/health` lệch với báo cáo.

Theo luật chọn của A2 (#217), bản được chọn là `b8_lr_mix` (cùng cấu hình B8, học trên train trộn ba dạng, file nguồn `e27388a8…294d`). Bản này đã có trên repo model nhưng chưa được phục vụ vì chưa có ngưỡng O4 cho luồng ảnh. Khi có ngưỡng, đổi bằng `MODEL_ID=b8_lr_mix`.

Script dừng nếu hash file nguồn sai. Nó tách bước TF-IDF + LR ra pipeline nhận `list[str]` (ảnh Docker không có `src/models/`), kiểm xác suất trùng file nguồn trên văn bản train (lệch ≤ 1e-12), rồi ghi `meta.json` có `source_sha256` (file đóng băng) và `sha256` (file `model.joblib` app tải). App chọn mô hình bằng biến môi trường `MODEL_ID`, mặc định `b8_lr`.

## Quyền riêng tư

- Không ghi log nội dung người dùng nhập (log của uvicorn chỉ có đường dẫn và mã trạng thái), không ghi file.
- Ảnh gửi tới `POST /ocr` chỉ nằm trong RAM. Ảnh tải ở `/ui` được Gradio ghi ra thư mục tạm riêng của tiến trình; app xóa ngay sau khi đọc vào RAM, trước khi chạy OCR. Ảnh bị bỏ lại (đóng trang, mất mạng giữa chừng) bị xóa sau khoảng 15 phút; cả thư mục bị xóa khi app dừng bình thường.
- Tắt lịch sử chạy của Gradio (`run_history=False`), vốn mặc định lưu đầu vào và kết quả trong trình duyệt.
- Không trả văn bản ViReCAX. Gradio tắt gửi thống kê (`GRADIO_ANALYTICS_ENABLED=False`).
- Ảnh Docker không chứa dữ liệu hay trọng số (Dockerfile chỉ chép các file liệt kê, kèm `.dockerignore`).
