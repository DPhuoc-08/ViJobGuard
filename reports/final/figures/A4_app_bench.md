# A4: app latency and memory — số đo trước A5 (Render 08/12 và Azure 20/12)

> **Lưu ý:** Toàn bộ số liệu trong bảng này là **số đo trước A5** (mô hình `b8_lr`, chưa phải bản deploy cuối #220 với `b8_lr_mix`). Số chính thức cho báo cáo cuối kỳ sẽ lấy từ lượt đo lại trên bản deploy cuối (#220).

## Azure Container Apps (trước A5, bản có OCR, 2026-12-20T11:10+07:00)

- Target: public URL (`https://vijobguard.agreeablemeadow-f880f696.eastasia.azurecontainerapps.io`)
- Model: `b8_lr`, sha256 `cf053aa1a623234712bd8d88c7ac63768a654f8f105974bf8ec5303ba5204044`
- Client: Windows 10, Python 3.11.0
- First call (GET /health): 11.65 s (after the app slept: wake-up time)
- Second call (GET /health, warm): 0.14 s
- Each text: 1 warm-up call, then n sequential POST /predict calls; p50/p95 by nearest rank, measured at the client (network included).

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 130 | 142 | 172 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 126 | 144 | 183 |
| long (100 paragraphs) | 19900 | 30 | 0 | 160 | 173 | 174 |

### Image flow (POST /ocr, raw bytes)
- First /ocr call (separate from runs below, includes lazy OCR model load if cold): 7.65 s, status 200

| Image | Size (KB) | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| blank_png (800x600 white PNG (detection only)) | 1.2 | 5 | 0 | 477 | 490 | 490 |
| text_png (900x260 synthetic 3-line Vietnamese PNG) | 18.8 | 5 | 0 | 2041 | 2078 | 2078 |

## Render free (trước A5, bản A1 không cài OCR, 2026-12-08T21:29+07:00)

- Target: public URL (`https://vijobguard.onrender.com`)
- Model: `b8_lr`, sha256 `cf053aa1a623234712bd8d88c7ac63768a654f8f105974bf8ec5303ba5204044`
- Client: Windows 11, Python 3.12.16
- First call (GET /health): 0.29 s
- Each text: 1 warm-up call, then n sequential POST /predict calls; p50/p95 by nearest rank, measured at the client (network included).

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 920 | 6236 | 15562 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 879 | 4880 | 15609 |
| long (100 paragraphs) | 19900 | 30 | 0 | 621 | 7929 | 14498 |

Image flow: not measured (the app has no image endpoint yet, A2 #217 / A6 #221).

## Local run (same pinned app requirements, for memory)

- Target: local uvicorn (`http://127.0.0.1:50408`)
- Model: `b8_lr`, sha256 `a1a2bed020c549c742fdbaf7bcc45509114727e813593e2fc44562da0c94b76e`
- Client: Windows 11, Python 3.12.16
- First call (GET /health): 0.00 s
- Each text: 1 warm-up call, then n sequential POST /predict calls; p50/p95 by nearest rank, measured at the client (network included).

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 4 | 19 | 24 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 5 | 19 | 23 |
| long (100 paragraphs) | 19900 | 30 | 0 | 14 | 25 | 26 |

| Memory (local process + children) | MiB |
|---|---|
| Startup time to first /health 200 | 10.0 s |
| RSS idle after startup | 225 |
| Peak RSS during the benchmark | 227 |

Image flow: not measured (the app has no image endpoint yet, A2 #217 / A6 #221).
## Ghi chú (Hiệp, cập nhật 20/12)

- **Đây là các lượt đo trước A5** (mô hình `b8_lr`): lượt 08/12 trên Render free 512 MB (không có OCR) và lượt 20/12 trên Azure Container Apps 4 GiB (có OCR). Issue #219 yêu cầu chạy lại toàn bộ trên bản deploy cuối (A5 #220, `b8_lr_mix`); số chính thức cho báo cáo sẽ lấy từ lượt đo đó.
- **Thức dậy sau khi ngủ:**
  - Azure (20/12, app đang ngủ): `GET /health` đầu tiên mất **11,65 s** (lần hai 0,14 s; khớp mức 13,2 s Phước đo tối 19/12). Lần gọi `POST /ocr` đầu tiên sau khi thức (gồm bước nạp mô hình OCR lười) mất **7,65 s**.
  - Render (08/12): lần gọi `GET /health` đầu tiên khi app đang ngủ mất **53 s** (đo bằng `time curl`); lần trong bảng 08/12 là lúc app đã thức (0,29 s).
- **Độ trễ văn bản (`/predict`):** trên Azure p50 126–160 ms, p95 142–173 ms (ổn định hơn nhiều so với Render free p50 621–920 ms, p95 4,9–7,9 s). Cùng mô hình chạy ở máy chỉ mất p50 4–14 ms, p95 ≤ 25 ms, nên phần lớn độ trễ vẫn là mạng. Đo từ máy của Hiệp, một lượt; mạng của người dùng khác sẽ cho số khác.
- **Độ trễ luồng ảnh (`/ocr`, byte thô):** sau lần nạp đầu 7,65 s, ảnh trắng `blank_png` (chỉ chạy bước phát hiện vùng chữ) có p50 0,48 s (p95 0,49 s); ảnh mẫu 3 dòng chữ tiếng Việt `text_png` (cả phát hiện và nhận dạng VietOCR) có p50 2,04 s (p95 2,08 s), 0 lỗi. Ảnh chụp màn hình thực tế nhiều dòng hơn sẽ chậm hơn đáng kể.
- **RAM:** tiến trình app `b8_lr` không OCR ở máy dùng 225 MiB lúc rảnh, cao nhất 227 MiB (đo trên Windows). Trên Azure Container Apps (có OCR, cấp 4 GiB), Azure Monitor ghi nhận đỉnh khoảng 1,55 GB (Phước đo 19/12); sẽ kiểm lại trên bản deploy cuối (#220).
- **Ca kiểm (`qa/app_cases.yaml`):** 18/18 ca (14 ca văn bản + 4 ca ảnh gửi byte thô tới `/ocr`) đều PASS trên URL Azure (`mech_check --only app`: FAIL 0, UNVERIFIED 0, PASS 1).

Tái tạo: `python -m qa.scripts.app_bench --n 30 --ocr-n 5 --ocr-timeout 180` (URL công khai) và `python -m qa.scripts.app_bench --local --n 30` (cần `models/b8_lr/` từ `python -m app.export_model` và `psutil`).
