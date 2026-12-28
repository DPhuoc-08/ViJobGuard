# A4: Kiểm thử ca biên, độ trễ và bộ nhớ ứng dụng (bản triển khai cuối 28/12/2026)

Số liệu chính thức cho mục 9.2 của báo cáo cuối kỳ, đo trên bản triển khai cuối (#220, mô hình `b8_lr` xuất từ file đóng băng G4, `source_sha256` = `4d7d868f63580a2417d5b096cdf0921fa1e17467a6ff54b0c6700b9f3fb21ff9`, `model_sha256` = `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0`, ảnh Docker `vijobguard-ocr:20261228`). Các lượt đo trước A5 (20/12 và 08/12) được giữ ở cuối file để đối chiếu thời gian thức dậy từ trạng thái ngủ và tải trước đó.

## 1. Bản triển khai cuối — Azure Container Apps (có OCR, 2026-12-28T21:57+07:00)

- Target: public URL (`https://vijobguard.agreeablemeadow-f880f696.eastasia.azurecontainerapps.io`, 2 vCPU, 4 GiB RAM, 0–1 replica)
- Model: `b8_lr`, sha256 `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0`
- Client: Windows 10, Python 3.11.0 (HTTP/1.1 keep-alive)
- Kiểm thử ca biên (`python -m qa.scripts.mech_check --only app`, 2026-12-28T21:52+07:00): **18/18 ca PASS** (`FAIL 0, UNVERIFIED 0, PASS 1`), khớp xác nhận độc lập cùng ngày của Phước (20:34) và Khang (20:48, 21:08).
- Trạng thái lúc đo độ trễ: dịch vụ đang ở trạng thái thức sau lượt kiểm thử trước đó (`GET /health` đầu 0,40 s gồm bắt tay TLS, lần hai 0,07 s; `POST /ocr` đầu 0,59 s khi mô hình OCR đã nạp sẵn). Thời gian thức dậy từ trạng thái ngủ tham chiếu lượt đo ngày 20/12 trên cùng cấu hình Azure 2 vCPU / 4 GiB và cùng cấu hình mô hình `b8_lr` (xem mục 4 bên dưới).

### Tóm tắt kiểm thử ca biên và trạng thái khởi động

| Hạng mục | Giá trị | Ghi chú |
|---|---:|---|
| Tổng số ca kiểm biên (`qa/app_cases.yaml`) | 18 | 18/18 PASS trên Azure (28/12/2026) |
| Ca sức khỏe (`/health`) | 1 | HTTP 200 |
| Ca văn bản (`/predict`) | 13 | 5 ca hợp lệ + 8 ca biên lỗi/giới hạn (rỗng, khoảng trắng, HTML, thiếu/thừa/sai kiểu trường, > 50000 ký tự → 413) |
| Ca ảnh (`/ocr`, byte thô) | 4 | sai định dạng (422), > 25000000 điểm ảnh (422), > 20 MB (413), ảnh trắng không chữ (200) |
| `/health` lần đầu (đang thức, gồm TLS) | 0.40 | giây (28/12/2026) |
| `/health` lần hai (đang thức, keep-alive) | 0.07 | giây (28/12/2026) |
| `/ocr` lần đầu (OCR đã nạp sẵn) | 0.59 | giây, HTTP 200 (28/12/2026) |
| `/health` lần đầu sau khi ngủ (tham chiếu 20/12) | 11.65 | giây (cùng cấu hình Azure 2 vCPU / 4 GiB, 0–1 replica) |
| `/ocr` lần đầu sau khi ngủ (tham chiếu 20/12) | 7.65 | giây (gồm nạp lười hai mô hình OCR) |

### Độ trễ phân loại văn bản (`POST /predict`, HTTP/1.1 keep-alive, phía máy gọi gồm mạng)

- Each text: 1 warm-up call, then n sequential POST /predict calls; p50/p95 by nearest rank, measured at the client (network included).

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 55 | 98 | 217 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 84 | 172 | 389 |
| long (100 paragraphs) | 19900 | 30 | 0 | 73 | 80 | 112 |

### Độ trễ luồng ảnh (`POST /ocr`, byte thô, OCR đã nạp sẵn)

| Image | Size (KB) | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| blank_png (800x600 white PNG (detection only)) | 1.2 | 5 | 0 | 483 | 508 | 508 |
| text_png (900x260 synthetic 3-line Vietnamese PNG) | 18.8 | 5 | 0 | 2493 | 2619 | 2619 |

## 2. Bản dự phòng chỉ văn bản — Render free (2026-12-28T21:57+07:00)

- Target: public URL (`https://vijobguard.onrender.com`, gói miễn phí 512 MB, không cài OCR)
- Model: `b8_lr`, sha256 `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0`
- Client: Windows 10, Python 3.11.0 (HTTP/1.1 keep-alive)
- First call (GET /health, warm): 0.23 s; second call: 0.06 s
- Ca kiểm (`mech_check --only app` do Khang chạy 28/12): 16/18 ca qua (toàn bộ 14 ca sức khỏe + văn bản đều đạt; 2 ca ảnh thất bại đúng thiết kế/giới hạn gói không OCR: `image-no-text` trả 503, `image-too-large-file` quá thời gian khi tải tệp > 20 MiB).

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 66 | 85 | 87 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 63 | 76 | 80 |
| long (100 paragraphs) | 19900 | 30 | 0 | 82 | 100 | 112 |

## 3. Chạy trên máy cá nhân (bản chỉ văn bản, để tách thời gian mạng và đo RAM)

- Target: local uvicorn (`http://127.0.0.1:50408`)
- Model: `b8_lr`, sha256 `a1a2bed020c549c742fdbaf7bcc45509114727e813593e2fc44562da0c94b76e`
- Client: Windows 11, Python 3.12.16
- First call (GET /health): 0.00 s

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

- Bộ nhớ khi kèm OCR (đo trên máy cá nhân với 4 ảnh chụp tin thật đã che thông tin cá nhân, mục 9.1): cao nhất khoảng **1,5 GiB** (1.55 GB trên Azure Monitor ngày 19/12), lớn hơn mức 512 MB của Render free và nằm trong giới hạn 4 GiB của Azure Container Apps.

## 4. Lưu trữ các lượt đo trước A5 (để đối chiếu)

### Azure Container Apps (trước A5, 2026-12-20T11:10+07:00, kết nối mới mỗi lượt, bắt đầu từ trạng thái ngủ)

- Target: public URL (`https://vijobguard.agreeablemeadow-f880f696.eastasia.azurecontainerapps.io`)
- Model: `b8_lr`, sha256 `cf053aa1a623234712bd8d88c7ac63768a654f8f105974bf8ec5303ba5204044`
- First call (GET /health, sau khi ngủ): 11.65 s; second call (warm): 0.14 s; first `/ocr` call (gồm nạp OCR): 7.65 s, status 200.

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 130 | 142 | 172 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 126 | 144 | 183 |
| long (100 paragraphs) | 19900 | 30 | 0 | 160 | 173 | 174 |

| Image | Size (KB) | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| blank_png (800x600 white PNG (detection only)) | 1.2 | 5 | 0 | 477 | 490 | 490 |
| text_png (900x260 synthetic 3-line Vietnamese PNG) | 18.8 | 5 | 0 | 2041 | 2078 | 2078 |

### Render free (trước A5, bản A1 không cài OCR, 2026-12-08T21:29+07:00, kết nối mới mỗi lượt)

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 920 | 6236 | 15562 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 879 | 4880 | 15609 |
| long (100 paragraphs) | 19900 | 30 | 0 | 621 | 7929 | 14498 |

## Ghi chú (Hiệp, cập nhật 28/12/2026)

- **Bản triển khai cuối:** đo tối 28/12/2026 trên đúng file `b8_lr` xuất từ bản đóng băng (`a8de08dc…`). Độ trễ văn bản trên Azure (p50 55–84 ms, p95 80–172 ms) và Render (p50 63–82 ms, p95 76–100 ms) dùng kết nối HTTP/1.1 giữ sống (keep-alive), loại bỏ chi phí bắt tay TLS lặp lại nên gần với cách trình duyệt gửi yêu cầu thực tế. So với chạy máy cục bộ (p50 4–14 ms, p95 19–25 ms), phần lớn thời gian vẫn nằm ở đường truyền mạng.
- **Độ trễ ảnh (`/ocr`):** sau khi mô hình OCR đã nạp sẵn, ảnh trắng `blank_png` (chỉ phát hiện vùng chữ) có p50 483 ms (p95 508 ms), ảnh mẫu ba dòng tiếng Việt `text_png` (phát hiện + nhận dạng VietOCR) có p50 2.493 ms (p95 2.619 ms), 0 lỗi. Ảnh chụp màn hình tin tuyển dụng thực tế nhiều dòng chữ sẽ mất thời gian lâu hơn.
- **Tái tạo:** `python -m qa.scripts.mech_check --only app` (18 ca biên), `python -m qa.scripts.app_bench --n 30 --ocr-n 5 --ocr-timeout 180` (Azure), `python -m qa.scripts.app_bench --url https://vijobguard.onrender.com --n 30 --ocr-n 0` (Render), `python -m qa.scripts.app_bench --local --n 30` (đo RAM cục bộ).
