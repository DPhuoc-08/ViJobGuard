# A4: Kiểm thử ca biên, độ trễ và bộ nhớ ứng dụng (bản triển khai cuối 28–29/12/2026)

Số liệu chính thức cho mục 9.2 của báo cáo cuối kỳ, đo trên bản triển khai cuối (#220, mô hình `b8_lr` xuất từ file đóng băng G4, `source_sha256` = `4d7d868f63580a2417d5b096cdf0921fa1e17467a6ff54b0c6700b9f3fb21ff9`, `model_sha256` = `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0`, ảnh Docker `vijobguard-ocr:20261228`). Thời gian thức dậy từ 0 bản chạy trên bản cuối do Phước đo bổ sung ngày 29/12/2026; bộ nhớ trên Azure lấy từ Azure Monitor (`WorkingSetBytes`) của bản 28/12/2026. Các lượt đo đối chứng trước đó (máy cục bộ ngày 08/12/2026 với `a1a2bed0…`, Azure ngày 20/12/2026 với `cf053aa1…`, Render ngày 08/12/2026) được ghi rõ ngày, mã file và cách kết nối ở mục 3–4.

## 1. Bản triển khai cuối — Azure Container Apps (có OCR, 28–29/12/2026)

- Target: public URL (`https://vijobguard.agreeablemeadow-f880f696.eastasia.azurecontainerapps.io`, 2 vCPU, 4 GiB RAM, 0–1 replica)
- Model: `b8_lr`, sha256 `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0`
- Kiểm thử ca biên (`python -m qa.scripts.mech_check --only app`, 2026-12-28T21:52+07:00): **18/18 ca PASS** (`FAIL 0, UNVERIFIED 0, PASS 1`), khớp xác nhận độc lập cùng ngày của Phước (20:34) và Khang (20:48, 21:08).
- Đo độ trễ lúc đang thức (2026-12-28T21:57+07:00): Client Windows 10, Python 3.11.0, dùng HTTP/1.1 keep-alive (chưa đếm số lần tự nối lại ở bản script tại thời điểm chạy; xem phần Giới hạn). Dịch vụ đang thức sau lượt kiểm thử trước đó (`GET /health` đầu 0,40 s gồm bắt tay TLS, lần hai 0,07 s; `POST /ocr` đầu 0,59 s khi mô hình OCR đã nạp sẵn).
- Đo thời gian thức dậy từ trạng thái ngủ (2026-12-29T08:42+07:00, Phước chạy khi Azure đang ở 0 bản chạy, xác nhận qua `az containerapp replica list` và chỉ số `Replicas`): Client macOS (Darwin 25.6.0), Python 3.12.12, lệnh `python -m qa.scripts.app_bench --n 1 --ocr-n 1 --ocr-timeout 180` bằng script trên `main` (kết nối mới mỗi lượt, giống cách đo ngày 20/12/2026). Lượt này chỉ gọi 1 lần mỗi loại văn bản nên không dùng cho bảng độ trễ p50/p95.

### Tóm tắt kiểm thử ca biên

| Hạng mục | Giá trị | Ghi chú |
|---|---:|---|
| Tổng số ca kiểm biên (`qa/app_cases.yaml`) | 18 | 18/18 PASS trên Azure (28/12/2026) |
| Ca sức khỏe (`/health`) | 1 | HTTP 200 |
| Ca văn bản (`/predict`) | 13 | 5 ca hợp lệ + 8 ca lỗi/giới hạn (rỗng, khoảng trắng, chỉ biểu tượng cảm xúc → 422, chỉ HTML, thiếu/thừa/sai kiểu trường, > 50000 ký tự → 413) |
| Ca ảnh (`/ocr`, byte thô) | 4 | sai định dạng (422), > 25000000 điểm ảnh (422), > 20 MB (413), ảnh trắng không chữ (200) |

### Thời gian thức dậy từ 0 bản chạy và trạng thái đã thức (Azure 2 vCPU / 4 GiB)

| Phép đo | Bản cuối — từ ngủ (29/12/2026) | Bản trước — từ ngủ (20/12/2026) | Bản cuối — đã thức (28/12/2026) |
|---|---:|---:|---:|
| `GET /health` lần đầu (s) | 17.64 | 11.65 | 0.40 |
| `GET /health` lần hai (s) | 0.22 | 0.14 | 0.07 |
| `POST /ocr` lần đầu (s, gồm nạp OCR khi ngủ) | 9.41 | 7.65 | 0.59 |

- Khoảng thức dậy `GET /health` qua hai lần đo đơn lẻ (hai máy, hai đường mạng khác nhau): khoảng **12–18 giây** (lần gọi `/ocr` đầu tiên gồm nạp hai mô hình OCR: khoảng **7.65–9.41 giây**). Không kết luận bản cuối khởi động chậm hơn bản trước vì mỗi bên chỉ có một lượt đo từ hai môi trường mạng khác nhau.

| Tóm tắt khoảng thức dậy (2 lượt đo đơn lẻ 20/12 và 29/12) | Cận dưới (s) | Cận trên (s) |
|---|---:|---:|
| `GET /health` sau khi ngủ (làm tròn nguyên giây) | 12 | 18 |
| `POST /ocr` đầu tiên gồm nạp OCR | 7.65 | 9.41 |

### Độ trễ phân loại văn bản (`POST /predict`, 28/12/2026, HTTP/1.1 keep-alive, phía máy gọi gồm mạng)

- Each text: 1 warm-up call, then n sequential POST /predict calls; p50/p95 by nearest rank, measured at the client (network included). Lượt 28/12 chạy trước khi bổ sung bộ đếm `Reconnects`, nên cột `Errors` chỉ tính phản hồi HTTP khác 200 (chưa rõ số lần tự nối lại nếu có).

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 55 | 98 | 217 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 84 | 172 | 389 |
| long (100 paragraphs) | 19900 | 30 | 0 | 73 | 80 | 112 |

### Độ trễ luồng ảnh (`POST /ocr`, 28/12/2026, byte thô, OCR đã nạp sẵn)

| Image | Size (KB) | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| blank_png (800x600 white PNG (detection only)) | 1.2 | 5 | 0 | 483 | 508 | 508 |
| text_png (900x260 synthetic 3-line Vietnamese PNG) | 18.8 | 5 | 0 | 2493 | 2619 | 2619 |

### Bộ nhớ trên Azure Container Apps (`WorkingSetBytes`, bản cuối 28/12/2026)

| Giai đoạn quan sát trên Azure Monitor (giá trị lớn nhất theo phút) | GB | MiB | Ghi chú |
|---|---:|---:|---|
| 20:39 (gửi 3 ảnh tự soạn đồng thời, 2 ảnh được xử lý) | 1.50 | 1431 | Ảnh thử chỉ có vài dòng chữ; chưa phải mức tối đa có thể gặp |
| 21:50–22:10 (lượt kiểm 18 ca biên và đo độ trễ tuần tự) | 1.40 | 1333 | Trong giới hạn cấp phát 4 GiB của Azure Container Apps |

## 2. Bản dự phòng chỉ văn bản — Render free (2026-12-28T21:57+07:00)

- Target: public URL (`https://vijobguard.onrender.com`, gói miễn phí 512 MB, không cài OCR)
- Model: `b8_lr`, sha256 `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0`
- Client: Windows 10, Python 3.11.0 (HTTP/1.1 keep-alive, chưa đếm số lần tự nối lại)
- First call (GET /health, warm): 0.23 s; second call: 0.06 s
- Ca kiểm (`mech_check --only app` do Khang chạy 28/12): 16/18 ca qua (toàn bộ 14 ca sức khỏe + văn bản đều đạt; 2 ca ảnh thất bại đúng thiết kế/giới hạn gói không OCR: `image-no-text` trả 503, `image-too-large-file` quá thời gian khi tải tệp > 20 MiB).

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 66 | 85 | 87 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 63 | 76 | 80 |
| long (100 paragraphs) | 19900 | 30 | 0 | 82 | 100 | 112 |

## 3. Số đo đối chứng trên máy cá nhân (08/12/2026, bản chỉ văn bản, kết nối mới mỗi lượt)

- Ngày đo: **2026-12-08** (giữ từ commit `5d3a66a`, chưa đo lại cục bộ với file `a8de08dc…` do máy cục bộ không cấu hình `HF_TOKEN` để kéo file từ kho riêng tư).
- Target: local uvicorn (`http://127.0.0.1:50408`)
- Model: `b8_lr` cùng cấu hình TF-IDF + LR xuất trước bản đóng băng, sha256 `a1a2bed020c549c742fdbaf7bcc45509114727e813593e2fc44562da0c94b76e` (không phải file `a8de08dc…` của bản triển khai cuối).
- Client: Windows 11, Python 3.12.16 (**mở kết nối HTTP mới cho mỗi lượt gọi**, trước khi script chuyển sang HTTP/1.1 keep-alive).
- First call (GET /health): 0.00 s

| Text | Characters | n | Errors | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| short (1 paragraph) | 199 | 30 | 0 | 4 | 19 | 24 |
| medium (10 paragraphs) | 1990 | 30 | 0 | 5 | 19 | 23 |
| long (100 paragraphs) | 19900 | 30 | 0 | 14 | 25 | 26 |

| Memory (local process + children, 08/12/2026, `a1a2bed0…`) | MiB |
|---|---|
| Startup time to first /health 200 | 10.0 s |
| RSS idle after startup | 225 |
| Peak RSS during the benchmark | 227 |

- Bộ nhớ cục bộ khi kèm OCR (đo riêng ở mục 9.1 với 4 ảnh chụp tin thật đã che thông tin cá nhân): cao nhất khoảng **1,5 GiB**, lớn hơn mức 512 MB của Render free và nằm trong giới hạn 4 GiB của Azure Container Apps.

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

## Ghi chú (Hiệp, cập nhật 29/12/2026)

- **Bản triển khai cuối:** đo tối 28/12/2026 trên đúng file `b8_lr` xuất từ bản đóng băng (`a8de08dc…`). Độ trễ văn bản trên Azure (p50 55–84 ms, p95 80–172 ms) và Render (p50 63–82 ms, p95 76–100 ms) gần như nhau khi dịch vụ đã thức, dùng kết nối HTTP/1.1 giữ sống (keep-alive) để loại bỏ bắt tay TLS lặp lại. So với lượt đối chứng chạy máy cục bộ ngày 08/12/2026 (`a1a2bed0…`, kết nối mới mỗi lượt, p50 4–14 ms, p95 19–25 ms), kết quả gợi ý phần lớn thời gian ở luồng văn bản nằm ở đường truyền mạng (lưu ý CPU máy cục bộ khác với Azure).
- **Bộ đếm nối lại:** `qa/scripts/app_bench.py` đã bổ sung cột `Reconnects` đếm số lần tự mở lại kết nối khi keep-alive bị ngắt; riêng lượt đo tối 28/12 chạy trước khi có bộ đếm này nên không ghi lại số lần tự nối lại (nếu có).
- **Độ trễ ảnh (`/ocr`):** sau khi mô hình OCR đã nạp sẵn, ảnh trắng `blank_png` (chỉ phát hiện vùng chữ) có p50 483 ms (p95 508 ms), ảnh mẫu ba dòng tiếng Việt `text_png` (phát hiện + nhận dạng VietOCR) có p50 2.493 ms (p95 2.619 ms), 0 lỗi HTTP. Ảnh chụp màn hình tin tuyển dụng thực tế nhiều dòng chữ sẽ mất thời gian lâu hơn.
- **Tái tạo:** `python -m qa.scripts.mech_check --only app` (18 ca biên), `python -m qa.scripts.app_bench --n 30 --ocr-n 5 --ocr-timeout 180` (Azure), `python -m qa.scripts.app_bench --url https://vijobguard.onrender.com --n 30 --ocr-n 0` (Render), `python -m qa.scripts.app_bench --local --n 30` (đo RAM cục bộ).
