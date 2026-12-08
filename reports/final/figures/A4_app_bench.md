# A4: app latency and memory (2026-12-08T21:29+07:00)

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
## Ghi chú (Hiệp, 08/12)

- **Đây là lần đo trước A5**, trên bản A1 đang chạy (B8 LR, Render free 512 MB). Issue #219 yêu cầu chạy lại toàn bộ trên bản deploy cuối (A5 #220); bảng này sẽ được thay bằng lần đo đó.
- **Thức dậy sau khi ngủ:** cùng tối 08/12, lần gọi `GET /health` đầu tiên khi app đang ngủ mất **53 s** (đo bằng `time curl`, trước khi chạy script). Lần đo trong bảng trên là lúc app đã thức (0,29 s).
- **Độ trễ trên URL công khai chủ yếu là mạng và nền tảng, không phải mô hình:** cùng mô hình chạy ở máy chỉ mất p50 4–14 ms, p95 ≤ 25 ms; trên Render p50 0,6–0,9 s và p95 4,9–7,9 s, có lần tới 15,6 s. Văn bản dài hơn không làm chậm hơn rõ rệt. Đo từ máy của Hiệp, một lượt; mạng của người dùng khác sẽ cho số khác.
- **RAM:** tiến trình app ở máy dùng 225 MiB lúc rảnh, cao nhất 227 MiB (khớp con số "khoảng 220 MB" trong `app/README.md`), dưới 512 MB của Render free. Đây là đo trên Windows, không phải trong container của Render; RAM thật trên Render xem ở tab Metrics của dashboard (tài khoản Phước). Với PhoBERT + OCR (A2 ước hơn 1,5 GB) thì con số này không còn đúng: phải đo lại trên nơi chạy đã chọn ở A2.
- **Luồng ảnh chưa đo** vì app chưa có endpoint ảnh (A2 #217, A6 #221).
- Ca kiểm (`qa/app_cases.yaml`): 14/14 ca văn bản qua trên cả local và URL công khai; 4 ca ảnh đang `pending`, nên `mech_check --only app` báo UNVERIFIED chứ không PASS.

Tái tạo: `python -m qa.scripts.app_bench --n 30` (URL công khai) và `python -m qa.scripts.app_bench --local --n 30` (cần `models/b8_lr/` từ `python -m app.export_model` và `psutil`).
