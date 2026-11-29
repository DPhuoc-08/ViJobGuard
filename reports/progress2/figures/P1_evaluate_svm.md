# P1 bước 2: đánh giá ngưỡng đã đăng ký

T và τ lấy từ `p1_thresholds.yaml` đã commit. Val dùng `val.csv` có sẵn. Hiệu số = Macro F1 phần giữ lại − toàn bộ, KTC 95% bootstrap theo tin. Mốc ngẫu nhiên: bỏ ngẫu nhiên cùng số tin, khoảng 95%. Dòng `oof (page/post)` là kiểm tra độ bền theo dạng đầu vào (kế hoạch v4), không phải hiệu năng thực tế; KTC của các dòng OOF hẹp hơn thực tế vì train có các cụm tin gần trùng, chỉ dùng để thăm dò.

| Mô hình | Dữ liệu | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Mốc ngẫu nhiên [95%] | Hơn ngẫu nhiên | ECE trước | ECE sau |
|---|---|---|---|---|---|---|---|---|---|
| `svm` | val | 20.6% | 0.6364 | 0.6927 | +0.0564 [+0.0364, +0.0758] | 0.6362 [0.6201, 0.6528] | có | 0.0533 | 0.0363 |
| `svm` | oof (page) | 21.4% | 0.6097 | 0.6515 | +0.0419 [+0.0350, +0.0483] | 0.6096 [0.6041, 0.6149] | có | 0.0389 | 0.0096 |
| `svm` | oof (post) | 29.6% | 0.5883 | 0.6525 | +0.0642 [+0.0573, +0.0715] | 0.5884 [0.5812, 0.5953] | có | 0.0465 | 0.0182 |
