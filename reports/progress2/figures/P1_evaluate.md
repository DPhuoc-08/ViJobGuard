# P1 bước 2: đánh giá ngưỡng đã đăng ký

T và τ lấy từ `p1_thresholds.yaml` đã commit. Val dùng `val.csv` có sẵn. Hiệu số = Macro F1 phần giữ lại − toàn bộ, KTC 95% bootstrap theo tin. Mốc ngẫu nhiên: bỏ ngẫu nhiên cùng số tin, khoảng 95%. Dòng `oof (page/post)` là kiểm tra độ bền theo dạng đầu vào (kế hoạch v4), không phải hiệu năng thực tế; KTC của các dòng OOF hẹp hơn thực tế vì train có các cụm tin gần trùng, chỉ dùng để thăm dò.

| Mô hình | Dữ liệu | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Mốc ngẫu nhiên [95%] | Hơn ngẫu nhiên | ECE trước | ECE sau |
|---|---|---|---|---|---|---|---|---|---|
| `b8_lr` | val | 17.9% | 0.6548 | 0.6965 | +0.0417 [+0.0271, +0.0578] | 0.6546 [0.6407, 0.6687] | có | 0.0762 | 0.0479 |
| `b8_lr` | oof (page) | 21.2% | 0.6154 | 0.6597 | +0.0444 [+0.0387, +0.0501] | 0.6155 [0.6099, 0.6209] | có | 0.0667 | 0.0225 |
| `b8_lr` | oof (post) | 33.8% | 0.5667 | 0.6302 | +0.0635 [+0.0555, +0.0709] | 0.5665 [0.5585, 0.5742] | có | 0.0410 | 0.0194 |
