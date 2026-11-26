# P1 bước 2: đánh giá ngưỡng đã đăng ký

T và τ lấy từ `p1_thresholds.yaml` đã commit. Val dùng `val.csv` có sẵn. Hiệu số = Macro F1 phần giữ lại − toàn bộ, KTC 95% bootstrap theo tin. Mốc ngẫu nhiên: bỏ ngẫu nhiên cùng số tin, khoảng 95%. Dòng `oof (page/post)` là kiểm tra độ bền theo dạng đầu vào (kế hoạch v4), không phải hiệu năng thực tế; KTC của các dòng OOF hẹp hơn thực tế vì train có các cụm tin gần trùng, chỉ dùng để thăm dò.

| Mô hình | Dữ liệu | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Mốc ngẫu nhiên [95%] | Hơn ngẫu nhiên | ECE trước | ECE sau |
|---|---|---|---|---|---|---|---|---|---|
| `phobert` | val | 22.9% | 0.6892 | 0.7536 | +0.0644 [+0.0445, +0.0846] | 0.6892 [0.6735, 0.7045] | có | 0.1010 | 0.0364 |
| `phobert` | oof (page) | 21.1% | 0.6535 | 0.7050 | +0.0515 [+0.0455, +0.0578] | 0.6535 [0.6481, 0.6584] | có | 0.1279 | 0.0390 |
| `phobert` | oof (post) | 34.7% | 0.6130 | 0.6983 | +0.0852 [+0.0775, +0.0936] | 0.6132 [0.6056, 0.6211] | có | 0.1154 | 0.0273 |
