# P1-mix bước 2: đánh giá ngưỡng của `b8_lr_mix`

Dòng page, post: T và τ của mỗi fold chọn trên bốn fold còn lại, nên đo quy trình chọn, không phải đúng cặp T, τ app dùng. Các dòng khác áp T, τ đã commit trong `p1_thresholds.yaml`. Hiệu số = Macro F1 phần giữ lại − toàn bộ, KTC 95% bootstrap theo tin; KTC của các dòng OOF hẹp hơn thực tế vì train có cụm tin gần trùng, nên đọc cùng cột số fold tăng. Mốc ngẫu nhiên: bỏ ngẫu nhiên cùng số tin. Mô hình này không có số test và không có số val ở dạng page, post.

| Dữ liệu | T, τ | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Số fold tăng | Mốc ngẫu nhiên [95%] | ECE trước | ECE sau |
|---|---|---|---|---|---|---|---|---|---|
| oof (page) | chọn chéo theo fold | 18.4% | 0.6288 | 0.6755 | +0.0466 [+0.0413, +0.0523] | 5/5 | 0.6288 [0.6238, 0.6338] | 0.0224 | 0.0183 |
| oof (post) | chọn chéo theo fold | 21.6% | 0.5938 | 0.6442 | +0.0505 [+0.0449, +0.0566] | 5/5 | 0.5939 [0.5883, 0.6002] | 0.0148 | 0.0147 |
| oof (structured) | đã commit | 18.7% | 0.6285 | 0.6775 | +0.0491 [+0.0435, +0.0546] | 5/5 | 0.6284 [0.6235, 0.6335] | 0.0200 | 0.0211 |
| val (structured) | đã commit | 16.9% | 0.6503 | 0.6786 | +0.0284 [+0.0139, +0.0417] | – | 0.6498 [0.6361, 0.6636] | 0.0379 | 0.0275 |
