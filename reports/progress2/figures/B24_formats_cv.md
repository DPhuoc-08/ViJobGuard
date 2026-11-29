# B24 (CV, thăm dò): Macro F1 theo dạng đầu vào

Dự đoán out-of-fold trên 8,437 tin train: mô hình của từng fold dự đoán fold giữ lại ở ba dạng đầu vào (kế hoạch v4, mục 5): có cấu trúc (`oof.csv`), trang tuyển dụng (`oof_page.csv`), bài đăng (`oof_post.csv`). Hiệu số = dạng phụ - dạng có cấu trúc, tính trong từng fold rồi lấy trung bình ± độ lệch chuẩn qua 5 fold. Không có KTC bootstrap theo tin vì train có các cụm tin gần trùng.

| Mô hình | Dạng đầu vào | Macro F1 CV | Hiệu số so với có cấu trúc | Số fold kém hơn |
|---|---|---|---|---|
| `b8_lr` | structured | 0.6336 ± 0.0157 | — | — |
| `b8_lr` | page | 0.6152 ± 0.0160 | -0.0184 ± 0.0049 | 5/5 |
| `b8_lr` | post | 0.5665 ± 0.0137 | -0.0670 ± 0.0112 | 5/5 |
| `phobert` | structured | 0.6921 ± 0.0159 | — | — |
| `phobert` | page | 0.6533 ± 0.0224 | -0.0388 ± 0.0124 | 5/5 |
| `phobert` | post | 0.6130 ± 0.0116 | -0.0790 ± 0.0066 | 5/5 |
| `svm` | structured | 0.6303 ± 0.0160 | — | — |
| `svm` | page | 0.6095 ± 0.0137 | -0.0208 ± 0.0037 | 5/5 |
| `svm` | post | 0.5881 ± 0.0208 | -0.0422 ± 0.0064 | 5/5 |
