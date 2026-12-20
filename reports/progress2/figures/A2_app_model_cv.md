# A2: chọn mô hình cho app bằng CV theo dạng đầu vào

OOF 5 fold trên 8,437 tin train (cột `fold`). `b8_lr`: B8 đóng băng, học dạng có cấu trúc. `b8_lr_mix`: cùng cấu hình B8, học trên train trộn ba dạng. Hiệu số = `b8_lr_mix` − `b8_lr`, tính trong từng fold rồi lấy trung bình ± độ lệch chuẩn qua 5 fold. Không đọc val hay test. Luật chọn đăng ký trước ở `registry.csv`, dòng `A2`.

| Dạng đầu vào | `b8_lr` | `b8_lr_mix` | Hiệu số | Số fold kém hơn |
|---|---|---|---|---|
| structured | 0.6336 ± 0.0157 | 0.6283 ± 0.0172 | -0.0053 ± 0.0078 | 3/5 |
| page | 0.6152 ± 0.0160 | 0.6287 ± 0.0160 | +0.0135 ± 0.0082 | 0/5 |
| post | 0.5665 ± 0.0137 | 0.5936 ± 0.0169 | +0.0271 ± 0.0103 | 0/5 |

**Mô hình chọn cho app: `b8_lr_mix`.**

- pass: page: mean delta +0.0135 > 0
- pass: page: worse in 0/5 folds <= 1
- pass: post: mean delta +0.0271 > 0
- pass: post: worse in 0/5 folds <= 1
- pass: structured: mean delta -0.0053 >= -0.01
