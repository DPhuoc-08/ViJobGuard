# P1-mix bước 1: hiệu chuẩn và ngưỡng rà soát cho `b8_lr_mix`

Đăng ký trước: `registry.csv`, dòng `P1-mix`. Chọn trên OOF của 8,437 tin train, gộp hai dạng của app (page, post). T = 0.987540, τ = 0.481113 (phân vị 20% của độ chắc đã hiệu chuẩn). ECE và NLL sau hiệu chuẩn tính chéo: T fit trên 4 fold, áp lên fold còn lại. Tỉ lệ rà và AURC dùng T, τ cuối nên là số trên chính dữ liệu đã chọn. Không đọc val hay test.

| Dạng | ECE trước | ECE sau | NLL trước | NLL sau | Tỉ lệ rà | AURC |
|---|---|---|---|---|---|---|
| page | 0.0224 | 0.0183 | 0.8126 | 0.8128 | 18.4% | 0.2226 |
| post | 0.0148 | 0.0147 | 0.8690 | 0.8694 | 21.6% | 0.2642 |
| page + post | 0.0167 | 0.0145 | 0.8408 | 0.8411 | 20.0% | 0.2423 |
