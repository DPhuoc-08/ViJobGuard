# B22b: lỗi của PhoBERT seed 42 trên OOF của train, theo loại lỗi và số trường trống

Phân tích thêm, không đăng ký trước. Nhãn dự đoán là argmax của xác suất OOF (`preds/phobert/oof.csv`). Số trường trống = số trong 19 trường đầu vào bị trống (NaN hoặc chỉ có khoảng trắng). Mẫu số của mỗi tỉ lệ ghi trong bảng. Nguồn: `src/eval/error_missing.py`.

## Ma trận nhầm lẫn OOF (số tin)

| Nhãn thật | Đoán CLEAN | Đoán WARNING | Đoán SEEDING | Tổng |
|---|---|---|---|---|
| CLEAN | 2977 | 262 | 415 | 3654 |
| WARNING | 730 | 1506 | 531 | 2767 |
| SEEDING | 306 | 224 | 1486 | 2016 |

## Tỉ lệ từng loại lỗi

| Loại lỗi | Số tin | Mẫu số | Tỉ lệ (%) | KTC Wilson dưới (%) | KTC Wilson trên (%) |
|---|---|---|---|---|---|
| CLEAN -> WARNING | 262 | 3654 | 7.2 | 6.4 | 8.1 |
| CLEAN -> SEEDING | 415 | 3654 | 11.4 | 10.4 | 12.4 |
| WARNING -> CLEAN | 730 | 2767 | 26.4 | 24.8 | 28.1 |
| WARNING -> SEEDING | 531 | 2767 | 19.2 | 17.8 | 20.7 |
| SEEDING -> CLEAN | 306 | 2016 | 15.2 | 13.7 | 16.8 |
| SEEDING -> WARNING | 224 | 2016 | 11.1 | 9.8 | 12.6 |
| WARNING hoặc SEEDING -> CLEAN | 1036 | 4783 | 21.7 | 20.5 | 22.8 |

## Nhãn gốc WARNING: bị đoán CLEAN theo số trường trống

| Số trường trống | Số tin | Bị đoán CLEAN | Tỉ lệ (%) | KTC Wilson dưới (%) | KTC Wilson trên (%) |
|---|---|---|---|---|---|
| 0 | 251 | 74 | 29.5 | 24.2 | 35.4 |
| 1-2 | 674 | 259 | 38.4 | 34.8 | 42.2 |
| 3-5 | 725 | 294 | 40.6 | 37.0 | 44.2 |
| 6+ | 1117 | 103 | 9.2 | 7.7 | 11.1 |

## Nhãn gốc SEEDING: bị đoán CLEAN theo số trường trống

| Số trường trống | Số tin | Bị đoán CLEAN | Tỉ lệ (%) | KTC Wilson dưới (%) | KTC Wilson trên (%) |
|---|---|---|---|---|---|
| 0 | 268 | 31 | 11.6 | 8.3 | 16.0 |
| 1-2 | 904 | 116 | 12.8 | 10.8 | 15.2 |
| 3-5 | 620 | 129 | 20.8 | 17.8 | 24.2 |
| 6+ | 224 | 30 | 13.4 | 9.5 | 18.5 |

## Số trường trống trung bình

| Nhóm | Số tin | Trung bình |
|---|---|---|
| CLEAN (nhãn gốc) | 3654 | 2.98 |
| WARNING đoán đúng | 1506 | 5.97 |
| WARNING bị đoán CLEAN | 730 | 3.21 |

## Nhóm tin thuộc cặp gần trùng khác nhãn (A) so với phần còn lại (B)

Chỉ tin WARNING/SEEDING; KTC 95% bootstrap theo cụm (`cluster_id`) cho hiệu số A - B.

| Số tin A | Tỉ lệ A bị đoán CLEAN (%) | Số tin B | Tỉ lệ B bị đoán CLEAN (%) | Hiệu số A - B | KTC dưới | KTC trên |
|---|---|---|---|---|---|---|
| 514 | 18.7 | 4269 | 22.0 | -0.0334 | -0.0922 | 0.0443 |
