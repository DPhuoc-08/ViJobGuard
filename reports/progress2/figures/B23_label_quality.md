# B23. Độ tin cậy nhãn (confident learning trên xác suất OOF của train)

Sinh bằng `python -m src.eval.label_quality`. Đăng ký trước: registry.csv dòng P2. Chỉ train và OOF; không đọc val/test. Chỉ gắn cờ, không xóa, không huấn luyện lại. Bảng chỉ có số đếm, không có nội dung tin.

## Bảng tóm tắt

| Mô hình | Số tin | Bị gắn cờ | Tỉ lệ gắn cờ | Cờ WARNING↔SEEDING | Tỉ lệ WARNING↔SEEDING trong số cờ | Nhiễu ước lượng (Q) | Nhóm A (tin) | Tỉ lệ cờ nhóm A | Nhóm B (tin) | Tỉ lệ cờ nhóm B | Hiệu A − B | KTC 95% thấp | KTC 95% cao |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b8_lr | 8,437 | 1,672 | 19.8% | 515 | 30.8% | 28.1% | 719 | 32.7% | 7,718 | 18.6% | 0.1407 | 0.1057 | 0.1799 |
| phobert | 8,437 | 1,732 | 20.5% | 544 | 31.4% | 24.7% | 719 | 32.8% | 7,718 | 19.4% | 0.1344 | 0.0979 | 0.1755 |

Số tin bị gắn cờ theo cặp nhãn (nhãn gốc → nhãn gợi ý):

| Nhãn gốc → gợi ý | b8_lr | phobert |
|---|---:|---:|
| clean → warning | 213 | 214 |
| clean → seeding | 315 | 249 |
| warning → clean | 423 | 544 |
| warning → seeding | 362 | 361 |
| seeding → clean | 206 | 181 |
| seeding → warning | 153 | 183 |

| Cặp mô hình | Jaccard | Cùng gắn cờ (tin) | Mốc ngẫu nhiên |
|---|---:|---:|---:|
| b8_lr – phobert | 0.383 | 942 | 0.112 |

| Đọc tay mù | Số tin | Khác nhãn gốc | Tỉ lệ khác | KTC Wilson thấp | KTC Wilson cao | Khác nhãn gốc và trùng nhãn gợi ý | Tỉ lệ SEEDING của người đọc | Tỉ lệ SEEDING trong train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b8_lr | 50 | 31 | 62.0% | 48.2% | 74.1% | 24 | 46.0% | 23.9% |

Mốc tham chiếu từ κ của ViReCAX (tỉ lệ bất đồng suy ra = (1 − κ)(1 − Σπ_k²)):

| κ | Nguồn | Bất đồng suy ra |
|---:|---|---:|
| 0.60 | κ cuối, 250 mẫu | 26.0% |
| 0.41 | κ giữa từng cặp người gán | 38.3% |
| 0.77 | κ giữa từng cặp người gán | 14.9% |

## b8_lr

Ngưỡng theo lớp t: clean 0,504, warning 0,495, seeding 0,471.
Tin không đạt ngưỡng lớp nào (không đếm): 2.539 / 8.437.

Ma trận chung tin cậy C (hàng: nhãn gốc, cột: nhãn gợi ý; số tin):

| Nhãn gốc | gợi ý clean | gợi ý warning | gợi ý seeding | Bị gắn cờ |
|---|---:|---:|---:|---:|
| clean | 1,959 | 213 | 315 | 528 |
| warning | 423 | 1,262 | 362 | 785 |
| seeding | 206 | 153 | 1,005 | 359 |

Bị gắn cờ: **1.672 / 8.437 tin (19,8%)**; trong đó cặp WARNING↔SEEDING 515 (30,8% số cờ).
Tỉ lệ nhiễu ước lượng từ Q (tổng ngoài đường chéo): 28,1%.

Đối chiếu cặp gần trùng khác nhãn (sim ≥ 0,7, cả hai tin ở train): nhóm A 719 tin, bị gắn cờ 32,7%; nhóm B 7.718 tin, 18,6%. Hiệu A − B = 0,1407 [0,1057; 0,1799] (bootstrap theo cụm, 1000 lần).

## phobert

Ngưỡng theo lớp t: clean 0,736, warning 0,535, seeding 0,627.
Tin không đạt ngưỡng lớp nào (không đếm): 1.412 / 8.437.

Ma trận chung tin cậy C (hàng: nhãn gốc, cột: nhãn gợi ý; số tin):

| Nhãn gốc | gợi ý clean | gợi ý warning | gợi ý seeding | Bị gắn cờ |
|---|---:|---:|---:|---:|
| clean | 2,634 | 214 | 249 | 463 |
| warning | 544 | 1,414 | 361 | 905 |
| seeding | 181 | 183 | 1,245 | 364 |

Bị gắn cờ: **1.732 / 8.437 tin (20,5%)**; trong đó cặp WARNING↔SEEDING 544 (31,4% số cờ).
Tỉ lệ nhiễu ước lượng từ Q (tổng ngoài đường chéo): 24,7%.

Đối chiếu cặp gần trùng khác nhãn (sim ≥ 0,7, cả hai tin ở train): nhóm A 719 tin, bị gắn cờ 32,8%; nhóm B 7.718 tin, 19,4%. Hiệu A − B = 0,1344 [0,0979; 0,1755] (bootstrap theo cụm, 1000 lần).

## Trùng giữa các mô hình

- Jaccard tập cờ b8_lr và phobert: **0,383**; cả hai cùng gắn cờ 942 tin. Mốc nếu hai tập cùng cỡ chọn ngẫu nhiên: 0,112.

## Đọc tay mù (50 tin bị gắn cờ của b8_lr, seed 42)

- Nhãn người đọc khác nhãn gốc: **31 / 50 (62,0%)**, KTC Wilson 95% [48,2%; 74,1%]. "Không rõ" (0 tin) không tính là khác.
- Nhãn người đọc trùng nhãn gợi ý của mô hình: 24 / 50 [34,8%; 61,5%].

## Mốc tham chiếu (không phải mẫu đối chứng)

- Người gán của ViReCAX đạt κ = 0,60 trên 250 mẫu; với phân bố nhãn của toàn bộ ViReCAX (clean 5.188, warning 3.950, seeding 2.916), mức này ứng với khoảng **26,0%** tin bị hai người gán bất đồng: 1 − p_o = (1 − κ)(1 − Σπ_k²). Với κ giữa từng cặp người gán (0,41–0,77): 14,9%–38,3%.
- Cận dưới KTC của tỉ lệ khác nhãn trên tin bị gắn cờ (48,2%) cao hơn cận trên của khoảng này (38,3%).
- Trong 31 tin người đọc khác nhãn gốc, 24 tin người đọc chọn đúng nhãn mô hình gợi ý.

## Hạn chế

- Một người đọc; không có mẫu đối chứng gồm tin không bị gắn cờ, nên chưa so trực tiếp được với chọn ngẫu nhiên. Mốc κ ở trên là của người gán khác, theo guideline của ViReCAX, chỉ để tham chiếu.
- Người đọc gán SEEDING cho 46,0% số tin, so với 23,9% tin SEEDING trong train (mẫu đọc lấy từ tin bị gắn cờ nên phân bố có thể khác train).
- Cờ có thể đến từ lỗi của mô hình chứ không phải nhãn sai; đối chiếu cặp tin đăng lại khác nhãn ở trên không phụ thuộc người đọc.

## Đối chiếu với dự đoán đã đăng ký

- b8_lr: (1) ≥ 5,0% tin bị gắn cờ: đúng dự đoán. (2) ≥ 50,0% số cờ ở WARNING↔SEEDING: sai dự đoán. (3) Nhóm A bị gắn cờ nhiều hơn B, KTC không chứa 0: đúng dự đoán.
- phobert: (1) ≥ 5,0% tin bị gắn cờ: đúng dự đoán. (2) ≥ 50,0% số cờ ở WARNING↔SEEDING: sai dự đoán. (3) Nhóm A bị gắn cờ nhiều hơn B, KTC không chứa 0: đúng dự đoán.
- (4) ≥ 30,0% tin đọc tay khác nhãn gốc: đúng dự đoán.
