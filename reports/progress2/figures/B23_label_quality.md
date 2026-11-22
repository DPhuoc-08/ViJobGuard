# B23. Độ tin cậy nhãn (confident learning trên xác suất OOF của train)

Sinh bằng `python -m src.eval.label_quality`. Đăng ký trước: registry.csv dòng P2. Chỉ train và OOF; không đọc val/test. Chỉ gắn cờ, không xóa, không huấn luyện lại. Bảng chỉ có số đếm, không có nội dung tin.

## b8_lr

Ngưỡng theo lớp t: clean 0,504, warning 0,495, seeding 0,471.
Tin không đạt ngưỡng lớp nào (không đếm): 2.539 / 8.437.

Ma trận chung tin cậy C (hàng: nhãn gốc, cột: nhãn gợi ý; số tin):

| Nhãn gốc | gợi ý clean | gợi ý warning | gợi ý seeding | Bị gắn cờ |
|---|---:|---:|---:|---:|
| clean | 1.959 | 213 | 315 | 528 |
| warning | 423 | 1.262 | 362 | 785 |
| seeding | 206 | 153 | 1.005 | 359 |

Bị gắn cờ: **1.672 / 8.437 tin (19,8%)**; trong đó cặp WARNING↔SEEDING 515 (30,8% số cờ).
Tỉ lệ nhiễu ước lượng từ Q (tổng ngoài đường chéo): 28,1%.

Đối chiếu cặp gần trùng khác nhãn (sim ≥ 0,7, cả hai tin ở train): nhóm A 719 tin, bị gắn cờ 32,7%; nhóm B 7.718 tin, 18,6%. Hiệu A − B = 0,1407 [0,1057; 0,1799] (bootstrap theo cụm, 1000 lần).

## Đọc tay mù (50 tin bị gắn cờ của b8_lr, seed 42)

- Nhãn người đọc khác nhãn gốc: **31 / 50 (62,0%)**, KTC Wilson 95% [48,2%; 74,1%]. "Không rõ" (0 tin) không tính là khác.
- Nhãn người đọc trùng nhãn gợi ý của mô hình: 24 / 50 [34,8%; 61,5%].

## Đối chiếu với dự đoán đã đăng ký

- b8_lr: (1) ≥ 5,0% tin bị gắn cờ: đúng dự đoán. (2) ≥ 50,0% số cờ ở WARNING↔SEEDING: sai dự đoán. (3) Nhóm A bị gắn cờ nhiều hơn B, KTC không chứa 0: đúng dự đoán.
- (4) ≥ 30,0% tin đọc tay khác nhãn gốc: đúng dự đoán.
