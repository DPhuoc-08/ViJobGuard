# Cohen's kappa khi gán nhãn 30 ảnh thật (#51)

Mục tiêu: đo độ đồng thuận khi **hai người gán nhãn độc lập** (Đạt và Phước) cho 30 ảnh thật
`real_001`–`real_030` (#43), dùng định nghĩa nhãn trong [data_card.md](data_card.md):
`clean` (rõ ràng, đầy đủ), `warning` (thiếu, mơ hồ, mâu thuẫn, không xác minh được), `seeding` (thêm
thắt, phóng đại để thu hút).

## Cách làm

1. Mỗi người tự tạo file nhãn riêng từ mẫu trống, ví dụ `labels_dat.csv` và `labels_phuoc.csv`:

   ```text
   image_id,label,reason
   real_001,warning,Thiếu mức lương và giờ làm
   ```

   - Xem ảnh gốc trong `images_data/data/ocr_pairs/real/originals/` trên Drive.
   - Điền `label` cho cả 30 ảnh và một câu `reason` ngắn.
   - **Không trao đổi trước** và không xem file của người kia cho đến khi cả hai đã nộp.
   - Không dùng nhãn do AI đề xuất (`labels_ai_proposed.csv`) làm nhãn của bất kỳ ai.
2. Lưu hai file cạnh nhau trên Drive (`real_labels/`). Không đưa vào repo, vì `reason` mô tả nội dung tin thật.
3. Chạy:

   ```bash
   python -m src.eval.rater_agreement labels_dat.csv labels_phuoc.csv --names Dat Phuoc \
       --out reports/progress1/figures/B11_label_kappa.md
   ```

## Công cụ kiểm tra những gì

`src/eval/rater_agreement.py` sẽ dừng và báo lỗi khi hai file không cùng tập ảnh, có ID trùng, có nhãn
trống hoặc sai chính tả. Đầu ra gồm:

- tỷ lệ đồng ý và Cohen's kappa, kèm KTC 95% bootstrap 1.000 lần theo ảnh;
- ma trận nhầm lẫn (hàng là người thứ nhất, cột là người thứ hai);
- danh sách mọi ca bất đồng với nhãn và lý do của từng người. Đây là đầu ra thứ ba mà #51 yêu cầu.

Bảng chỉ chứa ID ảnh, nhãn và lý do; trước khi commit cần xem lại để lý do không chép số điện thoại hay
tên người. Test: `tests/test_rater_agreement.py`, dùng file nhãn tự tạo.

## Trạng thái

Đã có công cụ và hướng dẫn. **Chưa có hai bộ nhãn người**, nên chưa có số kappa. Bảng B11 chỉ được tạo
sau khi cả Đạt và Phước nộp file của mình.
