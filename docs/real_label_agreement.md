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
       --out reports/progress1/figures/B17_label_kappa.md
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

Đã có công cụ và hướng dẫn. **Chưa có hai bộ nhãn người**, nên chưa có số kappa. Bảng B17 chỉ được tạo
sau khi cả Đạt và Phước nộp file của mình.

## Lượt AI theo yêu cầu ngày 14/11

Đã chuẩn bị một lượt 30 nhãn AI mới dựa trên văn bản tham chiếu, không xem lượt AI cũ trước khi gán. Hai lượt AI được so bằng `--rater-kind ai`; đây là kiểm tra thử, không phải Cohen's kappa giữa Đạt và Phước. Những lượt này có thể chia sẻ thiên lệch từ hướng dẫn và dữ liệu đầu vào.

Lượt thử đồng ý 22/30 ảnh, kappa 0,51 (KTC bootstrap 95%: 0,22–0,76), có 8 ca bất đồng. Phần lớn khác biệt liên quan đến thông tin nằm ngoài khung ảnh hoặc mức đầy đủ cần có để gán CLEAN. Không dùng số này để tick tiêu chí hai người độc lập của #51. Nhãn, lý do, provenance và bảng bất đồng lưu riêng trên Drive; không nhân đôi AI thành nhãn người.

CLI nhận `--rater-kind human|ai|unspecified` (mặc định unspecified). Báo cáo luôn nêu nguồn gốc do người chạy khai báo và không tự suy ra việc gán nhãn độc lập chỉ từ hai CSV.
