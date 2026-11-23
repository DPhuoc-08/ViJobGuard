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

Đã có hai bộ nhãn người cho đủ 30 ảnh và bảng [B17_label_kappa.md](../reports/progress1/figures/B17_label_kappa.md),
chạy với `--rater-kind human`:

- Đạt (15/11) gán bằng trang gán nhãn local, kèm lý do tự viết. Trang chỉ có định nghĩa nhãn và các quan sát trung lập,
  không có nhãn đề xuất. Đạt xác nhận đã chọn đủ 30 nhãn trước khi xem nhãn của Phước.
- Phước gán bằng checklist dấu hiệu của mình. Cột `reason` là các dấu hiệu Phước đã tick.
- Việc gán độc lập do hai người tự khai. Công cụ chỉ so hai CSV nên không kiểm chứng được điều này.

| | giá trị |
|---|---|
| Đồng ý | 20/30 (66,7%) |
| Cohen's kappa | 0,45, KTC 95% bootstrap 0,15–0,72 |
| Ca bất đồng | 10 |

Kappa 0,45 là mức đồng thuận trung bình. KTC rất rộng vì chỉ có 30 ảnh, nên chưa đủ để kết luận chắc về độ tin cậy
của nhãn.

Các ca bất đồng chia thành ba nhóm:

1. **Đạt gán `clean`, Phước gán `warning`/`seeding`** (real_003, 011, 013, 014, 018, 022): 6/10 ca. Phước coi việc
   chỉ liên hệ qua kênh cá nhân, không có tên công ty hoặc thiếu địa chỉ cụ thể là dấu hiệu cảnh báo. Đạt xét chủ yếu
   việc tin có đủ lương, mô tả và yêu cầu.
2. **Đạt gán `warning`, Phước gán `clean`** (real_002, 027): Đạt coi việc không thấy lương hoặc quyền lợi là thiếu.
3. **Cả hai thấy có vấn đề nhưng khác loại** (real_012, 026): ví dụ real_026 Đạt gán `warning` (sai chính tả, hết
   hạn nộp), Phước gán `seeding` (lương cao bất thường, quyền lợi phóng đại).

Phần lớn bất đồng đến từ việc định nghĩa `clean`/`warning` không nói rõ cần những trường nào thì tin mới đủ là `clean`,
và kênh liên hệ cá nhân có tính là `warning` hay không. Trước khi gán nhãn ảnh trên quy mô lớn hơn, nên thống nhất
một checklist ngắn: các trường bắt buộc, cách xử lý kênh liên hệ cá nhân, quy tắc cho phần nội dung bị cắt khỏi ảnh.
Sau đó gán lại một mẫu nhỏ để đo kappa lần nữa.

Hai file nhãn lưu ngoài Git. Lý do trong bảng B17 đã được rà để chắc chắn không có số điện thoại hay tên người.

## Lượt AI theo yêu cầu ngày 14/11

Đã chuẩn bị một lượt 30 nhãn AI mới dựa trên văn bản tham chiếu, không xem lượt AI cũ trước khi gán. Hai lượt AI được so bằng `--rater-kind ai`; đây là kiểm tra thử, không phải Cohen's kappa giữa Đạt và Phước. Những lượt này có thể chia sẻ thiên lệch từ hướng dẫn và dữ liệu đầu vào.

Lượt thử đồng ý 22/30 ảnh, kappa 0,51 (KTC bootstrap 95%: 0,22–0,76), có 8 ca bất đồng. Phần lớn khác biệt liên quan đến thông tin nằm ngoài khung ảnh hoặc mức đầy đủ cần có để gán CLEAN. Không dùng số này để tick tiêu chí hai người độc lập của #51. Nhãn, lý do, provenance và bảng bất đồng lưu riêng trên Drive; không nhân đôi AI thành nhãn người.

CLI nhận `--rater-kind human|ai|unspecified` (mặc định unspecified). Báo cáo luôn nêu nguồn gốc do người chạy khai báo và không tự suy ra việc gán nhãn độc lập chỉ từ hai CSV.
