# Quy trình chụp và kiểm tra ảnh tuyển dụng thật

## Chọn nguồn và chụp

- Mở tin cụ thể trên nhóm Facebook tuyển dụng công khai hoặc trang tuyển dụng.
  Kiểm tra nội dung thật sự là tin tuyển người; không lấy bài báo hoặc ảnh minh
  họa của trang trường để thay thế nguồn tuyển dụng.
- Chọn khung chụp đọc được nội dung, có giao diện/ngữ cảnh nguồn. Giữ nguyên ảnh
  chụp, không tự dựng lại HTML, chỉnh chữ, thêm emoji hoặc làm biến dạng ký tự.
- Ghi URL nguồn, thời điểm chụp thực tế ISO 8601 có múi giờ, ngày chụp tương ứng,
  công cụ chụp và hash ảnh ngay trong record bằng chứng. Ví dụ định dạng thời gian:
  `YYYY-MM-DDTHH:MM:SS+07:00`; đây là mẫu định dạng, không phải ngày thực tế của ảnh.
- Với Facebook, ngày đăng nhìn thấy hoặc permalink được lưu riêng. Không lấy ngày
  bài báo, ngày tải ảnh hoặc mốc tương đối không có thời điểm gốc làm ngày chụp.
- Chỉ chốt đủ ID `real_001`–`real_030` sau khi đã thay ảnh không đạt. Metadata có
  `source_group_id` nếu chụp nhiều khung cùng tin; tránh đếm cùng tin như nguồn độc lập.

## Schema metadata

### Phân biệt ngày đăng và ngày chụp

Ngày tải file không được dùng thay ngày chụp. Ảnh không có ngày chụp thực tế là
chưa đạt yêu cầu.

| Mốc | Cách ghi |
|---|---|
| Ngày đăng bài | Lấy từ nguồn hoặc metadata xuất bản của bài; chưa xác minh thì để trống và ghi chưa biết |
| Ngày chụp màn hình | Ngày thực sự mở nguồn và thực hiện thao tác chụp |
| Ngày tải file | Thời điểm tải ảnh có sẵn, không thay thế ngày đăng hoặc ngày chụp ban đầu |

Ví dụ: bài đăng ngày 27/10/2026 được chụp màn hình ngày 10/11/2026 thì giữ cả hai
mốc riêng. Cả 30 screenshot có thể có cùng `capture_date: 2026-11-10` nếu thật sự
được chụp trong ngày đó. Chỉ bắt đầu đợt thu thập hôm nay không chứng minh các file
cũ đã được chụp hôm nay; cũng không dùng ngày bắt đầu đợt thu thập làm ngày đăng.
Chỉ điền giờ chụp khi có ghi nhận thực tế, không tự đặt giờ cho những ảnh chỉ biết ngày.

Schema bắt buộc nằm tại `REQUIRED` trong `src/ocr/real_dataset.py`. CSV gồm ID,
đường dẫn/hash ảnh, URL/loại nguồn và trạng thái công khai, `captured_at`,
`capture_date`, `capture_method`, đường dẫn record chụp, nhận xét nền/font, cờ
emoji/chữ che giấu kèm trích đoạn, trạng thái rà soát và quan hệ với pilot cũ.

Các trường ngày đăng/phát hành và ghi chú được bổ sung khi có bằng chứng. Không
bắt buộc ảnh phải có EXIF nếu thao tác chụp mới được ghi nhận thực tế. Không dùng
file mtime hay ngày tải làm bằng chứng thay thế thao tác chụp.

`capture_method` dùng `browser_screenshot` hoặc `desktop_screenshot` khi thực sự
đã thực hiện. Record JSON có `status: captured` cùng `image_id`, `source_url`,
`captured_at`, `capture_method`, `image_sha256` khớp CSV. Không lập record captured
cho URL mới được tìm thấy hoặc ảnh chỉ tải về.

`source_type` là `public_facebook_recruitment_group` (nhóm Facebook),
`public_facebook_recruitment_page` (trang/fanpage tuyển dụng trên Facebook) hoặc
`recruitment_website`.
`review_status: visually_checked` chỉ sau khi đã xem nguồn/ảnh. Các cờ có/không
chỉ điền sau rà soát; trích đoạn chữ che giấu phải thực sự nhìn thấy trong ảnh.

## Kiểm tra và bàn giao

Chạy validator từ repository; xử lý hết lỗi trước khi đóng gói. Validator không
chứng minh record khai báo là thật và không thay kiểm tra trực quan. Bộ cuối cùng
cần bảng ID thể hiện emoji, chữ che giấu, nền/font và quan hệ với 10 ảnh pilot.

Lưu trực tiếp ảnh/CSV trên Drive nhóm, xác minh danh sách đúng 5 thành viên và
thành viên nhóm mở được file. Không tự ghi Drive đã đạt chỉ từ một liên kết hoặc
file ZIP. Không mở quyền công khai. Ghi nhận bàn giao, không công bố danh tính hay
thông tin liên hệ trong issue hoặc báo cáo.

Chỉ tick checklist đã có bằng chứng. Theo review, issue được duyệt và merge rồi
mới đóng. Việc tạo commit/PR hoặc cấp quyền Drive phải theo phạm vi được giao;
không tự thực hiện chỉ vì bộ dữ liệu local đã kiểm tra xong.
