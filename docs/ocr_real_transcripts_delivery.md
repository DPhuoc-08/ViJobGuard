# Bàn giao văn bản tham chiếu cho 30 ảnh thật (#46)

## Bộ bàn giao

30 file `real_001.txt`–`real_030.txt` được đặt cạnh ảnh tương ứng trong
`images_data/data/ocr_pairs/real/originals/` trên Drive nhóm. Không lưu văn bản,
ảnh, tên người hay số điện thoại trong Git. Thư mục gốc `real/` có
`TRANSCRIPTS.md` và `TRANSCRIPTS_SHA256SUMS` để mô tả nguồn gốc và kiểm tra file.

## Quy tắc và nguồn gốc

- UTF-8, Unicode NFC; giữ hoa/thường, dấu câu, lỗi chính tả và xuống dòng theo ảnh.
- Bỏ emoji/icon; phần bị cắt hoặc không đọc chắc được ghi `[?]`.
- Đọc hết cột trái rồi cột phải, từ trên xuống trong mỗi cột; gồm chữ giao diện,
  poster và chữ đọc được trong logo.
- Đạt gõ mẫu 001; các file 002–030 được chép có AI hỗ trợ. Đạt xác nhận đã rà cả
  30 file trước lượt trợ lý sửa bổ sung. Không ghi đây là sản phẩm ba người gõ tay.
- Ngày 11/11/2026, trợ lý đối chiếu thêm và sửa 001, 013, 014, 018, 020, 028.
  Các chỉnh sửa này có nguồn gốc AI; xác nhận của Đạt trước đó không tự động
  chứng minh Đạt đã rà lại phiên bản sau chỉnh sửa.

Bộ hiện tại có 1.034 dòng, 28.155 ký tự và 24 marker `[?]`. Marker được giữ
nguyên khi chấm CER bằng hàm hiện có, cần nêu hạn chế trong B7; không sửa đáp án
hoặc thứ tự đọc dựa trên điểm test.

## Kiểm tra tái lập

Sau khi tải thư mục `real/` từ Drive:

```bash
cd real
sha256sum -c TRANSCRIPTS_SHA256SUMS
sha256sum -c SHA256SUMS
```

Trên macOS dùng `shasum -a 256 -c` thay `sha256sum -c`. Manifest văn bản gồm 30
mục; manifest #43 giữ nguyên 116 mục, không được tạo lại chỉ để che checksum sai.

## Bằng chứng bàn giao — 11/11/2026

Drive báo hoàn tất 32 mục: 30 văn bản và hai file hướng dẫn/checksum. Tải ngược
thư mục originals từ Drive, ZIP có đúng 60 file: 30 ảnh và 30 văn bản; tất cả
khớp từng byte với bộ local. Không thay ảnh, metadata, links.txt hay manifest
#43; không thay quyền chia sẻ. Hai file hỗ trợ được quan sát có trong real/.

## Trạng thái phụ thuộc

#46 thay đổi phân công theo yêu cầu Đạt nhận toàn bộ 30 ảnh; không đánh dấu phần
việc của Phúc/Hiệp như thể họ đã gõ. #43 và PR #83 vẫn mở tại thời điểm bàn giao.
Không tự xóa quan hệ blocked hoặc đóng issue trước khi đạt quy trình merge.

#47 chờ Đạt xác nhận đã ghi giả thuyết B7 vào tab `registry` của Sheet nhật ký
trước khi chạy. Công cụ cố định: PP-OCRv5_mobile_det + VietOCR vgg_transformer;
dự đoán CER ảnh dựng sạch thấp hơn ảnh nhiễu do mờ, nghiêng và nén. Báo cáo ảnh
thật riêng, không dùng kết quả để chọn công cụ hoặc ngưỡng. CER không ghi vào
cột Macro F1 của `results.csv`. #51 tạm hoãn theo lựa chọn của Đạt, chưa có hai
lượt nhãn người độc lập nên chưa tính kappa.
