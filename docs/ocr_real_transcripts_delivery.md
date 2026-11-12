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
- Đạt gõ mẫu 001; các file 002–030 được chép có AI hỗ trợ. Đạt rà cả 30 file.
  Không ghi đây là sản phẩm ba người gõ tay; Phước đã đồng ý để Đạt làm cả 30 ảnh.
- Ngày 11/11/2026, trợ lý đối chiếu thêm và sửa 001, 013, 014, 018, 020, 028.
- Ngày 12/11/2026, theo [review của Phước](https://github.com/DPhuoc-08/ViJobGuard/issues/46):
  - `real_028`: dòng mức lương sửa `đ` (U+0111) thành `₫` (U+20AB), đúng ký tự hiển thị.
  - Rà `₫` trên cả 30 ảnh: chỉ `real_028` hiển thị `₫` (2 chỗ). 23 ảnh website được
    kiểm bằng trang nguồn lưu lúc chụp (`provenance/real_XXX.source.html`); `real_004`
    có `₫` chỉ trong mã JavaScript, không hiển thị. 7 ảnh Facebook và chữ trên poster
    `real_003` được phóng to các dòng tiền tệ để so bằng mắt, đều là `đ`.
  - **Đạt đã rà phiên bản hiện tại** của 6 file 001, 013, 014, 018, 020, 028 với ảnh
    gốc, không cần sửa thêm.

Bộ hiện tại có 1.034 dòng, 28.155 ký tự, 24 marker `[?]` và 2 ký tự `₫`
(thay `đ` bằng `₫` không đổi số dòng hay số ký tự). Marker được giữ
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

## Bằng chứng bàn giao — 12/11/2026

Ba file thay đổi (`originals/real_028.txt`, `TRANSCRIPTS.md`,
`TRANSCRIPTS_SHA256SUMS`) được tải lên bằng cách thay phiên bản file hiện có (Drive
ghi "Phiên bản 2"), nên ID file và quyền chia sẻ giữ nguyên. Tải ngược cả thư mục
`real/` từ Drive về thư mục trống: `TRANSCRIPTS_SHA256SUMS` 30/30 khớp,
`SHA256SUMS` 116/116 khớp, danh sách 149 file trùng với bộ local; dòng mức lương
của `real_028.txt` trên Drive có `₫`.

## Trạng thái phụ thuộc

#46 thay đổi phân công theo yêu cầu Đạt nhận toàn bộ 30 ảnh, Phước đã đồng ý;
không đánh dấu phần việc của Phúc/Hiệp như thể họ đã gõ. #43 đã đóng (PR #83 đã
merge).

#47 chờ Đạt xác nhận đã ghi giả thuyết B7 vào tab `registry` của Sheet nhật ký
trước khi chạy. Công cụ cố định: PP-OCRv5_mobile_det + VietOCR vgg_transformer;
dự đoán CER ảnh dựng sạch thấp hơn ảnh nhiễu do mờ, nghiêng và nén. Báo cáo ảnh
thật riêng, không dùng kết quả để chọn công cụ hoặc ngưỡng. CER không ghi vào
cột Macro F1 của `results.csv`. #51 tạm hoãn theo lựa chọn của Đạt, chưa có hai
lượt nhãn người độc lập nên chưa tính kappa.
