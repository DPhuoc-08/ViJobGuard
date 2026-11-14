# Tái lập thống kê ảnh B16 và H11

```bash
.venv/bin/python -m src.ocr.image_stats \
  --real data/ocr_pairs/real \
  --synthetic data/ocr_pairs/synthetic_test_v2
```

Đầu ra: `reports/progress1/figures/B16_image_stats.md` và `H11_image_stats.png`.
Ảnh, metadata, văn bản tham chiếu và CSV từng ảnh giữ ngoài Git.

## Bản dữ liệu đã đối chiếu ngày 14/11/2026 (bộ 300 ảnh thật)

Chạy lại ngày 14/11/2026 sau khi #43 nâng bộ ảnh thật lên 300 ảnh. Bộ `real/` lấy bằng cách
tải cả thư mục `images_data/data/ocr_pairs/real/` từ Drive về thư mục trống, kiểm tra rồi chạy
đúng lệnh ở trên với `--real` trỏ tới bản tải về:

- `shasum -a 256 -c SHA256SUMS`: 926 OK, 0 FAILED; `TRANSCRIPTS_SHA256SUMS`: 30 OK, 0 FAILED.
- `python -m src.ocr.real_dataset --expected-count 300`: `valid: true`, 300 dòng, 0 URL trùng.
- Bộ dựng `synthetic_test_v2` không đổi so với ngày 11/11: `sha256sum -c SHA256SUMS` của bản
  local đã đối chiếu với Drive vẫn khớp.

Số ảnh: thật 300 (`real_001`–`real_300`), dựng sạch 141, dựng nhiễu 141 (100 tin test v2). Chạy
lại lần hai cho `B16_image_stats.md` và `H11_image_stats.png` giống hệt từng byte. Trên máy không
có màn hình (không có `$DISPLAY`), đặt `MPLBACKEND=Agg` trước lệnh để matplotlib không mở Tk.

Bản 11/11 (30 ảnh thật, 116 checksum `real/`, 427 checksum `synthetic_test_v2/`) đã được thay
bằng bản trên; số liệu cũ không còn dùng trong B16, H11.

## Phần độ đa dạng bổ sung theo review

- Font ảnh thật đếm theo cột `font_style`: mô tả quan sát, không khẳng định tên
  font hệ thống đã được xác minh.
- Chữ che giấu ảnh dựng đếm trên văn bản tham chiếu hiển thị của từng trang sạch,
  không đọc cột nhãn. Cặp nhiễu dùng cùng đáp án nên không đếm đôi.
- Có 33 trang thuộc 31 tin nguồn có dấu hiệu theo luật EDA đã mô tả trong B16.
  Đây là dấu hiệu hình thức; chưa có precision qua gán nhãn người theo #48 và
  không suy luận ý định của người đăng.

H11 không đổi byte sau khi bổ sung hai thống kê văn bản vì chỉ số điểm ảnh không
thay đổi. Quyền Drive giữ Restricted với bốn tài khoản hiện hành theo quyết định
người phụ trách, không mở công khai hoặc thêm người.
