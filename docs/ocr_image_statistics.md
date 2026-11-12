# Tái lập thống kê ảnh B16 và H11

```bash
.venv/bin/python -m src.ocr.image_stats \
  --real data/ocr_pairs/real \
  --synthetic data/ocr_pairs/synthetic_test_v2
```

Đầu ra: `reports/progress1/figures/B16_image_stats.md` và `H11_image_stats.png`.
Ảnh, metadata, văn bản tham chiếu và CSV từng ảnh giữ ngoài Git.

## Bản dữ liệu đã đối chiếu ngày 11/11/2026

Hai bộ ảnh trên Drive nằm dưới `images_data/data/ocr_pairs/`. Đã tải từng bộ về
và kiểm tra SHA-256: 116 mục của `real/`, 427 mục của `synthetic_test_v2/` đều khớp.
Mọi file nội dung tải về khớp local; `SHA256SUMS` của ảnh thật chỉ khác local ở
thứ tự/cách viết đường dẫn. Vì ảnh và metadata giống từng byte, chạy lại script
trên bản local tương ứng cho đúng các chỉ số của bản Drive đã đối chiếu.

Bộ thật: 30 ảnh. Bộ dựng: 100 tin test v2, 141 trang, mỗi trang một cặp sạch/nhiễu.
Không dùng bộ demo 9 tin để thay thế. Nếu dữ liệu thay đổi sau review, kiểm tra
checksum và chạy lại cả script, bảng, hình và nhận xét.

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
