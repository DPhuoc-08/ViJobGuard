# B7 trên 300 ảnh thật (#47)

Chưa có B7 mới. Đầu vào #46 còn đang được hoàn thiện. Đợt chuẩn bị ngày 14/11 đã có đủ dự đoán OCR và bản chép nháp cho `real_121`–`real_300`; các bản nháp được tách riêng khỏi tham chiếu đã đối chiếu. Hiện có 130 bản tham chiếu đã đối chiếu ảnh (30 bản cũ, 90 bản đã bàn giao và 10 bản mới), còn 170 bản cần rà. Các bản mới do AI hỗ trợ vẫn cần người phụ trách duyệt trước khi chấm. OCR dùng để dựng bản nháp không được coi là đáp án chuẩn hoặc lượt đánh giá B7 cuối.

## Khóa đầu vào trước khi chấm

Tải bộ real/ hoàn chỉnh từ Drive sau khi tham chiếu đã được duyệt. Chạy:

```bash
python -m src.ocr.reference_preflight data/ocr_pairs/real/originals \
  data/ocr_pairs/real/originals --expected 300 \
  --out data/ocr_pairs/b7_real_300_input_inventory.json
```

Lệnh dừng khi thiếu ảnh, trùng ID ảnh, thiếu tham chiếu, tham chiếu rỗng, có BOM hoặc chưa NFC. Manifest ghi SHA-256 riêng cho từng ảnh và văn bản cùng số marker `[?]`; lưu trên Drive cùng đầu ra. Không tự coi nháp OCR đã sửa tự động là bản đã rà ảnh.

## Lượt đánh giá cuối

1. Đủ 300 tham chiếu đã duyệt ở #46; giữ bản 30 ảnh và lượt B7 cũ.
2. Ghi giả thuyết B7 trên 300 ảnh vào registry trước khi chạy. Cố định PP-OCRv5_mobile_det + VietOCR vgg_transformer; không chọn cấu hình bằng CER test.
3. Chạy OCR đúng 300 ảnh. Dùng lại lượt ảnh dựng `20261112T073342_094944Z`.
4. Tạo B7 với lượt ảnh thật mới; ghi rõ ID lượt và số ảnh. Kiểm tra tái lập bằng `--data-root` ở đường dẫn khác.
5. Rà ví dụ lỗi đã che thông tin cá nhân, tải đầu ra và inventory lên Drive, tải ngược kiểm tra checksum.

PR này chuẩn bị kiểm tra tính đầy đủ, chưa đóng #47. Việc gán nhãn phân loại của #51 không thay thế tham chiếu ký tự của #46.
