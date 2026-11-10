# B7 — Kết quả OCR thử nghiệm

> **Kết quả pilot lịch sử ngày 31/10/2026.** Thư mục lượt chạy và 10 ảnh/đáp án
> gốc không có trong checkout hiện tại; chưa chạy lại các số này. Không áp dụng
> bảng này cho bộ 30 ảnh thật hiện hành. So sánh phát triển mới, lỗi dấu và quyết
> định chọn công cụ nằm tại `docs/ocr_notes.md`.

| Loại ảnh | Pipeline | Số ảnh | CER |
|---|---|---:|---:|
| real | paddle | 10 | 20.66% |
| real | paddle_vietocr | 10 | 7.67% |

Bảng này chỉ gồm các bộ đã chạy hoàn tất; bộ còn lại chưa có kết quả tổng hợp.

CER được tính bằng tổng số phép sửa ký tự chia tổng số ký tự đáp án; không lấy trung bình CER từng ảnh. Hai bộ nhận dạng dùng chung detection, ảnh cắt và thứ tự đọc.

Kết quả sơ bộ: đáp án ảnh thật được trợ lý đối chiếu bằng mắt, chưa được người thứ hai rà soát độc lập. 10 ảnh thật là mẫu thuận tiện từ Facebook nền tối; còn thiếu khoảng 20 ảnh để đạt mục tiêu ảnh thật trong plan. 100 ảnh sạch và 100 ảnh nhiễu là hai biến thể của cùng 100 tin test, không phải 200 tin độc lập. Không dùng các ảnh này để chọn tham số.

Lỗi oneDNN trên CPU Windows đã được khắc phục bằng enable_mkldnn=False. Số luồng CPU và phiên bản thư viện được lưu trong run_status.json. Thời gian là lượt chạy đầu, không phải benchmark đã warm-up và lặp nhiều lần.

Nguồn chạy:
- real: `data/ocr_pairs/runs/20261031T164616_790393Z`
