# CER trên ảnh thật theo khối rà bản chép

Nguồn: `b7_runs/20261123T134033_006383Z/ocr_outputs.csv`, `real/real_meta.csv` và `b7_real_300_input_inventory.json` trong thư mục OCR nội bộ. Dùng các phép sửa đã chấm cho `vietocr:vgg_transformer`, giữ dấu. CER gộp bằng tổng phép sửa chia tổng ký tự tham chiếu sau chuẩn hóa, tính theo phần trăm.

| Khối | Ảnh đầu | Ảnh cuối | Số ảnh | Ảnh web | Ký tự tham chiếu | Phép sửa | CER (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thăm dò | 1 | 30 | 30 | 23 | 27855 | 6911 | 24.81 |
| Đối chiếu từng dòng | 31 | 120 | 90 | 90 | 207440 | 92800 | 44.74 |
| Duyệt gợi ý sửa | 121 | 210 | 90 | 90 | 206692 | 84508 | 40.89 |
| Rà tay rồi đối chiếu bằng AI | 211 | 300 | 90 | 25 | 152023 | 37948 | 24.96 |
| Tổng | 1 | 300 | 300 | 228 | 594010 | 222167 | 37.40 |

Đối chiếu hai bảng Markdown và LaTeX từ gốc kho: `python -m reports.final.notes.cer_blocks data/ocr_pairs`. Phân tích mô tả bổ sung; nguồn ảnh và độ dài văn bản khác nhau giữa các khối. Không dùng để ước lượng tác động của cách rà.
