# RQ3 — ΔMacro F1 trên ảnh dựng từ tập test

Mẫu ghép cặp gồm 100 tin. Mỗi tin có một dự đoán sau khi ghép các trang theo thứ tự.
Hiệu số lấy Macro F1 trên văn bản OCR trừ Macro F1 trên văn bản gốc. Khoảng tin cậy 95% dùng bootstrap ghép cặp theo tin. So sánh này đo ảnh hưởng của nhiễu OCR trên ảnh dựng.

| Mô hình | Dạng ảnh | Số tin | Macro F1 văn bản gốc | Macro F1 OCR | ΔMacro F1 | Cận dưới 95% | Cận trên 95% |
|---|---|---:|---:|---:|---:|---:|---:|
| b8_lr | clean | 100 | 0.5269 | 0.5135 | -0.0134 | -0.0488 | +0.0142 |
| b8_lr | noisy | 100 | 0.5269 | 0.5004 | -0.0266 | -0.0706 | +0.0067 |
| svm | clean | 100 | 0.5392 | 0.5530 | +0.0138 | -0.0162 | +0.0534 |
| svm | noisy | 100 | 0.5392 | 0.5443 | +0.0051 | -0.0402 | +0.0526 |
| phobert | clean | 100 | 0.6109 | 0.5962 | -0.0147 | -0.0835 | +0.0606 |
| phobert | noisy | 100 | 0.6109 | 0.5302 | -0.0807 | -0.1685 | +0.0059 |
