## Bảng so sánh hiệu năng tổng hợp
\label{sec:summary-table}

Bảng dưới so sánh các mô hình đã đóng băng trên đầu vào có cấu trúc. Mỗi ô điểm lần lượt là Macro F1 / Accuracy. Điểm CV lấy trung bình qua các fold. Thời gian được ghi theo phạm vi đo gốc: toàn lượt CV với LR và SVM, một lượt huấn luyện trên toàn train với PhoBERT; không so trực tiếp thời gian giữa các mô hình.

| Mô hình | CV | Val | Test | Thời gian huấn luyện |
|---|---|---|---|---|
| TF-IDF + LR | 0,6336 / 0,6480 | 0,6548 / 0,6680 | 0,6316 / 0,6489 | 22,6 giây (CV, CPU) |
| TF-IDF + SVM | 0,6303 / 0,6562 | 0,6364 / 0,6600 | 0,6121 / 0,6424 | 20,0 giây (CV, CPU) |
| PhoBERT seed 42 | 0,6921 / 0,7075 | 0,6892 / 0,7070 | 0,6921 / 0,7103 | 7,1 phút (toàn train, GPU) |

PhoBERT seed 42 đứng đầu theo cả hai độ đo trên test có cấu trúc. Xem mục \ref{sec:test-results} cho KTC và kết quả hai dạng đầu vào phụ. Ensemble chỉ dùng để báo cáo RQ1 trên val; mô hình kết hợp chưa có kết quả.
