## Giao thức huấn luyện và đánh giá
\label{sec:setup}

Mục này mô tả giao thức và cách làm chung của mọi thí nghiệm trong báo cáo, trên các tập ở mục \ref{sec:data-split} và đầu vào ở mục \ref{sec:preprocessing}.

### Giao thức đánh giá

Giao thức được chốt trước khi chạy và áp dụng cho mọi mô hình:

1. Mọi thống kê học từ dữ liệu (từ vựng và idf của TF-IDF, hiệu chuẩn, trung vị, ngưỡng) chỉ học từ tập huấn luyện, và học lại bên trong từng fold khi cross-validation.
2. Cấu hình được chọn bằng 5-fold cross-validation theo cột fold có sẵn, không chia lại. Điểm cross-validation báo bằng trung bình và độ lệch chuẩn qua năm fold, không kèm khoảng tin cậy.
3. Tập validation chỉ chạy một lần cho mỗi cấu hình đã chọn. Macro F1 trên validation kèm khoảng tin cậy 95% bằng bootstrap 1.000 lần theo tin (hạt giống 42). So sánh hai mô hình dùng paired bootstrap trên cùng các tin; khoảng tin cậy của hiệu số chứa 0 thì kết luận là chưa có bằng chứng khác biệt.
4. Tập test được khóa trong suốt quá trình làm mô hình. G4 đã mở test đúng một lần ngày 11/12/2026 cho TF-IDF + LR, TF-IDF + SVM và PhoBERT seed 42 đã đóng băng. Kết quả chỉ dùng để báo cáo.
5. Giả thuyết, dự đoán và luật chọn của mỗi thí nghiệm được ghi vào sổ đăng ký trước khi chạy. Mọi so sánh đã chạy đều được báo, kể cả so sánh không ủng hộ giả thuyết.

Độ đo chính là Macro F1 (định nghĩa ở mục \ref{sec:metrics-theory}); accuracy và precision, recall, F1 từng lớp báo kèm.

### Phần cứng và hạt giống

TF-IDF với hồi quy logistic và SVM chạy trên CPU, hạt giống 42. PhoBERT chạy trên một GPU NVIDIA T4 của Kaggle; cross-validation dùng hạt giống 42, mô hình cuối chạy với ba hạt giống 42, 43 và 44. Chi tiết tham số và thời gian ở mục \ref{sec:classic-config} và \ref{sec:phobert-method}.
