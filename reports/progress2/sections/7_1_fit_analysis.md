## Overfitting và underfitting
\label{sec:fit-analysis}

Mỗi ô ghi Macro F1 / Accuracy trên đầu vào có cấu trúc. Điểm train đo trên chính dữ liệu đã dùng để huấn luyện. CV là trung bình trên các fold giữ lại; val và test dùng lần huấn luyện trên toàn train. Với PhoBERT, nhóm đo train bằng checkpoint seed 42 đã đóng băng.

| Mô hình | Train (in-sample) | CV | Val | Test |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0,8542 / 0,8582 | 0,6336 / 0,6480 | 0,6548 / 0,6680 | 0,6316 / 0,6489 |
| TF-IDF + SVM | 0,9572 / 0,9583 | 0,6303 / 0,6562 | 0,6364 / 0,6600 | 0,6121 / 0,6424 |
| PhoBERT seed 42 | 0,8064 / 0,8176 | 0,6921 / 0,7075 | 0,6892 / 0,7070 | 0,6921 / 0,7103 |

Điểm train của cả ba mô hình đều cao hơn điểm CV, val và test. Chênh lệch giữa điểm train và test lớn nhất ở SVM, rồi đến LR và PhoBERT trên cả hai độ đo. Đây là dấu hiệu quá khớp. Khoảng cách còn có thể phản ánh khác biệt giữa các tập và nhiễu nhãn (mục \ref{sec:label-quality}); không định lượng được đóng góp riêng của từng nguyên nhân.

LR và SVM dùng hệ số điều chuẩn C chọn bằng CV (mục \ref{sec:classic-config}). PhoBERT dùng dropout 0,1 ở tầng ẩn và attention theo cấu hình checkpoint. Số epoch được chốt theo Macro F1 trên fold giữ lại (mục \ref{sec:learning-curves}) trước khi huấn luyện trên toàn train. Khi chạy lại CV để ghi thêm số đo trên phần huấn luyện, khoảng cách Macro F1 giữa train và fold giữ lại tăng từ 0,0192 ở epoch 1 lên 0,1196 ở epoch 4 (mục \ref{sec:learning-curves}); điểm in-sample trong bảng là của checkpoint cuối học trên toàn tập huấn luyện. Kết quả test chỉ dùng để đối chiếu (mục \ref{sec:test-results}).
