## So sánh các mô hình trên cross-validation và validation
\label{sec:main-results}

Mục này so sánh ba họ mô hình trên cùng dữ liệu v2, cùng độ đo Macro F1 và cùng hai chế độ: cross-validation 5 fold trên tập huấn luyện và một lần chạy trên validation. Ba họ là TF-IDF kết hợp hồi quy logistic (LR), TF-IDF kết hợp SVM tuyến tính đã hiệu chuẩn, và PhoBERT tinh chỉnh với hạt giống 42. Mô hình kết hợp PhoBERT với đặc trưng rủi ro chưa có kết quả validation tại thời điểm viết, nên chưa vào bảng; khi có sẽ thêm một dòng. Mục này chỉ dùng cross-validation và validation; các lựa chọn mô hình không dùng tập test.

### Độ đo

Macro F1 và F1 từng lớp được định nghĩa ở mục \ref{sec:metrics-theory}. Nhãn không cân bằng: trên validation CLEAN có 447 tin, WARNING 307 và SEEDING 246 (lớp CLEAN chiếm 44,7%). Accuracy vì vậy thưởng cho việc đoán đúng lớp đông; Macro F1 buộc hai lớp cần cảnh báo (WARNING, SEEDING) có trọng số ngang CLEAN, đúng với mục tiêu của đồ án. Accuracy và P, R, F1 từng lớp vẫn được báo kèm.

### Bảng so sánh chính

Cross-validation báo trung bình ± độ lệch chuẩn qua năm fold theo cột fold. Validation báo Macro F1 kèm khoảng tin cậy 95% bootstrap 1.000 lần theo tin. Mỗi cấu hình chạy trên validation đúng một lần.

| Mô hình | Macro F1 CV | Accuracy CV | Macro F1 validation [KTC 95%] | Accuracy validation |
|---|---|---|---|---|
| TF-IDF + LR | 0,6336 ± 0,0157 | 0,6480 ± 0,0166 | 0,6548 [0,6246; 0,6846] | 0,6680 |
| TF-IDF + SVM | 0,6303 ± 0,0160 | 0,6562 ± 0,0156 | 0,6364 [0,6050; 0,6674] | 0,6600 |
| PhoBERT (hạt giống 42) | 0,6921 ± 0,0159 | 0,7075 ± 0,0185 | 0,6892 [0,6586; 0,7193] | 0,7070 |

Bảng: Macro F1 và accuracy của ba họ mô hình (tỉ lệ trong khoảng 0–1; cross-validation ghi trung bình ± độ lệch chuẩn). \label{tab:main-compare}

Bảng \ref{tab:main-perclass} cho precision, recall và F1 từng lớp trên validation.

| Mô hình | Lớp | Precision | Recall | F1 |
|---|---|---|---|---|
| TF-IDF + LR | CLEAN | 0,7040 | 0,7450 | 0,7239 |
| TF-IDF + LR | WARNING | 0,6890 | 0,5700 | 0,6239 |
| TF-IDF + LR | SEEDING | 0,5861 | 0,6504 | 0,6166 |
| TF-IDF + SVM | CLEAN | 0,6685 | 0,8031 | 0,7297 |
| TF-IDF + SVM | WARNING | 0,6692 | 0,5668 | 0,6138 |
| TF-IDF + SVM | SEEDING | 0,6256 | 0,5163 | 0,5657 |
| PhoBERT (hạt giống 42) | CLEAN | 0,7495 | 0,8098 | 0,7785 |
| PhoBERT (hạt giống 42) | WARNING | 0,7534 | 0,5375 | 0,6274 |
| PhoBERT (hạt giống 42) | SEEDING | 0,6040 | 0,7317 | 0,6618 |

Bảng: Precision, recall và F1 từng lớp trên validation. \label{tab:main-perclass}

### Hiệu số giữa các mô hình

Hiệu số Macro F1 trên validation được tính bằng paired bootstrap 1.000 lần theo tin, cùng mẫu cho cả hai mô hình, lấy TF-IDF + SVM làm mô hình gốc vì đây là ứng viên rẻ hơn kế tiếp của PhoBERT (luật chọn ở mục \ref{sec:model-selection}).

| Mô hình | Hiệu số so với SVM | KTC 95% | Kết luận |
|---|---|---|---|
| PhoBERT (hạt giống 42) | +0,0528 | [+0,0218; +0,0834] | KTC không chứa 0 |
| TF-IDF + LR | +0,0184 | [−0,0018; +0,0374] | KTC chứa 0: chưa có bằng chứng khác biệt |

Bảng: Hiệu số Macro F1 trên validation so với TF-IDF + SVM. \label{tab:main-delta}

PhoBERT cao hơn SVM 0,0528 với khoảng tin cậy không chứa 0, nên trên validation có bằng chứng PhoBERT hơn SVM. LR và SVM thì chưa có bằng chứng khác biệt. Trên cross-validation, hai mô hình TF-IDF chênh nhau 0,0033, nhỏ hơn một độ lệch chuẩn (0,0157 đến 0,0160); đây là so sánh mô tả, không kiểm định. PhoBERT ở cross-validation cao hơn LR 0,0585 (hiệu số theo fold ở mục \ref{sec:rq1}). Số của ba hạt giống và mô hình gộp nằm ở mục \ref{sec:rq1}; mô hình gộp có Macro F1 validation 0,6828 [0,6536; 0,7122], hiệu số so với SVM +0,0464 [+0,0149; +0,0770].

### Ma trận nhầm lẫn

Hình \ref{fig:main-confusion} là ma trận nhầm lẫn trên validation của ba mô hình (kèm mô hình gộp). Mỗi ô ghi số tin và tỉ lệ theo hàng (nhãn thật).

![Ma trận nhầm lẫn trên validation](../figures/H12_confusion.png){fig:main-confusion}

Cả ba mô hình đều nhầm nhiều nhất sang CLEAN. Với TF-IDF + SVM, 82 trong 246 tin SEEDING (33,3%) bị đoán CLEAN và 96 trong 307 tin WARNING (31,3%) bị đoán CLEAN. Với TF-IDF + LR, cặp nhầm nhiều nhất là WARNING thành CLEAN: 83 trong 307 tin (27,0%). Với PhoBERT, cặp đó là WARNING thành CLEAN với 80 trong 307 tin (26,1%), kế đó là WARNING thành SEEDING với 62 tin (20,2%). PhoBERT giảm rõ lỗi SEEDING thành CLEAN, từ 82 xuống 41 tin (33,3% xuống 16,7%), nhưng WARNING vẫn là lớp có recall thấp nhất ở LR (0,5700) và PhoBERT (0,5375); ở SVM, lớp có recall thấp nhất là SEEDING (0,5163), còn WARNING là 0,5668.

### Nhận xét

Trên cross-validation và validation, thứ tự Macro F1 giống nhau: PhoBERT cao nhất, hai mô hình TF-IDF thấp hơn và gần nhau. Accuracy trên cross-validation xếp SVM (0,6562) trên LR (0,6480), ngược với thứ tự Macro F1 của hai mô hình này; trên validation LR cao hơn SVM ở cả hai độ đo. Phần lợi của PhoBERT đến chủ yếu từ lớp SEEDING (F1 0,6618 so với 0,5657 của SVM và 0,6166 của LR) và CLEAN; F1 lớp WARNING của ba mô hình chênh nhau dưới 0,014. Một giải thích khả dĩ là PhoBERT đọc được ngữ cảnh mà n-gram bỏ qua, nhưng nhóm chưa có phép kiểm riêng cho giải thích này. PhoBERT đổi lại bằng precision SEEDING thấp hơn (0,6040) và recall WARNING thấp nhất, tức mô hình tốt nhất vẫn bỏ sót gần một nửa số tin WARNING (142 trong 307 tin); nguyên nhân được phân tích ở mục \ref{sec:error-analysis}. Mô hình được chọn cho ứng dụng nêu ở mục \ref{sec:model-selection}.
