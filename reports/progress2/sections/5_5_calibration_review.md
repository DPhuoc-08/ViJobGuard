## Hiệu chuẩn xác suất và ngưỡng rà soát
\label{sec:calib-results}

Mục này kiểm tra hai điều: xác suất của mô hình có đọc được như xác suất hay không, và độ chắc của mô hình có chỉ ra được những tin nên để người dùng tự kiểm tra hay không. Phương pháp được trình bày ở mục \ref{sec:calib-theory}. Giả thuyết, dự đoán và cách chọn ngưỡng được ghi vào sổ đăng ký trước khi chạy, cho TF-IDF + LR trước và PhoBERT sau. Mọi lựa chọn (tham số nhiệt độ $T$, ngưỡng $\tau$) chỉ dùng dự đoán ngoài fold trên tập huấn luyện; tập validation chỉ dùng một lần để đánh giá ngưỡng đã chọn và không chạy lại mô hình. PhoBERT ở mục này là lần chạy seed 42, cùng seed với dự đoán ngoài fold, nên số trên validation là của riêng seed này, không phải trung bình ba seed ở mục so sánh mô hình.

### Hiệu chuẩn trên dự đoán ngoài fold

Bảng \ref{tab:p1-select} tóm tắt bước chọn. Hai mô hình lệch hiệu chuẩn theo hai hướng ngược nhau. TF-IDF + LR có $T$ = 0,761, nhỏ hơn 1: xác suất của nó thấp hơn tỉ lệ đoán đúng, nên temperature scaling làm phân bố nhọn hơn. PhoBERT có $T$ = 1,429, lớn hơn 1: mô hình tự tin quá mức, đúng như nhận xét của \cite{guo2017calibration} về mạng nơ-ron sâu, nên xác suất được làm phẳng lại. Sau hiệu chuẩn, ECE tính bằng cross-fitting giảm từ 0,0633 xuống 0,0174 với TF-IDF + LR và từ 0,1050 xuống 0,0312 với PhoBERT; NLL và điểm Brier của cả hai mô hình cũng giảm. Hình \ref{fig:calibration} cho thấy đường độ tin cậy của PhoBERT trước hiệu chuẩn nằm dưới đường chéo ở hầu hết các khoảng, và sau hiệu chuẩn bám sát đường chéo hơn.

| Mô hình | $T$ | ECE trước | ECE sau | NLL trước | NLL sau | $\tau$ | AURC |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 0,761 | 0,0633 | 0,0174 | 0,8200 | 0,8086 | 0,4928 | 0,2199 |
| PhoBERT | 1,429 | 0,1050 | 0,0312 | 0,7555 | 0,7160 | 0,5869 | 0,1578 |

Bảng: Hiệu chuẩn và ngưỡng rà soát chọn trên dự đoán ngoài fold của tập huấn luyện. ECE sau hiệu chuẩn tính bằng cross-fitting; $\tau$ là phân vị 20% của MSP sau hiệu chuẩn. \label{tab:p1-select}

Đường rủi ro–độ phủ (Hình \ref{fig:risk-coverage}) của PhoBERT nằm dưới đường của TF-IDF + LR ở gần như mọi độ phủ, trừ đoạn đầu có độ phủ rất nhỏ, nơi mỗi điểm chỉ gồm vài chục tin nên đường dao động mạnh. AURC của PhoBERT là 0,1578 so với 0,2199 của TF-IDF + LR. Chênh lệch này gồm cả phần do PhoBERT đoán đúng nhiều hơn, không riêng phần do thứ tự độ chắc; hai mô hình chưa được so sánh bằng kiểm định có cặp trên đại lượng này.

### Ngưỡng rà soát trên tập validation

Ngưỡng $\tau$ chọn theo ngân sách rà soát 20% trên dự đoán ngoài fold được áp nguyên lên tập validation (Bảng \ref{tab:p1-val}). Tỉ lệ tin bị chuyển sang rà soát là 17,9% với TF-IDF + LR và 22,9% với PhoBERT, gần với ngân sách nhưng không trùng, vì phân bố độ chắc trên validation khác trên tập huấn luyện. Trên phần giữ lại, Macro F1 của TF-IDF + LR tăng từ 0,6548 lên 0,6965, hiệu số +0,0417 với khoảng tin cậy 95% [+0,0271; +0,0578]; của PhoBERT tăng từ 0,6892 lên 0,7536, hiệu số +0,0644 [+0,0445; +0,0846]. Cả hai khoảng tin cậy đều không chứa 0. Mốc so sánh là bỏ ngẫu nhiên cùng số tin: Macro F1 phần giữ lại khi đó là 0,6546 [0,6407; 0,6687] với TF-IDF + LR và 0,6892 [0,6735; 0,7045] với PhoBERT, tức là gần như không đổi so với toàn bộ. Như vậy phần tăng đến từ việc xếp tin theo độ chắc, không phải từ việc giữ ít tin hơn. ECE trên validation giảm từ 0,0762 xuống 0,0479 với TF-IDF + LR và từ 0,1010 xuống 0,0364 với PhoBERT.

| Mô hình | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Bỏ ngẫu nhiên [95%] |
|---|---|---|---|---|---|
| TF-IDF + LR | 17,9% | 0,6548 | 0,6965 | +0,0417 [+0,0271; +0,0578] | 0,6546 [0,6407; 0,6687] |
| PhoBERT | 22,9% | 0,6892 | 0,7536 | +0,0644 [+0,0445; +0,0846] | 0,6892 [0,6735; 0,7045] |

Bảng: Đánh giá ngưỡng đã chọn trên tập validation (một lần). KTC 95% bootstrap theo tin. \label{tab:p1-val}

### Khi dạng đầu vào thay đổi

Cùng $T$ và $\tau$ được áp lên dự đoán ngoài fold ở hai dạng đầu vào phụ (mục \ref{sec:input-formats}). Ở dạng trang tuyển dụng, tỉ lệ chuyển rà là 21,2% với TF-IDF + LR và 21,1% với PhoBERT, gần với ngân sách. Ở dạng bài đăng chỉ có tiêu đề và mô tả, tỉ lệ này tăng lên 33,8% và 34,7%. Điều này khớp với dự đoán đã đăng ký: khi đầu vào thiếu thông tin, mô hình kém chắc chắn hơn và cơ chế rà soát chuyển nhiều tin hơn cho người dùng. Ở cả hai dạng phụ, Macro F1 trên phần giữ lại vẫn cao hơn trên toàn bộ, và ECE sau hiệu chuẩn vẫn dưới 0,04. Các con số này tính trên dự đoán ngoài fold có các cụm tin gần trùng, nên chỉ dùng để thăm dò; dạng phụ không được đo trên validation theo giao thức.

Đối với ứng dụng, kết quả này có hai hệ quả. Thứ nhất, xác suất hiển thị cho người dùng nên là xác suất sau hiệu chuẩn. Thứ hai, chi phí rà soát thực tế phụ thuộc vào cách người dùng nhập tin: nếu chỉ dán tiêu đề và mô tả, khoảng một phần ba số tin sẽ được khuyến nghị tự kiểm tra thay vì một phần năm.
