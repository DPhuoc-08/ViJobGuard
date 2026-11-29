## Hiệu chuẩn xác suất và ngưỡng rà soát
\label{sec:calib-results}

Mục này kiểm tra hai điều: xác suất của mô hình có đọc được như xác suất hay không, và độ chắc của mô hình có chỉ ra được những tin nên để người dùng tự kiểm tra hay không. Phương pháp được trình bày ở mục \ref{sec:calib-theory}. Giả thuyết, dự đoán và cách chọn ngưỡng được ghi vào sổ đăng ký trước khi chạy, cho TF-IDF + LR trước, rồi PhoBERT và TF-IDF + SVM. Mọi lựa chọn (tham số nhiệt độ $T$, ngưỡng $\tau$) chỉ dùng dự đoán ngoài fold trên tập huấn luyện; tập validation chỉ dùng một lần để đánh giá ngưỡng đã chọn và không chạy lại mô hình. $T$ và $\tau$ học trên dự đoán ngoài fold của năm mô hình fold, rồi được áp lên mô hình huấn luyện trên toàn bộ tập huấn luyện; cách làm này giả định mô hình của từng fold và mô hình huấn luyện trên toàn bộ tập huấn luyện có mức hiệu chuẩn gần nhau. PhoBERT ở mục này là mô hình seed 42 huấn luyện trên toàn bộ tập huấn luyện, nên số trên validation là của riêng seed này, không phải của ensemble ba seed ở mục so sánh mô hình. Macro F1 toàn validation của mô hình này đã được biết từ bước chọn cấu hình PhoBERT, trước khi đăng ký phân tích cho PhoBERT; với TF-IDF + SVM cũng vậy. $T$ và $\tau$ không phụ thuộc vào các số đó.

### Hiệu chuẩn trên dự đoán ngoài fold

Bảng \ref{tab:p1-select} tóm tắt bước chọn. TF-IDF + LR và PhoBERT lệch hiệu chuẩn theo hai hướng ngược nhau. TF-IDF + LR có $T$ = 0,761, nhỏ hơn 1: xác suất của nó thấp hơn tỉ lệ đoán đúng, nên temperature scaling làm phân bố nhọn hơn. PhoBERT có $T$ = 1,429, lớn hơn 1: mô hình tự tin quá mức, đúng như nhận xét của \cite{guo2017calibration} về mạng nơ-ron sâu, nên xác suất được làm phẳng lại. Sau hiệu chuẩn, ECE tính bằng cross-fitting giảm từ 0,0633 xuống 0,0174 với TF-IDF + LR và từ 0,1050 xuống 0,0312 với PhoBERT; NLL và điểm Brier, cũng tính bằng cross-fitting, của cả ba mô hình cũng giảm. TF-IDF + SVM có ECE trước temperature scaling thấp nhất trong ba mô hình (0,0417), có thể vì xác suất của nó đã được hiệu chuẩn bằng hàm sigmoid ngay trong từng fold huấn luyện; $T$ = 0,861 vẫn nhỏ hơn 1, và ECE sau hiệu chuẩn là 0,0135. Hình \ref{fig:calibration} cho thấy đường độ tin cậy của PhoBERT trước hiệu chuẩn nằm dưới đường chéo ở hầu hết các khoảng, và sau hiệu chuẩn bám sát đường chéo hơn.

| Mô hình | $T$ | ECE trước | ECE sau | NLL trước | NLL sau | $\tau$ | AURC |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 0,761 | 0,0633 | 0,0174 | 0,8200 | 0,8086 | 0,4928 | 0,2199 |
| PhoBERT | 1,429 | 0,1050 | 0,0312 | 0,7555 | 0,7160 | 0,5869 | 0,1578 |
| TF-IDF + SVM | 0,861 | 0,0417 | 0,0135 | 0,8047 | 0,8013 | 0,5050 | 0,2116 |

Bảng: Hiệu chuẩn và ngưỡng rà soát chọn trên dự đoán ngoài fold của tập huấn luyện. ECE và NLL sau hiệu chuẩn tính bằng cross-fitting; $\tau$ là phân vị 20% của MSP sau hiệu chuẩn. \label{tab:p1-select}

![Biểu đồ độ tin cậy trên dự đoán ngoài fold của ba mô hình, trước và sau temperature scaling](../figures/H14_calibration.png){fig:calibration}

Đường rủi ro–độ phủ (Hình \ref{fig:risk-coverage}) của PhoBERT nằm dưới đường của TF-IDF + LR ở gần như mọi độ phủ, trừ đoạn đầu có độ phủ rất nhỏ, nơi mỗi điểm chỉ gồm vài chục tin nên đường dao động mạnh. AURC của PhoBERT là 0,1578, so với 0,2199 của TF-IDF + LR và 0,2116 của TF-IDF + SVM. Chênh lệch này gồm cả phần do PhoBERT đoán đúng nhiều hơn, không riêng phần do thứ tự độ chắc; các mô hình chưa được so sánh bằng kiểm định có cặp trên đại lượng này.

![Đường rủi ro–độ phủ trên dự đoán ngoài fold của ba mô hình sau hiệu chuẩn](../figures/H15_risk_coverage.png){fig:risk-coverage}

### Ngưỡng rà soát trên tập validation

Ngưỡng $\tau$ chọn theo ngân sách rà soát 20% trên dự đoán ngoài fold được áp nguyên lên tập validation (Bảng \ref{tab:p1-val}). Tỉ lệ tin bị chuyển sang rà soát là 17,9% với TF-IDF + LR, 22,9% với PhoBERT và 20,6% với TF-IDF + SVM, gần với ngân sách nhưng không trùng. Chênh lệch này có thể do phân bố độ chắc trên validation khác trên tập huấn luyện, hoặc do mô hình huấn luyện trên toàn bộ tập huấn luyện có mức tự tin khác các mô hình fold; nhóm chưa tách hai nguyên nhân này. Trên phần giữ lại, Macro F1 của TF-IDF + LR tăng từ 0,6548 lên 0,6965, hiệu số +0,0417 với khoảng tin cậy 95% [+0,0271; +0,0578]; của PhoBERT tăng từ 0,6892 lên 0,7536, hiệu số +0,0644 [+0,0445; +0,0846]; của TF-IDF + SVM tăng từ 0,6364 lên 0,6927, hiệu số +0,0564 [+0,0364; +0,0758]. Cả ba khoảng tin cậy đều không chứa 0. Mốc so sánh là bỏ ngẫu nhiên cùng số tin: Macro F1 phần giữ lại khi đó là 0,6546 [0,6407; 0,6687] với TF-IDF + LR, 0,6892 [0,6735; 0,7045] với PhoBERT và 0,6362 [0,6201; 0,6528] với TF-IDF + SVM, tức là gần như không đổi so với toàn bộ. Như vậy phần tăng đến từ việc xếp tin theo độ chắc, không phải từ việc giữ ít tin hơn. ECE trên validation giảm từ 0,0762 xuống 0,0479 với TF-IDF + LR, từ 0,1010 xuống 0,0364 với PhoBERT, và từ 0,0533 xuống 0,0363 với TF-IDF + SVM.

| Mô hình | Tỉ lệ rà | Macro F1 toàn bộ | Macro F1 giữ lại | Hiệu số [KTC 95%] | Bỏ ngẫu nhiên [95%] |
|---|---|---|---|---|---|
| TF-IDF + LR | 17,9% | 0,6548 | 0,6965 | +0,0417 [+0,0271; +0,0578] | 0,6546 [0,6407; 0,6687] |
| PhoBERT | 22,9% | 0,6892 | 0,7536 | +0,0644 [+0,0445; +0,0846] | 0,6892 [0,6735; 0,7045] |
| TF-IDF + SVM | 20,6% | 0,6364 | 0,6927 | +0,0564 [+0,0364; +0,0758] | 0,6362 [0,6201; 0,6528] |

Bảng: Đánh giá ngưỡng đã chọn trên tập validation (một lần). KTC 95% bootstrap theo tin. \label{tab:p1-val}

### Khi dạng đầu vào thay đổi

Cùng $T$ và $\tau$ được áp lên dự đoán ngoài fold ở hai dạng đầu vào phụ (mục \ref{sec:input-formats}). Ở dạng trang tuyển dụng, tỉ lệ chuyển rà là 21,2% với TF-IDF + LR, 21,1% với PhoBERT và 21,4% với TF-IDF + SVM, gần với ngân sách. Ở dạng bài đăng chỉ có tiêu đề và mô tả, tỉ lệ này tăng lên 33,8%, 34,7% và 29,6%. Điều này khớp với dự đoán đã đăng ký: khi đầu vào khác dạng huấn luyện và ít thông tin hơn, mô hình kém chắc chắn hơn và cơ chế rà soát chuyển nhiều tin hơn cho người dùng. Ở cả hai dạng phụ và cả ba mô hình, Macro F1 trên phần giữ lại vẫn cao hơn trên toàn bộ. Phần còn lại của giả thuyết, rằng lệch hiệu chuẩn tăng khi đổi dạng, không được ủng hộ đều. Với PhoBERT, ECE trước hiệu chuẩn tăng từ 0,1050 lên 0,1279 ở dạng trang tuyển dụng và 0,1154 ở dạng bài đăng. Với TF-IDF + LR, ECE tăng nhẹ lên 0,0667 ở dạng trang tuyển dụng nhưng giảm xuống 0,0410 ở dạng bài đăng. Với TF-IDF + SVM, ECE giảm xuống 0,0389 ở dạng trang tuyển dụng và tăng nhẹ lên 0,0465 ở dạng bài đăng. Sau hiệu chuẩn, ECE của cả ba mô hình ở hai dạng phụ đều dưới 0,04. Hai dạng phụ là mô phỏng, được ghép từ các trường của chính dữ liệu ViReCAX. Các con số này tính trên dự đoán ngoài fold có các cụm tin gần trùng, nên chỉ dùng để thăm dò; dạng phụ không được đo trên validation theo giao thức.

Đối với ứng dụng, kết quả này có hai hệ quả. Thứ nhất, xác suất hiển thị cho người dùng nên là xác suất sau hiệu chuẩn. $T$ và $\tau$ ở đây được học cho mô hình đơn seed 42; nếu ứng dụng dùng ensemble ba seed thì cần học lại hai tham số này cho ensemble, và hiện chưa có dự đoán ngoài fold của ensemble. Thứ hai, chi phí rà soát phụ thuộc vào dạng của tin nhập vào: trên dạng bài đăng mô phỏng, khoảng một phần ba số tin được chuyển rà thay vì một phần năm. Văn bản người dùng dán vào ứng dụng đi qua bước chuẩn hóa văn bản tự do chứ không qua hàm ghép trường, nên tỉ lệ rà thực tế trong ứng dụng cần đo riêng trên văn bản tự do và ảnh OCR.
