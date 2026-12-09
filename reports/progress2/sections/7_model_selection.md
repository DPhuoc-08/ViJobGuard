## Chọn mô hình tốt nhất
\label{sec:model-selection}

### Luật chọn

Luật chọn được chốt trong kế hoạch của nhóm trước khi chạy validation cho TF-IDF + SVM và PhoBERT; riêng TF-IDF + hồi quy logistic đã chạy validation từ Báo cáo tiến độ 1, trước khi có luật. Mỗi họ mô hình có đúng một ứng viên. Ứng viên là cấu hình được chọn bằng cross-validation của họ đó, và đã chạy validation một lần. Mô hình được chọn là ứng viên có Macro F1 trên validation cao nhất. Nếu khoảng tin cậy 95% theo paired bootstrap của hiệu số giữa ứng viên đứng đầu và ứng viên rẻ hơn kế tiếp có chứa 0, báo cáo viết "chưa có bằng chứng khác biệt" và chọn theo ràng buộc triển khai: độ trễ trên CPU và bộ nhớ. Thứ tự chi phí từ rẻ đến đắt là TF-IDF + hồi quy logistic, TF-IDF + SVM tuyến tính, PhoBERT, rồi PhoBERT kết hợp đặc trưng rủi ro. Ngoài ra, mô hình được chọn phải chạy được trên văn bản tự do. Văn bản tự do không có trường, nên nếu mô hình kết hợp được chọn, ứng dụng dùng biến thể bỏ nhóm cờ thiếu trường, và báo cáo ghi số của cả hai bản.

Với PhoBERT, ứng viên là lần chạy seed 42 huấn luyện trên toàn bộ tập huấn luyện. Đây là seed đã chạy cross-validation theo cấu hình đăng ký trước. Vì vậy nó có dự đoán ngoài fold để học tham số nhiệt độ và ngưỡng rà soát (mục \ref{sec:calib-results}), và là mô hình được đóng băng cho test (mục \ref{sec:setup}). Seed này không được chọn theo điểm validation, dù điểm của nó cao nhất trong ba seed: việc dùng seed 42 làm đại diện khi tính khoảng tin cậy đã được ghi vào sổ đăng ký thí nghiệm ngày 21/11, trước khi chạy validation, và việc đóng băng seed 42 dựa trên dự đoán ngoài fold, không dựa trên điểm validation. Sau khi có số validation, sổ đăng ký được bổ sung: câu hỏi nghiên cứu thứ nhất dùng mô hình gộp làm số chính và không dựa kết luận vào khoảng tin cậy của riêng một seed (mục \ref{sec:rq1}). Luật chọn mô hình vẫn dùng seed 42 vì đây là mô hình được đóng băng; vì vậy kết luận chọn mô hình dưới đây được kiểm lại bằng mô hình gộp. Mô hình gộp ba seed chỉ dùng để trả lời câu hỏi nghiên cứu thứ nhất. Mô hình gộp không có dự đoán ngoài fold, nên không có tham số hiệu chuẩn hợp lệ và không phải ứng viên. Cùng quy ước áp cho mô hình kết hợp: ứng viên là lần chạy seed 42.

### Áp dụng luật

| Mô hình | Macro F1 validation [KTC 95%] | Hiệu số với ứng viên rẻ hơn kế tiếp [KTC 95%] | Chạy trên văn bản tự do |
|---|---|---|---|
| TF-IDF + LR | 0,6548 [0,6246; 0,6846] | không áp dụng | có |
| TF-IDF + SVM | 0,6364 [0,6050; 0,6674] | SVM − LR: −0,0184 [−0,0374; +0,0018] | có |
| PhoBERT (seed 42) | 0,6892 [0,6586; 0,7193] | PhoBERT − SVM: +0,0528 [+0,0218; +0,0834] | có |
| PhoBERT + đặc trưng | chưa có kết quả | không áp dụng | biến thể bỏ cờ thiếu trường |

Bảng: Ứng viên của từng họ mô hình trên validation (mỗi lần chạy chỉ đọc validation một lần; PhoBERT có ba seed, ứng viên là seed 42). KTC 95% theo bootstrap 1.000 lần trên tin; hiệu số theo paired bootstrap. \label{tab:model-selection}

Bảng \ref{tab:model-selection} tóm tắt các ứng viên. Với ba họ mô hình có số, luật cho kết quả như sau. Thứ nhất, PhoBERT seed 42 có Macro F1 validation cao nhất, 0,6892. Thứ hai, ứng viên rẻ hơn kế tiếp là TF-IDF + SVM; hiệu số PhoBERT − SVM là +0,0528 [+0,0218; +0,0834], khoảng này không chứa 0, nên theo đúng câu chữ của luật, PhoBERT được chọn mà không phải xét đến độ trễ và bộ nhớ. Thứ ba, PhoBERT chạy được trên văn bản tự do. Giữa hai mô hình cổ điển, hiệu số SVM − LR chứa 0, nên chưa có bằng chứng khác biệt.

Ưu thế của PhoBERT so với TF-IDF + LR kém chắc chắn hơn so với SVM. Với seed 42, hiệu số so với TF-IDF + LR là +0,0344 [+0,0047; +0,0646], không chứa 0. Với mô hình gộp ba seed (+0,0280 [−0,0015; +0,0581]), seed 43 (+0,0086 [−0,0210; +0,0412]) và seed 44 (+0,0264 [−0,0061; +0,0555]), khoảng tin cậy chứa 0 (mục \ref{sec:rq1}). Nếu luật so với TF-IDF + LR thay vì SVM, kết quả phụ thuộc đại diện của PhoBERT: với seed 42 khoảng tin cậy không chứa 0, còn với mô hình gộp hay seed 43, 44 thì là “chưa có bằng chứng khác biệt”, và lựa chọn khi đó phải dựa vào độ trễ và bộ nhớ, hai tiêu chí nghiêng về TF-IDF + LR. Khi so với SVM như luật quy định, mô hình gộp cho cùng kết luận với seed 42: hiệu số +0,0464 [+0,0149; +0,0770], không chứa 0. Vì vậy báo cáo chỉ khẳng định Macro F1 của PhoBERT cao hơn TF-IDF + SVM với khoảng tin cậy không chứa 0; so với TF-IDF + LR, ưu thế của PhoBERT chưa chắc chắn.

Mô hình kết hợp PhoBERT với đặc trưng rủi ro đã có mã huấn luyện nhưng chưa có kết quả cross-validation và validation trước hạn chốt danh sách mô hình đóng băng (CN 06/12). Vì vậy mô hình này không phải ứng viên, không được đánh giá trên test, và câu hỏi nghiên cứu thứ hai chưa có câu trả lời trong báo cáo này (mục \ref{sec:rq2}). Kết quả của mô hình kết hợp, nếu có sau này, chỉ được báo trên cross-validation và validation, không dùng tập test đã mở để chọn hay so sánh.

### Các yếu tố khác được xét

Luật chọn chỉ dùng Macro F1 trên validation và ràng buộc triển khai. Các kết quả dưới đây không thay đổi lựa chọn, nhưng cần được đọc cùng với lựa chọn đó.

- **Hiệu chuẩn và rà soát.** PhoBERT tự tin quá mức trước hiệu chuẩn, còn TF-IDF + LR và TF-IDF + SVM thiếu tự tin; sau hiệu chuẩn, ECE của cả ba mô hình đều giảm. Trên dự đoán ngoài fold, AURC của PhoBERT (0,1578) thấp hơn của TF-IDF + LR (0,2199) và TF-IDF + SVM (0,2116); AURC gồm cả phần do mô hình đoán đúng nhiều hơn, không riêng phần do thứ tự độ chắc. Trên validation, ngưỡng rà soát chuyển 22,9% số tin sang rà soát với PhoBERT, 17,9% với TF-IDF + LR và 20,6% với TF-IDF + SVM; Macro F1 của phần giữ lại tăng so với toàn bộ validation lần lượt +0,0644, +0,0417 và +0,0564 (mục \ref{sec:calib-results}). Tỉ lệ chuyển rà khác nhau nên các mức tăng này không so được trực tiếp: giữ lại ít tin hơn tự nhiên cho Macro F1 phần giữ lại cao hơn. Các mô hình chưa được so sánh có kiểm định trên các đại lượng này.
- **Độ bền theo dạng đầu vào.** Khi đầu vào khác dạng huấn luyện, PhoBERT giảm nhiều hơn hai mô hình cổ điển, nhưng Macro F1 CV trung bình của PhoBERT vẫn cao hơn ở cả ba dạng (mục \ref{sec:input-formats}). Đây là so sánh mô tả, không có kiểm định.
- **Độ bền với OCR.** Trên 300 ảnh chụp màn hình thật, tỉ lệ tin đổi dự đoán khi thay bản chép chuẩn bằng văn bản OCR là 21,0% [16,0; 26,0] với PhoBERT, so với 10,0% [6,7; 13,3] với TF-IDF + LR và 11,7% [8,0; 15,7] với TF-IDF + SVM (mục \ref{sec:rq3-protocol}). Đây là bất lợi của PhoBERT đối với ứng dụng nhận ảnh. Đây là so sánh mô tả, không có kiểm định và không thay đổi luật chọn.
- **Chất lượng nhãn.** Khoảng một phần năm số tin huấn luyện bị gắn cờ có nhãn đáng ngờ (mục \ref{sec:label-quality}). Tỉ lệ này chỉ đo trên tập huấn luyện; nếu validation có mức nhiễu nhãn tương tự, các chênh lệch nhỏ giữa mô hình trên validation cần được đọc cùng giới hạn này.

### Hạn chế

Validation chỉ có 1.000 tin, nên khoảng tin cậy rộng. Ưu thế của PhoBERT so với TF-IDF + LR phụ thuộc seed. Luật chọn chỉ so ứng viên đứng đầu với ứng viên rẻ hơn kế tiếp, không so mọi cặp. Độ trễ và bộ nhớ chưa được đo vì theo câu chữ của luật thì chưa cần đến, dù chúng sẽ quyết định lựa chọn nếu so với TF-IDF + LR. Các mô hình đã đóng băng được đánh giá trên test đúng một lần, sau khi lựa chọn đã chốt (mục \ref{sec:test-results}); không có lựa chọn nào dựa trên test.
