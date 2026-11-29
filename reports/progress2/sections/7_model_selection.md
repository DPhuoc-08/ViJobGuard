## Chọn mô hình tốt nhất
\label{sec:model-selection}

<!-- KHUNG: phần trong [ ] chờ mô hình kết hợp; xóa dòng này khi điền xong -->

### Luật chọn

Luật chọn được chốt trong kế hoạch của nhóm trước khi chạy validation cho bất kỳ mô hình nào. Mỗi họ mô hình có đúng một ứng viên. Ứng viên là cấu hình được chọn bằng cross-validation của họ đó, và đã chạy validation một lần. Mô hình được chọn là ứng viên có Macro F1 trên validation cao nhất. Nếu khoảng tin cậy 95% theo paired bootstrap của hiệu số giữa ứng viên đứng đầu và ứng viên rẻ hơn kế tiếp có chứa 0, báo cáo viết "chưa có bằng chứng khác biệt" và chọn theo ràng buộc triển khai: độ trễ trên CPU và bộ nhớ. Thứ tự chi phí từ rẻ đến đắt là TF-IDF + hồi quy logistic, TF-IDF + SVM tuyến tính, PhoBERT, rồi PhoBERT kết hợp đặc trưng rủi ro. Ngoài ra, mô hình được chọn phải chạy được trên văn bản tự do. Văn bản tự do không có trường, nên nếu mô hình kết hợp được chọn, ứng dụng dùng biến thể bỏ nhóm cờ thiếu trường, và báo cáo ghi số của cả hai bản.

Với PhoBERT, ứng viên là lần chạy seed 42 huấn luyện trên toàn bộ tập huấn luyện. Đây là seed đã chạy cross-validation theo cấu hình đăng ký trước. Vì vậy nó có dự đoán ngoài fold để học tham số nhiệt độ và ngưỡng rà soát (mục \ref{sec:calib-results}), và là mô hình được đóng băng cho test (mục \ref{sec:final-plan}). Seed này không được chọn theo điểm validation, dù điểm của nó cao nhất trong ba seed. Mô hình gộp ba seed chỉ dùng để trả lời câu hỏi nghiên cứu thứ nhất. Mô hình gộp không có dự đoán ngoài fold, nên không có tham số hiệu chuẩn hợp lệ và không phải ứng viên. Cùng quy ước áp cho mô hình kết hợp: ứng viên là lần chạy seed 42.

### Áp dụng luật

| Mô hình | Macro F1 validation [KTC 95%] | Hiệu số với ứng viên rẻ hơn kế tiếp [KTC 95%] | Chạy trên văn bản tự do |
|---|---|---|---|
| TF-IDF + LR | 0,6548 [0,6246; 0,6846] | không áp dụng | có |
| TF-IDF + SVM | 0,6364 [0,6050; 0,6674] | LR − SVM: +0,0184 [−0,0018; +0,0374] | có |
| PhoBERT (seed 42) | 0,6892 [0,6586; 0,7193] | PhoBERT − SVM: +0,0528 [+0,0218; +0,0834] | có |
| PhoBERT + đặc trưng | [chờ mô hình kết hợp] | [chờ, so với PhoBERT seed 42] | biến thể bỏ cờ thiếu trường |

Bảng: Ứng viên của từng họ mô hình trên validation (một lần mỗi mô hình). KTC 95% theo bootstrap 1.000 lần trên tin; hiệu số theo paired bootstrap. \label{tab:model-selection}

Bảng \ref{tab:model-selection} tóm tắt các ứng viên. Với ba họ mô hình đã có số, luật cho kết quả như sau. Thứ nhất, PhoBERT seed 42 có Macro F1 validation cao nhất, 0,6892. Thứ hai, ứng viên rẻ hơn kế tiếp là TF-IDF + SVM; hiệu số PhoBERT − SVM là +0,0528 [+0,0218; +0,0834], khoảng này không chứa 0, nên PhoBERT được chọn mà không cần xét độ trễ và bộ nhớ. Thứ ba, PhoBERT chạy được trên văn bản tự do. Kết luận này không phụ thuộc vào việc so với SVM hay với hồi quy logistic: so với TF-IDF + LR, hiệu số của PhoBERT seed 42 là +0,0344 [+0,0047; +0,0646], cũng không chứa 0. Giữa hai mô hình cổ điển, hiệu số LR − SVM chứa 0, nên chưa có bằng chứng khác biệt.

Kết luận trên phụ thuộc seed: với mô hình gộp và hai seed còn lại của PhoBERT, khoảng tin cậy của hiệu số so với TF-IDF + LR chứa 0 (mục \ref{sec:rq1}). Mô hình gộp vẫn cao hơn SVM: hiệu số +0,0464 [+0,0149; +0,0770].

[Mô hình kết hợp, viết khi có số: nếu Macro F1 validation của nó cao hơn PhoBERT seed 42 và khoảng tin cậy của hiệu số không chứa 0 thì chọn mô hình kết hợp và ghi số của biến thể bỏ cờ thiếu trường; nếu khoảng chứa 0 thì viết "chưa có bằng chứng khác biệt" và chọn theo độ trễ trên CPU và bộ nhớ; nếu thấp hơn thì giữ PhoBERT.]

### Các yếu tố khác được xét

Luật chọn chỉ dùng Macro F1 trên validation và ràng buộc triển khai. Các kết quả dưới đây không thay đổi lựa chọn, nhưng cần được đọc cùng với lựa chọn đó.

- **Hiệu chuẩn và rà soát.** PhoBERT tự tin quá mức trước hiệu chuẩn, còn TF-IDF + LR và TF-IDF + SVM thiếu tự tin; sau hiệu chuẩn, ECE của cả ba mô hình đều giảm. AURC của PhoBERT (0,1578) thấp hơn của TF-IDF + LR (0,2199) và TF-IDF + SVM (0,2116). Trên validation, phần tin được giữ lại theo ngưỡng rà soát đạt Macro F1 0,7536 với PhoBERT, so với 0,6965 với TF-IDF + LR và 0,6927 với TF-IDF + SVM (mục \ref{sec:calib-results}). Các mô hình chưa được so sánh có kiểm định trên các đại lượng này.
- **Độ bền theo dạng đầu vào.** Khi đầu vào khác dạng huấn luyện, PhoBERT giảm nhiều hơn hai mô hình cổ điển, nhưng Macro F1 CV trung bình của PhoBERT vẫn cao hơn ở cả ba dạng (mục \ref{sec:input-formats}). Đây là so sánh mô tả, không có kiểm định.
- **Chất lượng nhãn.** Khoảng một phần năm số tin huấn luyện bị gắn cờ có nhãn đáng ngờ (mục \ref{sec:label-quality}). Vì vậy các chênh lệch nhỏ giữa mô hình trên validation cần được đọc cùng giới hạn này.

### Hạn chế

Validation chỉ có 1.000 tin, nên khoảng tin cậy rộng. Kết luận cho PhoBERT phụ thuộc seed. Luật chọn chỉ so ứng viên đứng đầu với ứng viên rẻ hơn kế tiếp, không so mọi cặp. Độ trễ và bộ nhớ chưa được đo vì luật chưa cần đến; nếu mô hình kết hợp hòa với PhoBERT, hai đại lượng này sẽ được đo trước khi chọn. Mô hình được chọn sẽ được đánh giá trên test một lần sau khi nộp báo cáo này (mục \ref{sec:final-plan}); không có lựa chọn nào dựa trên test.
