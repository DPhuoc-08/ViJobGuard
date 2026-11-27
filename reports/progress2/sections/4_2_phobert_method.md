## Mô hình PhoBERT tinh chỉnh
\label{sec:phobert-method}

PhoBERT được chọn làm mô hình ngữ cảnh để đối chiếu với mô hình cơ sở TF-IDF kết hợp hồi quy logistic. Lý do chọn: đây là mô hình đơn ngữ được tiền huấn luyện cho tiếng Việt \cite{nguyen2020phobert}, cỡ bản base đủ nhỏ để huấn luyện nhiều lần trên một GPU miễn phí, và bài báo ViReCAX cũng dùng đúng bản này \cite{nguyen2026virecax}. Cơ sở lý thuyết đã trình bày ở mục \ref{sec:phobert-theory}.

### Từ một tin đến đầu vào của mô hình

Mỗi tin đi qua bốn bước, giống nhau khi huấn luyện và khi đánh giá.

1. **Dựng văn bản.** 19 trường của tin được ghép theo thứ tự cố định gồm bốn nhóm: (i) tiêu đề, ngành nghề; (ii) mô tả, kinh nghiệm, học vấn, chứng chỉ, quyền lợi; (iii) tên công ty, địa điểm, số điện thoại, tên người liên hệ; (iv) số lượng tuyển, loại hợp đồng, loại lương, lương tối thiểu, lương tối đa, giới tính, tuổi tối thiểu, tuổi tối đa. Mỗi trường có tên trường đứng trước, các trường cách nhau bằng `</s>`, trường thiếu được ghi "(trống)". Các cột nhãn không bao giờ được đưa vào văn bản.
2. **Chuẩn hóa.** Các trường đã qua làm sạch nền từ trước (bỏ thẻ HTML, chuẩn hóa Unicode NFC). Chuỗi ghép được bỏ biểu tượng cảm xúc, chuyển chữ thường và gộp khoảng trắng, theo cách tiền xử lý của bài báo ViReCAX \cite{nguyen2026virecax}. Số điện thoại và tên người liên hệ đã được tác giả dữ liệu che sẵn.
3. **Tách từ.** VnCoreNLP \cite{vu2018vncorenlp} tách từ cho toàn bộ văn bản. Dấu phân cách `</s>` được thay tạm bằng một ký hiệu khác trước khi tách rồi khôi phục, vì bộ tách từ làm hỏng chuỗi này. Kết quả được lưu theo nội dung văn bản để các lần chạy sau dùng lại và cho cùng đầu vào.
4. **Mã hóa và cắt.** Bộ mã hóa của PhoBERT chia từ thành đơn vị con và cắt ở 256 token: giữ phần đầu, bỏ phần cuối. Trong mỗi lô, các chuỗi được đệm đến chiều dài của chuỗi dài nhất trong lô.

Văn bản tự do (người dùng dán vào ứng dụng, văn bản đọc từ ảnh) không đi qua bước dựng văn bản: theo quy ước chung, loại đầu vào này chỉ được chuẩn hóa rồi tách từ, không được gán tên trường và không được điền "(trống)" cho các trường không có.

**Ảnh hưởng của giới hạn 256 token.** Trên tập huấn luyện, 41,8% số tin dài hơn 256 token, và tỉ lệ này khác nhau theo nhãn: 30,8% ở CLEAN, 45,5% ở WARNING và 56,9% ở SEEDING. Vì cắt phần cuối, tiêu đề không bao giờ bị mất; nhóm thông tin công ty mất hoàn toàn ở 18,9% số tin và nhóm lương, tuổi mất hoàn toàn ở 26,3% số tin. Đồ án giữ cách cắt phần đầu cho mọi thí nghiệm PhoBERT và chưa so sánh với cách đổi thứ tự trường hay cắt đầu kết hợp cuối. Đây là một hạn chế: mô hình không thấy một phần các trường mà mô hình dựa trên toàn văn bản vẫn dùng được.

### Cấu hình huấn luyện

Bộ phân loại ba lớp được gắn trên `vinai/phobert-base` và fine-tune toàn bộ tham số bằng lớp Trainer của thư viện Transformers \cite{wolf2020transformers}, hàm mất mát cross-entropy không đặt trọng số lớp. Các tham số được liệt kê ở Bảng \ref{tab:phobert-config}.

| Tham số | Giá trị |
|---|---|
| Tốc độ học thử nghiệm | $2\cdot10^{-5}$ và $3\cdot10^{-5}$ |
| Số epoch | tối đa 4, đánh giá sau mỗi epoch |
| Kích thước lô huấn luyện | 16 |
| Độ dài tối đa | 256 token |
| Bộ tối ưu | AdamW, tốc độ học giảm tuyến tính, không khởi động |
| Suy giảm trọng số | 0 |
| Độ chính xác | 16 bit hỗn hợp |
| Hạt giống khi cross-validation | 42 |
| Phần cứng | một GPU NVIDIA T4 trên Kaggle |

Bảng: Tham số huấn luyện PhoBERT. \label{tab:phobert-config}

Vì hệ số suy giảm trọng số bằng 0, AdamW ở đây cập nhật giống Adam. Mỗi fold (4 epoch) mất khoảng 6,1 phút huấn luyện; mỗi lần huấn luyện trên toàn bộ tập huấn luyện mất 7,1 đến 7,2 phút.

### Chọn cấu hình bằng cross-validation

Cấu hình được chọn bằng 5-fold cross-validation trên 8.437 tin huấn luyện, theo cột fold đã cố định từ trước. Các tin gần trùng thuộc cùng một cụm và cả cụm nằm trong một fold, nên mô hình không được đánh giá trên bản sao của tin đã học. Với mỗi tốc độ học và mỗi số epoch, điểm của cấu hình là trung bình Macro F1 trên năm fold giữ lại. Luật chọn được ghi vào sổ đăng ký trước khi chạy: lấy cặp (tốc độ học, epoch) có trung bình cao nhất; nếu các cặp chênh nhau không quá 0,002 thì chọn tốc độ học nhỏ hơn, rồi số epoch ít hơn. Tập validation và tập test không được đọc ở bước này. Theo luật trên, cấu hình được chọn là tốc độ học $3\cdot10^{-5}$ với 4 epoch; điểm số ở mục \ref{sec:rq1}.

Hai điểm cần nêu kèm theo. Thứ nhất, cùng năm fold vừa dùng để chọn cấu hình vừa dùng để báo điểm của cấu hình được chọn, nên điểm cross-validation đó có thể hơi lạc quan. Thứ hai, lưới chỉ gồm hai tốc độ học và tối đa 4 epoch; giá trị được chọn nằm ở biên của lưới epoch, nên chưa biết huấn luyện lâu hơn có cho kết quả khác không.

### Mô hình cuối và cách dùng tập validation

Với cấu hình đã chọn, mô hình được huấn luyện lại trên toàn bộ tập huấn luyện với ba hạt giống 42, 43 và 44, không đánh giá giữa chừng. Sau khi huấn luyện xong, mỗi mô hình dự đoán tập validation đúng một lần; kết quả validation không được dùng để đổi cấu hình.

Phân tích đã đăng ký trước cho validation gồm hai phần: trung bình và độ lệch chuẩn của Macro F1 giữa ba hạt giống; và khoảng tin cậy bootstrap tính trên hạt giống 42 làm đại diện, kèm ghi chú chờ người phụ trách đánh giá (Hiệp) xác nhận.

Hạt giống 42 là hạt giống đã chạy cross-validation theo cấu hình đăng ký trước nên là mô hình có dự đoán ngoài fold. Vì vậy nó được dùng cho hiệu chuẩn (mục \ref{sec:calib-results}) và là mô hình được đóng băng để đánh giá trên test (mục \ref{sec:final-plan}). Hạt giống này **không được chọn theo điểm validation**.

Ngoài ra, đồ án báo một mô hình gộp (ensemble) bằng cách lấy trung bình xác suất của ba hạt giống rồi chọn lớp có xác suất lớn nhất:

$$
\bar p_k(x)=\frac13\sum_{s=1}^{3}p_k^{(s)}(x),\qquad \hat y(x)=\arg\max_k \bar p_k(x).
$$

Khi báo cáo, người phụ trách đánh giá chốt dùng mô hình gộp để tính khoảng tin cậy bootstrap và so sánh ghép cặp với mô hình cơ sở. Đây là **chỗ lệch so với đăng ký**: cách báo này được quyết định **sau khi đã có số validation** của từng hạt giống; không mô hình nào được huấn luyện hay chạy lại để phục vụ quyết định đó. Vì vậy mục \ref{sec:rq1} báo cả phân tích đã đăng ký lẫn mô hình gộp. Mô hình gộp chỉ dùng để trả lời câu hỏi nghiên cứu thứ nhất. Ensemble thường cho điểm cao hơn trung bình của các mô hình thành phần, nên phần chênh giữa hai số này không được xem là một phát hiện.

Dự đoán ngoài fold của cấu hình được chọn (hạt giống 42) được giữ lại cho phần hiệu chuẩn và ngưỡng rà soát ở mục \ref{sec:calib-theory}.
