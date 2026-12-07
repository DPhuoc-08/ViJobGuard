## Cấu hình huấn luyện của PhoBERT
\label{sec:phobert-config}

### Hàm mất mát và thuật toán tối ưu


Mô hình ở mục \ref{sec:phobert-method} được fine-tune toàn bộ tham số (Bảng \ref{tab:phobert-params}) bằng lớp Trainer của thư viện Transformers \cite{wolf2020transformers}. Hàm mất mát là cross-entropy trên xác suất softmax của ba lớp, không đặt trọng số lớp. Đây là hàm mất mát chuẩn khi fine-tune BERT và PhoBERT cho phân loại \cite{devlin2019bert,nguyen2020phobert}; nó bằng log-likelihood âm của nhãn đúng, nên đầu ra của mô hình được huấn luyện để đọc như xác suất, điều mà phần hiệu chuẩn và ngưỡng rà soát cần (mục \ref{sec:calib-theory}). Thuật toán tối ưu là AdamW \cite{loshchilov2019adamw}. Có dùng bộ điều chỉnh tốc độ học: tốc độ học giảm tuyến tính từ giá trị ban đầu về 0 trong suốt quá trình huấn luyện, không có giai đoạn khởi động. Các tham số được liệt kê ở Bảng \ref{tab:phobert-config}.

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

### Phương pháp tinh chỉnh: tìm kiếm lưới bằng cross-validation

Siêu tham số được chọn bằng tìm kiếm lưới (grid search) trên hai tốc độ học và số epoch từ 1 đến 4, chấm bằng 5-fold cross-validation trên 8.437 tin huấn luyện, theo cột fold đã cố định từ trước. Các tin gần trùng thuộc cùng một cụm và cả cụm nằm trong một fold, nên mô hình không được đánh giá trên bản sao của tin đã học. Với mỗi tốc độ học và mỗi số epoch, điểm của cấu hình là trung bình Macro F1 trên năm fold giữ lại. Luật chọn được ghi vào sổ đăng ký trước khi chạy: lấy cặp (tốc độ học, epoch) có trung bình cao nhất; nếu các cặp chênh nhau không quá 0,002 thì chọn tốc độ học nhỏ hơn, rồi số epoch ít hơn. Tập validation và tập test không được đọc ở bước này. Theo luật trên, cấu hình được chọn là tốc độ học $3\cdot10^{-5}$ với 4 epoch; điểm số ở mục \ref{sec:rq1}.

Hai điểm cần nêu kèm theo. Thứ nhất, cùng năm fold vừa dùng để chọn cấu hình vừa dùng để báo điểm của cấu hình được chọn, nên điểm cross-validation đó có thể hơi lạc quan. Thứ hai, lưới chỉ gồm hai tốc độ học và tối đa 4 epoch; giá trị được chọn nằm ở biên của lưới epoch, nên chưa biết huấn luyện lâu hơn có cho kết quả khác không.

### Mô hình cuối và cách dùng tập validation

Với cấu hình đã chọn, mô hình được huấn luyện lại trên toàn bộ tập huấn luyện với ba hạt giống 42, 43 và 44, không đánh giá giữa chừng. Sau khi huấn luyện xong, mỗi mô hình dự đoán tập validation đúng một lần; kết quả validation không được dùng để đổi cấu hình.

Phân tích đã đăng ký trước cho validation gồm hai phần: trung bình và độ lệch chuẩn của Macro F1 giữa ba hạt giống; và khoảng tin cậy bootstrap tính trên hạt giống 42 làm đại diện, kèm ghi chú chờ người phụ trách đánh giá (Hiệp) xác nhận.

Hạt giống 42 là hạt giống đã chạy cross-validation theo cấu hình đăng ký trước nên là mô hình có dự đoán ngoài fold. Vì vậy nó được dùng cho hiệu chuẩn (mục \ref{sec:calib-results}) và là mô hình được đóng băng để đánh giá trên test (mục \ref{sec:setup}). Hạt giống này **không được chọn theo điểm validation**.

Ngoài ra, đồ án báo một mô hình gộp (ensemble) bằng cách lấy trung bình xác suất của ba hạt giống rồi chọn lớp có xác suất lớn nhất:

$$
\bar p_k(x)=\frac13\sum_{s=1}^{3}p_k^{(s)}(x),\qquad \hat y(x)=\arg\max_k \bar p_k(x).
$$

Khi báo cáo, người phụ trách đánh giá chốt dùng mô hình gộp để tính khoảng tin cậy bootstrap và so sánh ghép cặp với mô hình cơ sở. Đây là **chỗ lệch so với đăng ký**: cách báo này được quyết định **sau khi đã có số validation** của từng hạt giống; không mô hình nào được huấn luyện hay chạy lại để phục vụ quyết định đó. Vì vậy mục \ref{sec:rq1} báo cả phân tích đã đăng ký lẫn mô hình gộp. Mô hình gộp chỉ dùng để trả lời câu hỏi nghiên cứu thứ nhất. Ensemble thường cho điểm cao hơn trung bình của các mô hình thành phần, nên phần chênh giữa hai số này không được xem là một phát hiện.

Dự đoán ngoài fold của cấu hình được chọn (hạt giống 42) được giữ lại cho phần hiệu chuẩn và ngưỡng rà soát ở mục \ref{sec:calib-theory}.
