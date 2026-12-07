## Lựa chọn mô hình cổ điển: TF-IDF kết hợp LR và SVM
\label{sec:classic-method}

Hai mô hình cổ điển dùng chung một bộ biểu diễn TF-IDF và chỉ khác bộ phân loại. Lý do chọn: n-gram kết hợp bộ phân loại tuyến tính là baseline mạnh và rẻ cho phân loại văn bản \cite{joachims1998text,wang2012baselines}; LR cho xác suất trực tiếp và là mô hình cơ sở của câu hỏi nghiên cứu thứ nhất (mục \ref{sec:rq1}); SVM tuyến tính là họ thứ hai cùng loại biểu diễn nhưng khác hàm mất mát, để biết khác biệt giữa PhoBERT và nhóm TF-IDF có đến từ việc chọn LR hay không. Cơ sở lý thuyết ở mục \ref{sec:linear-theory}; hàm mất mát, thuật toán tối ưu và cách chọn tham số ở mục \ref{sec:classic-config}.

### Đầu vào và biểu diễn

Đầu vào là cột `text` của dữ liệu v2 (văn bản đã chuẩn hóa theo mục \ref{sec:preprocessing}, chưa tách từ, mỗi token là một âm tiết). Bộ biểu diễn dùng chung: TF-IDF trên n-gram âm tiết, `min_df=2`, tf dạng sublinear, giữ token một ký tự \cite{pedregosa2011sklearn}. Từ vựng và trọng số idf chỉ học từ phần huấn luyện của từng fold khi cross-validation, và từ toàn bộ tập huấn luyện khi chạy validation; hiệu chuẩn của SVM cũng được học lại trong từng fold.

### Kiến trúc

Cả hai mô hình là bộ phân loại tuyến tính trên vector TF-IDF. Hồi quy logistic học một vector trọng số cho mỗi lớp và đưa ra xác suất ba lớp qua softmax. SVM tuyến tính huấn luyện theo kiểu một lớp chống phần còn lại, rồi đầu ra được hiệu chuẩn sigmoid theo cách của Platt \cite{platt1999probabilistic} để có xác suất. Cả hai dự đoán nhãn có xác suất lớn nhất.
