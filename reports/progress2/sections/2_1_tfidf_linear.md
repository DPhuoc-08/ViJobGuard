## TF-IDF và các mô hình tuyến tính
\label{sec:linear-theory}

Hai mô hình cổ điển trong đồ án đều có hai bước: biểu diễn văn bản bằng vectơ TF-IDF trên n-gram, rồi học một bộ phân loại tuyến tính trên vectơ đó. Với phân loại văn bản, cách làm này là baseline mạnh và rẻ: số chiều lớn nhưng vectơ thưa, và các từ hay cụm từ đặc trưng cho từng lớp thường đủ để tách lớp bằng một siêu phẳng \cite{joachims1998text,wang2012baselines}. Mục này trình bày ba thành phần: TF-IDF, hồi quy logistic và SVM tuyến tính. Cấu hình cụ thể của từng mô hình nằm ở mục thiết lập thực nghiệm.

### Biểu diễn TF-IDF

Mỗi văn bản $d$ được tách thành các n-gram (dãy $n$ âm tiết liền nhau). Tập từ vựng $V$ gồm các n-gram xuất hiện trong ít nhất một số văn bản tối thiểu của tập huấn luyện. Trọng số của n-gram $t$ trong văn bản $d$ là tích của hai thành phần \cite{salton1988term}:

$$
w_{t,d}=\mathrm{tf}(t,d)\cdot\mathrm{idf}(t),\qquad \mathrm{idf}(t)=\ln\frac{1+N}{1+\mathrm{df}(t)}+1,
$$

trong đó $N$ là số văn bản huấn luyện và $\mathrm{df}(t)$ là số văn bản chứa $t$. Thành phần idf giảm trọng số của các n-gram xuất hiện ở hầu hết văn bản, ví dụ tên trường hay các cụm lặp lại trong mọi tin. Thành phần tf dùng dạng tuyến tính dưới (sublinear) $\mathrm{tf}(t,d)=1+\ln c(t,d)$ với $c(t,d)>0$ là số lần $t$ xuất hiện trong $d$, để một từ lặp nhiều lần không lấn át phần còn lại. Cuối cùng vectơ $\mathbf x_d=(w_{t,d})_{t\in V}$ được chuẩn hóa về độ dài 1 theo chuẩn $L_2$, nên tin dài và tin ngắn được so trên cùng thang \cite{pedregosa2011sklearn}.

Từ vựng, df và idf chỉ được học trên phần dữ liệu dùng để huấn luyện. Khi chạy cross-validation, chúng được học lại trong từng fold, nên fold giữ lại không ảnh hưởng đến biểu diễn.

TF-IDF bỏ thứ tự từ, chỉ giữ thông tin trong phạm vi một n-gram. Mô hình vì vậy không phân biệt được "không yêu cầu đặt cọc" với một câu có cùng các từ nhưng nghĩa khác, trừ khi cụm đó nằm gọn trong một n-gram. Đổi lại, biểu diễn này nhìn thấy toàn bộ văn bản, không bị giới hạn độ dài như PhoBERT (mục \ref{sec:phobert-theory}).

### Hồi quy logistic

Với $K$ lớp, hồi quy logistic đa lớp gán cho mỗi lớp một vectơ trọng số $\mathbf w_k$ và hệ số chệch $b_k$, rồi đưa điểm tuyến tính qua hàm softmax:

$$
\hat p_k(\mathbf x)=\frac{\exp(\mathbf w_k^\top\mathbf x+b_k)}{\sum_{j=1}^{K}\exp(\mathbf w_j^\top\mathbf x+b_j)}.
$$

Tham số được học bằng cách cực tiểu hàm mất mát log (cross-entropy) có chính quy hóa $L_2$:

$$
\min_{\mathbf W,\mathbf b}\;\frac12\sum_{k=1}^{K}\lVert\mathbf w_k\rVert_2^2\;-\;C\sum_{i=1}^{n} s_{y_i}\log\hat p_{y_i}(\mathbf x_i).
$$

Tham số $C>0$ điều khiển mức chính quy hóa: $C$ nhỏ thì trọng số bị kéo về 0 mạnh hơn, mô hình đơn giản hơn và xác suất ít cực đoan hơn. Hệ số $s_{y}$ là trọng số của lớp $y$. Khi không cân bằng lớp, $s_y=1$. Khi chọn trọng số lớp cân bằng (`class_weight=balanced`), $s_y=n/(K\,n_y)$ với $n_y$ là số tin của lớp $y$, nên mỗi lớp đóng góp tổng trọng số như nhau vào hàm mất mát \cite{pedregosa2011sklearn}. Điều này hợp với độ đo Macro F1, vốn cho mỗi lớp trọng số bằng nhau (mục \ref{sec:metrics-theory}). Hàm mục tiêu lồi, nên thuật toán tối ưu hội tụ tới nghiệm tối ưu toàn cục và xác suất dự đoán không phụ thuộc khởi tạo.

Hồi quy logistic cho ra xác suất trực tiếp. Xác suất này chưa chắc đã hiệu chuẩn tốt, vì chính quy hóa và trọng số lớp đều làm lệch nó khỏi tần suất thật; phần hiệu chuẩn được xử lý riêng ở mục \ref{sec:calib-theory}.

### SVM tuyến tính

SVM tuyến tính tìm siêu phẳng tách hai lớp với lề lớn nhất \cite{cortes1995support}. Với nhãn nhị phân $y_i\in\{-1,+1\}$, dạng chính quy hóa $L_2$ với hàm mất mát hinge bình phương là:

$$
\min_{\mathbf w,b}\;\frac12\lVert\mathbf w\rVert_2^2\;+\;C\sum_{i=1}^{n} s_{y_i}\max\!\left(0,\,1-y_i(\mathbf w^\top\mathbf x_i+b)\right)^2.
$$

Mất mát bằng 0 khi tin nằm đúng phía và cách siêu phẳng ít nhất một đơn vị lề. Khác với hồi quy logistic, các tin đã nằm đúng phía và ngoài lề không đóng góp gì vào hàm mất mát; chỉ các tin trong lề hoặc ở sai phía mới đóng góp. Trong cài đặt của LIBLINEAR, hệ số chệch $b$ cũng bị chính quy hóa thông qua một đặc trưng hằng; công thức trên bỏ qua chi tiết này. $C$ và $s_y$ có vai trò như ở hồi quy logistic. Với ba lớp, SVM được huấn luyện theo kiểu một-chống-phần-còn-lại: mỗi lớp một bộ phân loại nhị phân, nhãn dự đoán là lớp có điểm $\mathbf w_k^\top\mathbf x+b_k$ lớn nhất. Bài toán được giải bằng thư viện LIBLINEAR \cite{fan2008liblinear}.

SVM chỉ cho ra điểm, không cho ra xác suất. Để có xác suất cho các phần đánh giá dùng xác suất (hiệu chuẩn, ngưỡng rà soát, confident learning), điểm của mỗi lớp được ánh xạ qua một hàm sigmoid $\sigma(a f+c)$, theo phương pháp Platt \cite{platt1999probabilistic}. Đồ án dùng cách cài đặt có cross-validation lồng \cite{pedregosa2011sklearn}: phần dữ liệu huấn luyện được chia làm ba; mỗi lần, SVM học trên hai phần và hàm sigmoid (hai tham số $a$, $c$) học trên phần còn lại. Xác suất cuối là trung bình của ba cặp SVM–sigmoid, sau khi xác suất của ba lớp được chuẩn hóa để tổng bằng 1. Như vậy dữ liệu dùng để đánh giá không tham gia vào bước ánh xạ. Phép chia làm ba này theo tin, không theo cụm tin gần trùng, nên hàm sigmoid có thể được học trên bản gần trùng của chính các tin mà SVM đã thấy khi huấn luyện; khi đó xác suất có thể tự tin hơn mức đúng. Bước này không chỉ đổi xác suất mà có thể đổi cả nhãn dự đoán so với điểm gốc, vì nhãn là lớp có xác suất lớn nhất sau ánh xạ.

### So sánh hai mô hình

Hai mô hình dùng cùng biểu diễn TF-IDF và cùng dạng chính quy hóa $L_2$, nhưng khác nhau ở ba điểm: hàm mất mát (log so với hinge bình phương), cách xử lý ba lớp (một softmax chung so với ba bộ phân loại một-chống-phần-còn-lại), và cách có xác suất (trực tiếp so với qua bước ánh xạ sigmoid ghép ba mô hình). Trọng số lớp được chọn riêng cho từng mô hình bằng cross-validation. Vì vậy chênh lệch giữa hai mô hình không chỉ do hàm mất mát. Mất mát log phạt mọi tin theo mức độ chắc chắn, nên hồi quy logistic cho xác suất có ý nghĩa ngay từ đầu. Mất mát hinge chỉ quan tâm các tin trong lề hoặc ở sai phía, nên SVM cần thêm bước ánh xạ để có xác suất. Đồ án dùng hồi quy logistic làm mô hình cơ sở vì nó cho xác suất trực tiếp, cần cho các phần hiệu chuẩn và ngưỡng rà soát, và dùng SVM làm mô hình cổ điển thứ hai để xem kết luận về mô hình cổ điển có đổi khi đổi bộ phân loại tuyến tính hay không.
