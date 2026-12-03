## Mô hình cổ điển: TF-IDF kết hợp LR và SVM
\label{sec:classic-method}

Hai mô hình cổ điển dùng chung một bộ biểu diễn TF-IDF và chỉ khác bộ phân loại. Lý do chọn: n-gram kết hợp bộ phân loại tuyến tính là baseline mạnh và rẻ cho phân loại văn bản \cite{joachims1998text,wang2012baselines}; LR cho xác suất trực tiếp và là mô hình cơ sở của câu hỏi nghiên cứu thứ nhất (mục \ref{sec:rq1}); SVM tuyến tính là họ thứ hai cùng loại biểu diễn nhưng khác hàm mất mát, để biết khác biệt giữa PhoBERT và nhóm TF-IDF có đến từ việc chọn LR hay không. Cơ sở lý thuyết ở mục \ref{sec:linear-theory}.

### Đầu vào và biểu diễn

Đầu vào là cột `text` của dữ liệu v2 (văn bản đã chuẩn hóa P0, chưa tách từ, mỗi token là một âm tiết). Bộ biểu diễn dùng chung: TF-IDF trên n-gram âm tiết, `min_df=2`, tf dạng sublinear, giữ token một ký tự \cite{pedregosa2011sklearn}. Từ vựng và trọng số idf chỉ học từ phần huấn luyện của từng fold khi cross-validation, và từ toàn bộ tập huấn luyện khi chạy validation; hiệu chuẩn của SVM cũng được học lại trong từng fold.

### Mô hình và không gian tham số

- **Hồi quy logistic:** `LogisticRegression` của scikit-learn, `max_iter=2000`, dự đoán là nhãn có xác suất lớn nhất.
- **SVM tuyến tính:** `LinearSVC` \cite{fan2008liblinear}, `max_iter=10000`, hạt giống 42, bọc trong `CalibratedClassifierCV` (hiệu chuẩn sigmoid, `cv=3` bên trong phần huấn luyện của mỗi fold) để có xác suất theo cách của Platt \cite{platt1999probabilistic}; dự đoán là nhãn có xác suất lớn nhất.

Hai mô hình dùng cùng một lưới 12 cấu hình, 2 giá trị n-gram, 3 giá trị $C$ và 2 giá trị trọng số lớp (Bảng \ref{tab:classic-grid}).

| Tham số | Giá trị đã thử |
|---|---|
| n-gram âm tiết | (1,1) và (1,2) |
| $C$ | 0,1; 1; 10 |
| `class_weight` | không đặt và `balanced` |

Bảng: Lưới tham số của LR và SVM (12 cấu hình mỗi mô hình). \label{tab:classic-grid}

### Chọn cấu hình bằng cross-validation

Mỗi cấu hình được chấm bằng 5-fold cross-validation trên 8.437 tin huấn luyện theo cột fold đã cố định (các tin gần trùng nằm cùng một fold). Cấu hình chọn là cấu hình có trung bình Macro F1 cao nhất qua năm fold. Tập validation và test không được đọc ở bước này. Kết quả của cấu hình được chọn và của vài cấu hình đối chiếu ở Bảng \ref{tab:classic-selected}.

| Mô hình | Cấu hình | Macro F1 CV (trung bình ± độ lệch chuẩn) |
|---|---|---|
| LR | n-gram (1,2), $C=1$, `balanced` (chọn) | 0,6336 ± 0,0157 |
| LR | n-gram (1,2), $C=1$, không đặt trọng số lớp | 0,6212 ± 0,0188 |
| LR | n-gram (1,1), $C=1$, `balanced` | 0,6164 ± 0,0148 |
| LR | n-gram (1,2), $C=0{,}1$, không đặt trọng số lớp (thấp nhất) | 0,5229 ± 0,0225 |
| SVM | n-gram (1,2), $C=1$, không đặt trọng số lớp (chọn) | 0,6303 ± 0,0160 |
| SVM | n-gram (1,2), $C=1$, `balanced` | 0,6298 ± 0,0161 |
| SVM | n-gram (1,1), $C=1$, không đặt trọng số lớp | 0,6036 ± 0,0150 |
| SVM | n-gram (1,1), $C=10$, không đặt trọng số lớp (thấp nhất) | 0,5538 ± 0,0168 |

Bảng: Cấu hình được chọn và một số cấu hình đối chiếu trong lưới 12 cấu hình. \label{tab:classic-selected}

Một số nhận xét mô tả, không kiểm định. Ở cả hai mô hình, n-gram (1,2) cho điểm cao hơn (1,1) với cùng $C$ và cùng trọng số lớp trong mọi cặp của $C=1$ (LR 0,6336 so với 0,6164 khi `balanced`; SVM 0,6303 so với 0,6036). Ở LR, trọng số lớp `balanced` hơn cấu hình không đặt 0,0124 khi $C=1$, nhỏ hơn độ lệch chuẩn giữa các fold (0,0157), nên chưa đủ để kết luận `balanced` tốt hơn; phần chênh nằm chủ yếu ở F1 của SEEDING (0,5778 so với 0,5262). Ở SVM, `class_weight` gần như không đổi kết quả (chênh không quá 0,0021 ở mọi cặp). Số cấu hình nằm trong một độ lệch chuẩn của cấu hình tốt nhất là 4 trên 12 ở LR và 5 trên 12 ở SVM, nên thứ hạng giữa các cấu hình đó chưa quyết định. Cấu hình được chọn của SVM nằm ở giữa lưới $C$; của LR cũng vậy. Điểm CV của cấu hình được chọn có thể hơi lạc quan vì cùng năm fold vừa dùng để chọn vừa dùng để báo.

### Huấn luyện, phần cứng và thời gian

Cả hai mô hình chạy trên CPU, không dùng GPU, trên một máy AMD Ryzen 7 8745H, bộ nhớ 15 GB. Thời gian chạy toàn bộ 5-fold cross-validation của cấu hình được chọn, đo một lần trên máy này, gồm cả học TF-IDF trong từng fold: khoảng 22,6 giây với LR và 20,0 giây với SVM (SVM gồm cả bước hiệu chuẩn). Lưới 12 cấu hình vì vậy mất vài phút mỗi mô hình. Hai mô hình không có đường loss theo epoch vì đây là bài toán tối ưu lồi giải một lần, khác với PhoBERT (mục \ref{sec:phobert-method}).

### Chạy trên validation

Với cấu hình đã chọn, mô hình được huấn luyện lại trên toàn bộ tập huấn luyện rồi dự đoán tập validation đúng một lần. Kết quả ở mục \ref{sec:main-results}. Giả thuyết cho hai mô hình được ghi vào sổ đăng ký trước khi chạy.
