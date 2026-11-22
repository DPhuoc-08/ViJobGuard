## Hiệu chuẩn, dự đoán có lựa chọn, độ tin cậy nhãn và dịch chuyển phân bố đầu vào
\label{sec:calib-theory}

Ứng dụng phân loại tin tuyển dụng không chỉ cần nhãn dự đoán đúng. Người dùng còn cần biết khi nào nên tin vào nhãn đó, khi nào nên tự kiểm tra lại. Mục này trình bày bốn khái niệm làm nền cho phần đánh giá độ chắc của mô hình: hiệu chuẩn xác suất, dự đoán có lựa chọn, phát hiện nhãn đáng ngờ bằng confident learning, và dịch chuyển phân bố đầu vào. Độ chắc ở đây là độ chắc của mô hình phân loại, khác với điểm tin cậy của bộ nhận dạng chữ ở mục \ref{sec:ocr-cer}.

### Hiệu chuẩn xác suất

Xét bài toán $K$ lớp với nhãn $y\in\{1,\dots,K\}$. Mô hình trả về vectơ xác suất $\hat{\mathbf p}(x)=(\hat p_1(x),\dots,\hat p_K(x))$, nhãn dự đoán $\hat y(x)=\arg\max_k \hat p_k(x)$ và độ chắc $\hat c(x)=\max_k \hat p_k(x)$. Mô hình được gọi là hiệu chuẩn tốt theo nhãn dự đoán (top-label) nếu trong các tin có độ chắc bằng $c$, tỉ lệ đoán đúng cũng bằng $c$ \cite{guo2017calibration}:

$$
\Pr\!\left(Y=\hat y(X)\mid \hat c(X)=c\right)=c,\qquad c\in[0,1].
$$

Hiệu chuẩn và độ chính xác là hai tính chất khác nhau. Hai mô hình có cùng ma trận nhầm lẫn vẫn có thể khác nhau về hiệu chuẩn, vì phép biến đổi đơn điệu nào giữ nguyên thứ tự các lớp cũng không làm đổi $\hat y$.

**Sai số hiệu chuẩn kỳ vọng (ECE).** Chia đoạn $[0,1]$ thành $M$ khoảng đều $I_m=\left[\tfrac{m-1}{M},\tfrac{m}{M}\right)$; khoảng cuối chứa cả giá trị 1. Gọi $B_m$ là tập các tin có $\hat c(x_i)\in I_m$. Với $n$ tin \cite{naeini2015bbq,guo2017calibration}:

$$
\operatorname{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{n}\left|\operatorname{acc}(B_m)-\operatorname{conf}(B_m)\right|,
$$

$$
\operatorname{acc}(B_m)=\frac{1}{|B_m|}\sum_{i\in B_m}\mathbf 1[\hat y_i=y_i],\quad
\operatorname{conf}(B_m)=\frac{1}{|B_m|}\sum_{i\in B_m}\hat c_i .
$$

Khoảng rỗng có trọng số bằng 0. Nhóm dùng $M=15$ như \cite{guo2017calibration}. ECE phụ thuộc vào số khoảng và chỉ xét độ chắc của lớp được chọn, nên được báo cùng hai độ đo dùng toàn bộ vectơ xác suất. Thứ nhất là log-loss âm trung bình $\operatorname{NLL}=-\tfrac1n\sum_i\log\hat p_{y_i}(x_i)$. Thứ hai là điểm Brier đa lớp $\tfrac1n\sum_i\sum_k(\hat p_k(x_i)-\mathbf 1[y_i=k])^2$ \cite{brier1950}. Biểu đồ độ tin cậy vẽ $\operatorname{acc}(B_m)$ theo $\operatorname{conf}(B_m)$. Điểm nằm dưới đường chéo nghĩa là mô hình tự tin quá mức, điểm nằm trên đường chéo nghĩa là mô hình thiếu tự tin.

**Temperature scaling.** Phương pháp này chia logit $\mathbf z(x)$ cho một tham số duy nhất $T>0$ rồi lấy softmax \cite{guo2017calibration}:

$$
\hat q_k(x;T)=\frac{\exp\!\left(z_k(x)/T\right)}{\sum_{l=1}^{K}\exp\!\left(z_l(x)/T\right)} .
$$

Khi $T>1$, phân bố xác suất phẳng hơn (mô hình bớt tự tin); khi $T<1$ thì ngược lại. Vì phép chia cho $T$ giữ nguyên thứ tự các logit, nhãn dự đoán và mọi độ đo dựa trên nhãn (Macro F1, ma trận nhầm lẫn) không đổi; chỉ độ chắc thay đổi. Với mô hình chỉ cho ra xác suất như hồi quy logistic, có thể dùng $z_k=\log\hat p_k$, vì softmax của $\log\hat{\mathbf p}$ trả lại đúng $\hat{\mathbf p}$ khi $T=1$. Tham số được chọn bằng cách cực tiểu NLL trên dữ liệu không dùng để huấn luyện mô hình:

$$
T^\star=\arg\min_{T>0}\;-\frac1n\sum_{i=1}^{n}\log\hat q_{y_i}(x_i;T).
$$

Trong đồ án, dữ liệu đó là dự đoán ngoài fold (out-of-fold, OOF) của 5-fold cross-validation trên tập huấn luyện. Nếu fit $T$ và đo ECE trên cùng một tập OOF thì ECE sau hiệu chuẩn bị lạc quan. Vì vậy ECE trên OOF được tính bằng cross-fitting: fit $T$ trên bốn fold, áp lên fold còn lại, lặp đủ năm fold. Giá trị $T$ dùng về sau được fit trên toàn bộ OOF và cố định trước khi chạy tập validation.

### Dự đoán có lựa chọn và ngưỡng rà soát

Một bộ phân loại có lựa chọn là cặp $(f,g)$: $f$ cho nhãn, còn $g(x)\in\{0,1\}$ quyết định có trả nhãn đó hay chuyển tin sang người rà soát \cite{elyaniv2010foundations,geifman2017selective}. Với hàm lỗi 0–1 $\ell$, độ phủ và rủi ro có lựa chọn là:

$$
\phi(g)=\mathbb E[g(X)],\qquad
R(f,g)=\frac{\mathbb E\!\left[\ell(f(X),Y)\,g(X)\right]}{\phi(g)} .
$$

Đồ án dùng dạng ngưỡng $g(x)=\mathbf 1[\kappa(x)\ge\tau]$. Hàm điểm $\kappa$ là xác suất lớn nhất sau hiệu chuẩn (maximum softmax probability, MSP), một mốc đơn giản và phổ biến để nhận ra dự đoán dễ sai \cite{hendrycks2017baseline}. Temperature scaling giữ nguyên nhãn dự đoán của từng tin. Tuy vậy, khi $K>2$, nó có thể đổi thứ tự độ chắc giữa hai tin. Ví dụ, với $T=2$, tin có xác suất $(0{,}5;\,0{,}5;\,0)$ giữ độ chắc 0,5, còn tin có xác suất $(0{,}6;\,0{,}2;\,0{,}2)$ giảm còn khoảng 0,46. Vì vậy ngưỡng được đặt trên MSP *sau* hiệu chuẩn, cũng là giá trị hiển thị cho người dùng.

**Đường rủi ro–độ phủ.** Sắp xếp $n$ tin theo $\kappa$ giảm dần. Rủi ro khi chỉ giữ $k$ tin chắc nhất là tỉ lệ sai trong $k$ tin đó, $r(k)=\tfrac1k\sum_{j\le k}\ell_{(j)}$, ứng với độ phủ $k/n$. Diện tích dưới đường này (AURC) tóm tắt chất lượng của thứ tự \cite{geifman2019bias}:

$$
\operatorname{AURC}=\frac1n\sum_{k=1}^{n} r(k).
$$

AURC càng nhỏ thì tin sai càng dồn về cuối thứ tự. Nếu loại tin ngẫu nhiên, rủi ro kỳ vọng ở mọi độ phủ đều bằng tỉ lệ sai chung. Vì vậy mốc so sánh là bỏ ngẫu nhiên cùng số tin: chênh lệch với mốc này đo phần lợi do thứ tự theo độ chắc mang lại, tách khỏi phần lợi do giữ ít tin hơn.

**Ngưỡng theo ngân sách rà soát.** Trong ứng dụng, số tin người dùng sẵn sàng tự kiểm tra là có hạn. Với ngân sách $b$ (tỉ lệ tin được phép chuyển rà), ngưỡng được đặt bằng phân vị mức $b$ của $\kappa$ trên OOF, $\tau=Q_b(\kappa)$, và tin có $\kappa<\tau$ được khuyến nghị rà soát. Trên OOF, tỉ lệ chuyển rà xấp xỉ $b$ theo cách dựng. Trên dữ liệu mới, tỉ lệ này có thể lệch khỏi $b$ khi phân bố độ chắc thay đổi, nên phải được báo như một kết quả đo chứ không phải giá trị giả định. Ngoài rủi ro 0–1, đồ án báo thêm Macro F1 trên phần giữ lại. Macro F1 không cộng tính theo tin nên không viết được dưới dạng $R(f,g)$, nhưng là độ đo chính của bài toán.

### Độ tin cậy nhãn và confident learning

Nhãn của dữ liệu do người gán nên có thể sai. Gọi $\tilde y$ là nhãn quan sát và $y^\ast$ là nhãn đúng chưa biết. Confident learning \cite{northcutt2021confident} ước lượng phân bố chung của $(\tilde y,y^\ast)$ từ xác suất dự đoán ngoài mẫu, với giả định nhiễu chỉ phụ thuộc lớp: $\Pr(\tilde y=i\mid y^\ast=j,x)=\Pr(\tilde y=i\mid y^\ast=j)$. Bước đầu tiên tính ngưỡng riêng cho mỗi lớp, bằng độ chắc trung bình mà mô hình gán cho lớp đó trên các tin mang nhãn đó:

$$
t_j=\frac{1}{|X_{\tilde y=j}|}\sum_{x\in X_{\tilde y=j}}\hat p_j(x).
$$

Tin $x$ mang nhãn $\tilde y=i$ được xếp vào ô $(i,j)$ của ma trận chung tin cậy (confident joint) $C$ nếu $j$ là lớp có xác suất lớn nhất trong số các lớp đạt ngưỡng của chính lớp đó:

$$
C_{ij}=\left|\left\{x\in X_{\tilde y=i}:\ j=\arg\max_{l:\ \hat p_l(x)\ge t_l}\hat p_l(x)\right\}\right| .
$$

Tin không đạt ngưỡng ở lớp nào thì không được đếm. Các ô ngoài đường chéo ($i\ne j$) là những tin mô hình tin rằng thuộc lớp khác với nhãn được gán. Đếm theo cặp lớp cho biết nhiễu tập trung ở cặp nào. Ngưỡng theo lớp giúp phương pháp bớt nhạy với việc mô hình tự tin hơn ở lớp này so với lớp khác.

Xác suất phải là dự đoán ngoài mẫu: nếu mô hình đã thấy tin $x$ lúc huấn luyện, nó có xu hướng lặp lại nhãn gán cho $x$, kể cả khi nhãn đó sai. Một tin bị gắn cờ chỉ là *ứng viên* nhãn sai. Mô hình có thể sai, nhất là ở các lớp khó tách, nên kết luận về nhãn phải dựa vào việc người đọc lại tin. Người đọc ghi nhãn của mình trước khi xem nhãn gốc để tránh bị nhãn gốc dẫn dắt. Đồ án chỉ dùng phương pháp này để đo mức nhiễu nhãn và ước lượng trần hiệu năng. Tin bị gắn cờ không bị xóa và mô hình không được huấn luyện lại trên dữ liệu đã lọc, vì làm vậy sẽ thay đổi tập dữ liệu dùng để so sánh với các nghiên cứu trước.

### Dịch chuyển phân bố đầu vào

Học có giám sát ngầm giả định dữ liệu lúc dùng có cùng phân bố với dữ liệu huấn luyện. Dịch chuyển phân bố (dataset shift) là trường hợp $p_{\text{train}}(x,y)\ne p_{\text{test}}(x,y)$ \cite{quinonero2009dataset,morenotorres2012unifying}. Trường hợp dịch chuyển hiệp biến (covariate shift) là khi $p(x)$ thay đổi còn $p(y\mid x)$ giữ nguyên \cite{shimodaira2000covariate}.

Trong đồ án, dạng văn bản đưa vào mô hình là một nguồn dịch chuyển cụ thể. Mô hình được huấn luyện trên văn bản có cấu trúc: các trường của tin (tiêu đề, mô tả, lương, công ty, liên hệ…) được ghép theo một thứ tự cố định, có nhãn trường. Khi dùng thật, đầu vào có thể là văn bản người dùng dán từ trang tuyển dụng, chỉ có tiêu đề và nội dung bài đăng, hoặc chuỗi do OCR đọc từ ảnh. Gọi $\rho$ là phép dựng văn bản từ một tin $s$. Đổi từ $\rho_{\text{train}}$ sang $\rho'$ không đổi nhãn của tin, vì vẫn là cùng một tin. Nhưng phân bố của văn bản đầu vào $x=\rho'(s)$ khác với lúc huấn luyện. Đây là dịch chuyển hiệp biến theo cách dựng, và lượng thông tin bị mất (ví dụ khi bỏ trường lương hay liên hệ) cũng có thể làm giảm khả năng dự đoán nhãn.

Vì cùng một tin được dựng ở nhiều dạng, ảnh hưởng của dạng đầu vào được đo theo cặp: giữ nguyên mô hình đã huấn luyện, chỉ thay cách dựng văn bản của các tin được giữ lại trong mỗi fold. Chênh lệch Macro F1 giữa hai dạng trên cùng một fold loại được phần biến động do khác tin. Dịch chuyển phân bố còn ảnh hưởng đến hiệu chuẩn: ECE thường tăng khi dữ liệu càng khác dữ liệu huấn luyện, kể cả với mô hình đã được hiệu chuẩn trên dữ liệu cùng phân bố \cite{ovadia2019trust}. Vì vậy, ngưỡng rà soát $\tau$ chọn trên văn bản có cấu trúc cần được kiểm lại trên các dạng đầu vào khác. Cùng một ngưỡng có thể dẫn đến tỉ lệ chuyển rà cao hơn đáng kể so với ngân sách $b$. Điều này phù hợp với mục đích rà soát, vì khi đầu vào xa phân bố huấn luyện thì nhiều tin cần người kiểm tra hơn. Nhưng tỉ lệ này phải được báo ra để người dùng biết chi phí thực tế.
