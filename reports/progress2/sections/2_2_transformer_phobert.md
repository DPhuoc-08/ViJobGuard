## Transformer, PhoBERT, tách từ tiếng Việt và fine-tune
\label{sec:phobert-theory}

Mô hình TF-IDF kết hợp hồi quy logistic biểu diễn một tin bằng tần suất của các âm tiết và cụm hai âm tiết. Cách biểu diễn này mạnh và rẻ, nhưng gần như bỏ qua thứ tự từ và ngữ cảnh: cùng một cụm "thu nhập cao" được tính như nhau dù đứng sau "không cam kết" hay "cam kết". Mô hình ngôn ngữ dựa trên Transformer học một biểu diễn cho mỗi từ phụ thuộc vào cả câu, nên có thể dùng được loại thông tin này. Mục này trình bày cơ chế self-attention, mô hình PhoBERT, bước tách từ mà PhoBERT đòi hỏi và cách tinh chỉnh (fine-tune) mô hình cho bài toán phân loại.

### Self-attention và khối mã hóa Transformer

Transformer \cite{vaswani2017attention} nhận vào một chuỗi $n$ token, mỗi token là một vectơ, xếp thành ma trận $X\in\mathbb R^{n\times d}$. Self-attention tạo cho mỗi token ba vectơ bằng ba phép chiếu tuyến tính học được: truy vấn (query) $Q=XW^Q$, khóa (key) $K=XW^K$ và giá trị (value) $V=XW^V$. Có thể hiểu truy vấn là "token này đang tìm thông tin gì", khóa là "token kia có thông tin loại nào", còn giá trị là nội dung được lấy về. Đầu ra là trung bình có trọng số của các giá trị:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V ,
$$

với $d_k$ là số chiều của khóa. Hàng thứ $i$ của ma trận sau softmax cho biết token $i$ "chú ý" đến từng token trong chuỗi bao nhiêu, và các trọng số này cộng lại bằng 1. Phép chia cho $\sqrt{d_k}$ giữ cho tích vô hướng không quá lớn khi $d_k$ lớn; nếu không, softmax bị đẩy vào vùng có gradient rất nhỏ và việc học chậm lại \cite{vaswani2017attention}. Chi phí tính toán tăng theo $n^2$, đây là một lý do các mô hình giới hạn độ dài đầu vào.

**Nhiều đầu chú ý (multi-head).** Thay vì một phép chú ý duy nhất, mô hình chạy song song $h$ phép chú ý trên các phép chiếu khác nhau rồi ghép lại:

$$
\begin{aligned}
\operatorname{MultiHead}(X)&=\operatorname{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O,\\
\mathrm{head}_j&=\operatorname{Attention}(XW^Q_j,\,XW^K_j,\,XW^V_j).
\end{aligned}
$$

Mỗi đầu có thể học một loại quan hệ khác nhau giữa các token. Các vị trí đệm (padding), được thêm vào để các chuỗi trong một lô dài bằng nhau, bị che bằng mặt nạ chú ý nên không đóng góp vào kết quả.

**Khối mã hóa.** Mỗi lớp mã hóa gồm một lớp self-attention nhiều đầu và một mạng truyền thẳng áp riêng cho từng vị trí. Quanh mỗi lớp con có kết nối tắt (residual) và chuẩn hóa lớp (layer normalization), tức đầu ra là $\operatorname{LayerNorm}(x+\operatorname{Sublayer}(x))$ \cite{vaswani2017attention}. Xếp chồng nhiều lớp như vậy cho biểu diễn ngày càng phụ thuộc ngữ cảnh. Bản thân self-attention không biết thứ tự token, nên vectơ đầu vào được cộng thêm thông tin vị trí: bài báo gốc dùng hàm sin và cos, còn BERT học một vectơ riêng cho mỗi vị trí \cite{devlin2019bert}. Phân loại chỉ cần phần mã hóa (encoder) của Transformer, không cần phần giải mã.

### Tiền huấn luyện: BERT, RoBERTa và PhoBERT

BERT \cite{devlin2019bert} tiền huấn luyện bộ mã hóa trên văn bản không nhãn. Mục tiêu chính là mô hình ngôn ngữ che từ (masked language model): chọn ngẫu nhiên 15% vị trí, trong đó 80% được thay bằng ký hiệu che, 10% thay bằng một token ngẫu nhiên và 10% giữ nguyên, rồi yêu cầu mô hình đoán token gốc từ ngữ cảnh hai phía. Gọi $M$ là tập vị trí được chọn và $\tilde x$ là chuỗi đã che, hàm mất mát là

$$
\mathcal L_{\mathrm{MLM}}=-\frac{1}{|M|}\sum_{i\in M}\log p_\theta\!\left(x_i\mid \tilde x\right).
$$

BERT còn dùng thêm mục tiêu đoán câu kế tiếp (next sentence prediction). RoBERTa \cite{liu2019roberta} giữ kiến trúc nhưng đổi cách tiền huấn luyện: bỏ mục tiêu đoán câu kế tiếp, che từ theo mẫu thay đổi liên tục, dùng lô lớn hơn, nhiều dữ liệu hơn và huấn luyện lâu hơn.

PhoBERT \cite{nguyen2020phobert} là mô hình đơn ngữ tiếng Việt, tiền huấn luyện theo cách của RoBERTa trên khoảng 20 GB văn bản gồm Wikipedia tiếng Việt và kho tin tức, tương ứng khoảng 145 triệu câu đã tách từ. Đồ án dùng bản `vinai/phobert-base`, có kiến trúc cỡ BERT-base: 12 lớp mã hóa, 12 đầu chú ý, vectơ ẩn 768 chiều, lớp truyền thẳng 3.072 chiều và bộ từ vựng khoảng 64.000 đơn vị con \cite{phobert_config}. Mô hình này cũng là một trong các mô hình cơ sở của bài báo công bố tập dữ liệu ViReCAX \cite{nguyen2026virecax}.

### Tách từ và đơn vị con

Trong tiếng Việt, dấu cách tách các âm tiết chứ không tách các từ. Một từ thường gồm nhiều âm tiết, ví dụ "tuyển dụng" là một từ. Theo số liệu được bài báo PhoBERT dẫn lại, khoảng 85% từ loại hình (word type) tiếng Việt gồm ít nhất hai âm tiết \cite{nguyen2020phobert}. PhoBERT được tiền huấn luyện trên văn bản đã tách từ bằng bộ RDRSegmenter của VnCoreNLP \cite{vu2018vncorenlp,nguyen2020phobert}, trong đó các âm tiết cùng một từ được nối bằng dấu gạch dưới ("tuyển_dụng"). Vì vậy văn bản đưa vào PhoBERT, cả khi huấn luyện lẫn khi dự đoán, phải qua cùng bước tách từ. Nếu bỏ qua bước này, đầu vào khác với dữ liệu mà mô hình đã học và các đơn vị con tạo ra cũng khác.

Sau khi tách từ, mỗi từ được chia tiếp thành đơn vị con bằng mã hóa cặp byte (byte pair encoding, BPE) \cite{sennrich2016bpe}. BPE bắt đầu từ các ký tự và lần lượt gộp cặp ký hiệu liền kề xuất hiện nhiều nhất trong dữ liệu. Từ phổ biến vì thế thường là một đơn vị, còn từ hiếm, tên riêng hay chữ viết sai được ghép từ nhiều mảnh nhỏ thay vì bị coi là từ không biết. Một "token" của PhoBERT là một đơn vị con như vậy, nên số token của một tin thường lớn hơn số từ.

### Giới hạn độ dài

PhoBERT được tiền huấn luyện với độ dài tối đa 256 đơn vị con \cite{nguyen2020phobert}. Cấu hình công bố có 258 vị trí, trong đó 2 vị trí đầu dành riêng theo quy ước đánh số của RoBERTa \cite{phobert_config}, nên đầu vào không thể dài hơn 256 token, kể cả hai token đặc biệt `<s>` ở đầu và `</s>` ở cuối. Với văn bản dài hơn, Sun và cộng sự so sánh ba cách cắt: giữ phần đầu (head-only), giữ phần cuối (tail-only) và ghép một đoạn đầu với một đoạn cuối (head+tail); trên các tập dữ liệu họ thử, head+tail cho kết quả tốt nhất trong ba cách \cite{sun2019finetune}. Kết quả đó thu được trên văn bản bình luận và tin tức, nên không tự động đúng với tin tuyển dụng. Cách đồ án xử lý được nêu ở mục \ref{sec:phobert-method}.

### Fine-tune cho phân loại

Fine-tune là tiếp tục huấn luyện mô hình đã tiền huấn luyện trên dữ liệu có nhãn của bài toán đích, cùng với một lớp phân loại mới. Vectơ ẩn của token đầu `<s>` ở lớp cuối, ký hiệu $h_0\in\mathbb R^{768}$, được dùng làm biểu diễn của cả tin; nó đóng vai trò của token `[CLS]` trong BERT \cite{devlin2019bert}. Lớp phân loại trong thư viện Transformers \cite{wolf2020transformers} gồm hai phép biến đổi tuyến tính xen hàm tanh và dropout:

$$
z=W_2\,D\!\left(\tanh\!\left(W_1\,D(h_0)+b_1\right)\right)+b_2,\qquad
p_k=\frac{\exp(z_k)}{\sum_{l=1}^{3}\exp(z_l)},
$$

trong đó $D(\cdot)$ là dropout, chỉ hoạt động khi huấn luyện, và ba lớp là CLEAN, WARNING, SEEDING. Mô hình cực tiểu cross-entropy trung bình trên mỗi lô $B$:

$$
\mathcal L=-\frac{1}{|B|}\sum_{i\in B}\log p_{y_i}(x_i).
$$

Gradient được lan truyền ngược qua cả lớp phân loại lẫn các lớp của PhoBERT, nghĩa là toàn bộ tham số đều được cập nhật chứ không đóng băng bộ mã hóa.

**Tối ưu.** AdamW \cite{loshchilov2019adamw} duy trì trung bình trượt của gradient và của bình phương gradient để đặt bước đi riêng cho từng tham số, đồng thời tách phần suy giảm trọng số (weight decay) ra khỏi phần thích nghi:

$$
\theta_t=\theta_{t-1}-\eta_t\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\,\theta_{t-1}\right),
$$

với $\eta_t$ là tốc độ học ở bước $t$ và $\lambda$ là hệ số suy giảm trọng số. Trong lịch giảm tuyến tính không khởi động, $\eta_t=\eta_0\,(1-t/T)$, với $T$ là tổng số bước. Tốc độ học khi fine-tune thường rất nhỏ so với khi huấn luyện từ đầu, vì cập nhật mạnh có thể xóa kiến thức đã học khi tiền huấn luyện (catastrophic forgetting) \cite{sun2019finetune}. Bài báo BERT gợi ý khoảng giá trị gồm tốc độ học $5\cdot10^{-5}$, $3\cdot10^{-5}$, $2\cdot10^{-5}$, kích thước lô 16 hoặc 32 và 2 đến 4 epoch \cite{devlin2019bert}. Để giảm bộ nhớ và thời gian trên GPU, phần lớn phép tính được thực hiện ở độ chính xác 16 bit, kèm phóng đại hàm mất mát để gradient nhỏ không bị làm tròn về 0 \cite{micikevicius2018mixed}.

**Độ dao động theo hạt giống.** Hạt giống ngẫu nhiên quyết định trọng số khởi tạo của lớp phân loại, thứ tự dữ liệu và mặt nạ dropout. Với cùng siêu tham số, các lần fine-tune khác hạt giống có thể cho chất lượng khác nhau đáng kể \cite{dodge2020seeds}. Vì vậy một lần chạy không đủ để mô tả một cấu hình; cần huấn luyện nhiều hạt giống và báo trung bình cùng độ lệch chuẩn.
