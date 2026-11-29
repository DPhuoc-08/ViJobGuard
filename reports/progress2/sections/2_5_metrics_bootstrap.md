## Độ đo đánh giá và khoảng tin cậy bootstrap
\label{sec:metrics-theory}

Mục này định nghĩa các độ đo dùng trong báo cáo và cách tính khoảng tin cậy cho chúng. Hai câu hỏi cần trả lời là: mô hình tốt đến đâu, và chênh lệch giữa hai mô hình có lớn hơn mức dao động do lấy mẫu hay không.

### Độ đo phân loại

Với mỗi lớp $k$, gọi $\mathrm{TP}_k$ là số tin thuộc lớp $k$ được đoán đúng là $k$, $\mathrm{FP}_k$ là số tin thuộc lớp khác bị đoán thành $k$, và $\mathrm{FN}_k$ là số tin thuộc lớp $k$ bị đoán thành lớp khác. Ba số này đọc được trực tiếp từ ma trận nhầm lẫn, trong đó ô $(i,j)$ là số tin có nhãn thật $i$ và nhãn dự đoán $j$. Precision, recall và F1 của lớp $k$ là \cite{sokolova2009systematic}:

$$
P_k=\frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FP}_k},\qquad R_k=\frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FN}_k},\qquad F1_k=\frac{2P_kR_k}{P_k+R_k}.
$$

Precision trả lời "trong các tin bị gắn nhãn $k$, bao nhiêu tin đúng là $k$"; recall trả lời "trong các tin thật sự là $k$, mô hình tìm được bao nhiêu". F1 là trung bình điều hòa của hai số, nên chỉ cao khi cả hai cùng cao.

Độ đo chính của đồ án là **Macro F1**, trung bình cộng của F1 các lớp với trọng số bằng nhau:

$$
\text{Macro F1}=\frac1K\sum_{k=1}^{K}F1_k.
$$

Khác với accuracy (tỉ lệ tin đoán đúng, $\sum_k \mathrm{TP}_k/n$) hay F1 có trọng số theo số tin của từng lớp, Macro F1 không cho lớp đông tin chiếm ưu thế. Ba nhãn của ViReCAX không cân bằng: SEEDING chỉ chiếm 23,9% tập huấn luyện. Một mô hình gần như bỏ qua SEEDING vẫn có thể đạt accuracy khá, nhưng Macro F1 sẽ giảm rõ. Macro F1 cho CLEAN, WARNING và SEEDING cùng trọng số, nên lớp ít tin như SEEDING ảnh hưởng đến độ đo ngang với lớp đông nhất. Macro F1 không phân biệt loại lỗi nào nghiêm trọng hơn; việc bỏ sót tin WARNING hay SEEDING (đoán thành CLEAN) được xem riêng qua recall từng lớp và ma trận nhầm lẫn. Bài báo ViReCAX cũng báo Macro F1 \cite{nguyen2026virecax}. Báo cáo vẫn ghi kèm accuracy và P/R/F1 từng lớp để người đọc thấy mô hình mạnh yếu ở lớp nào.

### Khoảng tin cậy bootstrap

Macro F1 trên tập validation 1.000 tin là một ước lượng có sai số do lấy mẫu: nếu lấy một tập validation khác từ cùng phân bố, con số sẽ khác. Bootstrap ước lượng mức dao động này mà không cần giả định về phân bố của độ đo \cite{efron1979bootstrap,efron1993introduction}. Từ $n$ tin đánh giá, lấy ngẫu nhiên có hoàn lại $n$ tin để được một tập bootstrap, tính lại độ đo trên tập đó, và lặp lại $R$ lần. Khoảng tin cậy phân vị 95% là khoảng giữa phân vị $2{,}5\%$ và $97{,}5\%$ của $R$ giá trị thu được. Đồ án dùng $R$ = 1.000 và cố định hạt giống ngẫu nhiên để kết quả tái lập được.

**Bootstrap ghép cặp.** Để so hai mô hình $A$ và $B$ trên cùng tập đánh giá, cả hai được tính trên **cùng** các tập bootstrap, và đại lượng được lấy mẫu lại là hiệu số $\Delta=\text{Macro F1}_A-\text{Macro F1}_B$ \cite{koehn2004statistical}. Hai mô hình thường đúng và sai trên cùng những tin dễ và khó, nên hiệu số dao động ít hơn từng độ đo riêng lẻ. Vì vậy hai khoảng tin cậy riêng chồng nhau chưa có nghĩa là hiệu số chứa 0. Báo cáo đọc kết quả theo một luật cố định: nếu khoảng tin cậy 95% của $\Delta$ không chứa 0, báo cáo viết mô hình này cao hơn mô hình kia; nếu khoảng chứa 0, báo cáo viết "chưa có bằng chứng khác biệt". Khoảng chứa 0 không có nghĩa hai mô hình tương đương, chỉ là dữ liệu hiện có chưa đủ để phân biệt.

**Bootstrap theo cụm.** Bootstrap theo tin giả định các tin độc lập với nhau. Giả định này sai khi dữ liệu có các tin gần trùng: hai bản đăng lại của cùng một tin gần như luôn được đoán giống nhau, nên lấy mẫu theo tin sẽ cho khoảng tin cậy hẹp hơn thực tế. Khi các tin được gom thành cụm, như các cụm tin gần trùng của tập huấn luyện, đơn vị lấy mẫu lại là cụm: lấy có hoàn lại các cụm, giữ nguyên mọi tin trong cụm \cite{field2007bootstrapping}. Tập validation đã được loại các tin gần trùng với tập huấn luyện ở Báo cáo tiến độ 1, nên khoảng tin cậy trên validation lấy mẫu theo tin; nhóm chưa kiểm tra validation có còn các tin gần trùng với nhau hay không; nếu có, khoảng này hẹp hơn thực tế. Mỗi kết quả trong báo cáo ghi rõ đơn vị lấy mẫu lại là tin hay cụm.

### Khoảng tin cậy cho một tỉ lệ

Với một tỉ lệ đơn giản trên mẫu nhỏ, ví dụ tỉ lệ tin có nhãn bị đánh giá là sai trong 50 tin đọc tay, báo cáo dùng khoảng Wilson \cite{wilson1927probable}. Với $\hat p$ là tỉ lệ quan sát trên $n$ tin và $z=1{,}96$:

$$
\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}.
$$

Khác với khoảng chuẩn $\hat p\pm z\sqrt{\hat p(1-\hat p)/n}$, khoảng Wilson luôn nằm trong $[0,1]$ và vẫn dùng được khi $\hat p$ gần 0 hoặc 1.

### Kết quả trên cross-validation và nhiều hạt giống

Trên cross-validation, báo cáo ghi trung bình và độ lệch chuẩn của độ đo qua năm fold, không kèm khoảng tin cậy bootstrap. Độ lệch chuẩn này phản ánh độ khó khác nhau giữa các fold, nên không dùng để kết luận một mô hình tốt hơn mô hình khác. Khi so hai mô hình trên cùng năm fold, báo cáo ghi hiệu số trong từng fold và số fold mà hiệu số có cùng dấu, và nói rõ đây là so sánh mô tả. Với mô hình có thành phần ngẫu nhiên như PhoBERT, báo cáo chạy nhiều hạt giống và ghi trung bình cùng độ lệch chuẩn giữa các hạt giống \cite{dodge2020seeds}.
