## Ảnh hưởng của OCR đến dự đoán và cơ chế rà soát
\label{sec:rq3-protocol}

Mục này trình bày kết quả đo chất lượng nhận dạng chữ trên ảnh dựng và ảnh chụp màn hình thật theo đường ống OCR đã cố định (mục \ref{sec:ocr-cer}), phân tích liên hệ giữa điểm tin cậy nhận dạng và sai số ký tự, cùng kết quả đo tỉ lệ đổi dự đoán và đánh giá ngưỡng chuyển rà soát thủ công cho câu hỏi nghiên cứu thứ ba.

### Tỉ lệ lỗi ký tự (CER) theo loại ảnh và phân rã lỗi

Đường ống OCR giữ cố định gồm phát hiện vùng chữ bằng `PP-OCRv5_mobile_det` và nhận dạng tiếng Việt bằng `VietOCR vgg_transformer`, không tinh chỉnh lại theo kết quả đánh giá. Các giả thuyết so sánh theo loại ảnh được ghi vào sổ đăng ký trước khi chạy lượt 300 ảnh thật (nhóm đã xem số thăm dò trên 30 ảnh thật đầu tiên và lượt ảnh dựng trước thời điểm đăng ký).

Trong 30 ảnh đầu, người rà gõ bản chép của ảnh đầu tiên và đối chiếu từng dòng của cả 30 bản với ảnh gốc. Trợ lý AI hỗ trợ soạn nháp cho các ảnh còn lại. Bản nháp của 9 ảnh trong khối này xuất phát từ chính hệ thống OCR đang được đánh giá (phát hiện vùng chữ bằng PP-OCRv5 và nhận dạng bằng VietOCR). Nếu bước rà bỏ sót lỗi có sẵn trong nháp, CER của các ảnh này có thể thấp hơn mức lỗi thực tế.

Với 270 ảnh mở rộng, AI soạn nháp và hai thành viên rà ba phần, mỗi phần 90 ảnh. Một thành viên đối chiếu từng dòng ở phần đầu và rà tay trước ở phần cuối rồi dùng AI đối chiếu từng dòng. Ở phần giữa, thành viên còn lại xác nhận từng chỗ sửa theo gợi ý đối chiếu ảnh của AI. Người rà duyệt từng chỗ sửa trước khi chốt. Đợt đối chiếu độc lập lấy mẫu 6 ảnh ở phần đầu của khối mở rộng; hai phần còn lại chưa được đối chiếu độc lập. Ảnh gốc và bản chép được lưu riêng ngoài kho mã, có tổng kiểm SHA-256. Tên người và số điện thoại được che trong các ví dụ trích dẫn.

Cả hai phía văn bản chuẩn và đầu ra OCR đều đi qua cùng bước chuẩn hóa nội dung (Unicode NFC, bỏ ký hiệu trang trí và dấu đầu dòng, chuẩn hóa dấu gạch và khoảng trắng). Bảng \ref{tab:ocr-cer} tóm tắt kết quả trên 141 trang ảnh dựng sạch, 141 trang ảnh dựng nhiễu và 300 ảnh chụp màn hình thật.

| Loại ảnh | Số ảnh | Ký tự chuẩn | CER trung bình (%) | CER trung vị (%) | CER toàn tập (%) | CER bỏ dấu (%) | Sai số không tính thứ tự (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ảnh dựng sạch | 141 | 99.016 | 7,36 | 6,77 | 7,48 | 7,17 | 6,32 |
| Ảnh dựng nhiễu | 141 | 99.016 | 15,56 | 8,50 | 16,99 | 16,56 | 15,79 |
| Ảnh chụp màn hình thật | 300 | 594.010 | 32,36 | 31,22 | 37,40 | 36,47 | 4,57 |

Bảng: Tỉ lệ lỗi ký tự (CER) sau chuẩn hóa nội dung theo loại ảnh với cấu hình OCR cố định. Sai số không tính thứ tự so sánh đa tập ký tự bỏ khoảng trắng, không tính sai lệch thứ tự dòng hay cột. \label{tab:ocr-cer}

Hai phép so sánh CER toàn tập đã đăng ký (bootstrap 1.000 lần theo tin nguồn, mức tin cậy 95%) đều cho khoảng tin cậy không chứa 0. Thứ nhất, ảnh dựng nhiễu có CER toàn tập cao hơn ảnh dựng sạch +9,51 điểm CER, khoảng tin cậy 95% ghép cặp theo tin nguồn là [+6,11; +13,24]. Khi tách ảnh dựng nhiễu theo góc nghiêng, mức tăng tập trung ở nhóm góc xoay lớn nhất từ 2,5 đến 3,0 độ (42 trang: CER toàn tập 35,87%, trung vị 25,78%, có 20 trang lớn hơn 30%), còn ba khoảng góc nhỏ hơn là 1,0–1,5 độ (30 trang, 8,23%), 1,5–2,0 độ (34 trang, 7,67%) và 2,0–2,5 độ (35 trang, 9,16%) đều không có trang nào lớn hơn 30%. Thứ hai, 300 ảnh chụp màn hình thật có CER toàn tập cao hơn ảnh dựng sạch +29,92 điểm CER, khoảng tin cậy 95% độc lập theo tin nguồn và ảnh là [+27,42; +32,25]. Ảnh dựng dùng một cột chữ, phông đều và không có giao diện xung quanh. Kết quả trên ảnh dựng mô tả điều kiện dựng ảnh đã thử; không thể suy rộng thành cận dưới CER cho ảnh thật nói chung.

Điểm đáng chú ý nhất ở Bảng \ref{tab:ocr-cer} là **sai số ký tự không tính thứ tự trên 300 ảnh thật chỉ đạt 4,57%**, thấp hơn rất nhiều so với CER toàn tập 37,40%. Điều này cho thấy phần lớn CER trên ảnh thật đến từ **sai thứ tự đọc giữa các cột** chứ không phải nhận dạng sai mặt chữ. Bảng \ref{tab:ocr-sources} kiểm chứng nhận định này khi phân tách 300 ảnh thật theo nguồn ảnh và theo khối thu thập.

| Phân nhóm ảnh thật | Số ảnh | Ký tự chuẩn | CER trung bình (%) | CER trung vị (%) | CER toàn tập (%) | Sai số không tính thứ tự (%) | Ảnh có CER > 40% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trang web tuyển dụng | 228 | 497.299 | 39,66 | 40,75 | 42,34 | 4,03 | 116 |
| Facebook: trang tuyển dụng | 65 | 90.326 | 9,18 | 5,71 | 12,13 | 7,51 | 2 |
| Facebook: nhóm tuyển dụng | 7 | 6.385 | 9,62 | 10,38 | 10,15 | 5,33 | 0 |
| Facebook (gộp) | 72 | 96.711 | 9,22 | 5,95 | 12,00 | 7,36 | 2 |
| Khối đầu (30 ảnh thăm dò) | 30 | 27.855 | 25,24 | 26,52 | 24,81 | 6,10 | 6 |
| Khối mở rộng (270 ảnh sau) | 270 | 566.155 | 33,15 | 31,54 | 38,02 | 4,50 | 112 |

Bảng: Phân rã CER trên 300 ảnh chụp màn hình thật theo nguồn ảnh và khối thu thập (khối đầu gồm 23 ảnh web; khối mở rộng gồm 205 ảnh web). \label{tab:ocr-sources}

Trên 228 ảnh trang web tuyển dụng có bố cục nhiều cột, CER toàn tập lên tới 42,34% (116 ảnh lớn hơn 40%), nhưng sai số không tính thứ tự chỉ còn 4,03%. Ngược lại, 72 ảnh bài đăng Facebook một cột có CER toàn tập chỉ 12,00% (chỉ 2 ảnh lớn hơn 40%), với sai số không tính thứ tự là 7,36%. Khối 270 ảnh mở rộng có nhiều tin dài và nhiều cột hơn khối 30 ảnh đầu (trung bình số ký tự chuẩn mỗi ảnh lớn hơn), kéo CER toàn tập từ 24,81% lên 38,02% trong khi sai số không tính thứ tự giảm từ 6,10% xuống 4,50%.

Chẩn đoán chi tiết trên 594.010 ký tự chấm của 300 ảnh thật cho thấy các nguồn sai số ký tự cụ thể gồm: (i) lỗi dấu thanh tiếng Việt chỉ đóng góp 0,93 điểm CER (37,40% giữ dấu so với 36,47% bỏ dấu; 5.531 phép sửa trên 299 ảnh); (ii) ký hiệu đoạn mờ không đọc được `[?]` trong văn bản chuẩn xuất hiện 403 lần trên 174 ảnh (1.209 ký tự chấm) và được giữ nguyên theo quy tắc chấm hiện hành; (iii) ký tự tiền tệ `₫` nằm ngoài từ điển VietOCR xuất hiện 9 lần trên 5 ảnh (ví dụ chuỗi `20m-28m ₫/month` bị đọc thành `20m-28m đ/month`); (iv) dấu gạch ngang dài xuất hiện 317 lần trên 124 ảnh trước chuẩn hóa; và trên ảnh dựng sạch có 1.800 ký tự phân cách trường `|` trên 139 ảnh. Một số lỗi nhận dạng tiêu biểu đã che thông tin cá nhân gồm mất dấu hỏi (`TUYỂN DỤNG` thành `TUYÊN DỤNG`, 4 lần), sai dấu thanh (`Lương tối thiểu` thành `Lương tối thiều`, 1 lần) và đọc nhầm ký tự thành chữ số (`Áp code #500EXTRA` thành `Áp code 4500EXTRA`, 1 lần).

### Liên hệ giữa độ tin cậy nhận dạng và CER

Trên cùng hai lượt chạy cố định, toàn bộ ảnh ở cả ba loại đều có điểm tin cậy nhận dạng (0 ảnh thiếu điểm). Bảng \ref{tab:ocr-conf} và Hình \ref{fig:h13-confidence-cer} trình bày hệ số tương quan thứ hạng Spearman $\rho$ giữa độ tin cậy trung bình theo ảnh và CER từng ảnh, kèm khoảng tin cậy 95% bootstrap 1.000 lần theo nhóm tin nguồn.

| Loại ảnh | Số ảnh | Ảnh thiếu điểm | Nhóm tin nguồn | Trung vị độ tin cậy | Spearman $\rho$ | KTC 95% |
|---|---:|---:|---:|---:|---:|---|
| Ảnh dựng sạch | 141 | 0 | 100 | 0,891 | −0,689 | [−0,779; −0,576] |
| Ảnh dựng nhiễu | 141 | 0 | 100 | 0,887 | −0,746 | [−0,837; −0,621] |
| Ảnh chụp màn hình thật | 300 | 0 | 300 | 0,874 | −0,488 | [−0,574; −0,386] |

Bảng: Tương quan thứ hạng Spearman giữa độ tin cậy trung bình của các dòng trong ảnh và CER từng ảnh. \label{tab:ocr-conf}

![Liên hệ giữa độ tin cậy OCR và CER theo loại ảnh](../figures/H13_confidence_cer.png)

Hình: Phân tán giữa độ tin cậy nhận dạng trung bình theo ảnh và CER theo ba loại ảnh. \label{fig:h13-confidence-cer}

Ở cả ba loại ảnh, khoảng tin cậy 95% của Spearman $\rho$ đều nằm hoàn toàn dưới 0, xác nhận giả thuyết đã đăng ký rằng ảnh có điểm nhận dạng trung bình cao hơn có xu hướng CER thấp hơn. Tuy nhiên, tương quan trên ảnh thật ($\rho = -0,488$, khoảng tin cậy [−0,574; −0,386]) yếu hơn so với ảnh dựng sạch (−0,689) và ảnh dựng nhiễu (−0,746), do nhiều trang web nhiều cột có các dòng chữ rõ nét (điểm tin cậy cao) nhưng vẫn mang CER lớn vì thứ tự ghép cột. Kết quả này chỉ mô tả liên hệ; ngưỡng chuyển rà soát thủ công được chọn riêng theo giao thức ở phần dưới, không chọn từ biểu đồ này.

### Giao thức đánh giá tỉ lệ đổi dự đoán và ngưỡng rà soát

Thiết kế đánh giá so sánh hai đầu vào của cùng một mô hình đã cố định: văn bản được người rà từ ảnh và văn bản OCR của chính ảnh đó. Hai nhánh dùng cùng hàm chuẩn hóa văn bản tự do, không ghép các trường dữ liệu như dữ liệu huấn luyện, và cùng bộ phân loại. Mô hình kết hợp chưa có kết quả và được chuyển sang giai đoạn cuối (mục \ref{sec:rq2}); nếu đánh giá trên ảnh thật thì dùng biến thể bỏ cờ thiếu trường. Việc đối chiếu dựa trên mã ảnh để tránh ghép nhầm các bản của những tin khác nhau.

Với mô hình $f_m$, đặt $y^{\mathrm{ref}}_{im}=f_m(r_i)$ và $y^{\mathrm{ocr}}_{im}=f_m(h_i)$. Tỉ lệ đổi dự đoán được định nghĩa:

$$
\operatorname{FlipRate}_m=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\!\left[y^{\mathrm{ocr}}_{im}\ne y^{\mathrm{ref}}_{im}\right].
$$

Tỉ lệ này được mô tả theo mô hình và theo ba khoảng CER xác định trước: dưới 10%, từ 10% đến dưới 25%, và từ 25% trở lên. Do kết quả ở Bảng \ref{tab:ocr-sources} cho thấy phần lớn ảnh web bị dồn vào nhóm CER từ 25% trở lên vì thứ tự cột, nhóm đăng ký bổ sung thêm hai bảng phụ trước khi sinh dự đoán: tách tỉ lệ đổi dự đoán theo ba khoảng sai số ký tự không tính thứ tự (dưới 5%, từ 5% đến dưới 10%, từ 10% trở lên) và theo nguồn ảnh (trang web nhiều cột so với Facebook một cột). Một dự đoán thay đổi chưa đủ để kết luận trở thành sai: dự đoán từ bản chép cũng có thể sai. Chỉ khi có nhãn phân loại chuẩn mới tính được Macro F1 và hiệu số $\Delta F=F^{\mathrm{ocr}}-F^{\mathrm{ref}}$. Phép so sánh hiệu số dùng paired bootstrap trên cùng các tin nguồn; các trang hoặc biến thể của cùng một tin được giữ cùng cụm. Nếu khoảng tin cậy của hiệu số chứa không, kết luận là “chưa có bằng chứng khác biệt”.

Để đánh giá phương án rà soát, đặt $q_i$ là trung bình độ tin cậy của các dòng có điểm trong ảnh $i$; dòng không có điểm bị bỏ qua. Ảnh có $q_i<\tau$, hoặc không có dòng nào có điểm, được chuyển sang rà thủ công. Ngưỡng chỉ được chọn trên ảnh thật. Các tin nguồn được chia ngẫu nhiên với hạt giống cố định thành hai nửa bằng nhau, mọi ảnh của cùng một tin nằm ở cùng một nửa. Trên nửa dùng để chọn, $\tau$ là giá trị nhỏ nhất sao cho tập ảnh chuyển rà chứa ít nhất 80% số ảnh đổi dự đoán. Mỗi mô hình có một ngưỡng $\tau$ riêng; giá trị $\tau$ được ghi vào sổ đăng ký trước khi đo trên nửa còn lại và không được chọn lại theo nửa này. Trên nửa đánh giá, nhóm báo cáo tỉ lệ ảnh chuyển rà, tỉ lệ ca đổi dự đoán được bắt kèm khoảng tin cậy 95% bootstrap theo tin nguồn, và tỉ lệ đổi dự đoán trong phần được xử lý tự động. Để so sánh với rà ngẫu nhiên cùng tỉ lệ chuyển rà trên nửa đánh giá, nhóm tính hiệu số giữa tỉ lệ bắt ca đổi dự đoán và tỉ lệ ảnh chuyển rà, ước lượng khoảng tin cậy 95% bằng bootstrap ghép cặp theo tin nguồn với 1.000 lần lấy mẫu lại. Nếu khoảng tin cậy chứa 0, kết luận là chưa có bằng chứng về lợi thế của độ tin cậy OCR so với rà ngẫu nhiên.

Ảnh dựng từ tập test được giữ cho đánh giá sau khi mở khóa test theo giao thức chung. Kết quả của chúng không được dùng để chọn ngưỡng rà soát. Khi có nhãn chuẩn và được phép đánh giá, cần báo đồng thời độ phủ tự động, khối lượng chuyển sang người và chất lượng phân loại trên phần được giữ, vì một ngưỡng loại nhiều ảnh có thể làm chất lượng phần còn lại trông thuận lợi hơn.

Ảnh dựng hiển thị văn bản có cấu trúc và còn các dòng “(trống)”. Vì vậy, hiệu số Macro F1 trên ảnh dựng chỉ đo ảnh hưởng của nhiễu OCR, không đo ảnh hưởng do mất cấu trúc trường. Ảnh hưởng của việc mất cấu trúc được đánh giá riêng ở mục \ref{sec:input-formats}.

### Kết quả trên ảnh chụp màn hình thật

Bảng \ref{tab:rq3-flips} trình bày kết quả trên 300 ảnh thật cho TF-IDF + hồi quy logistic, TF-IDF + SVM và hai cấu hình PhoBERT. Tỉ lệ quan sát của hồi quy logistic và SVM thấp nhất ở nhóm CER dưới 10%. Hai cấu hình PhoBERT có tỉ lệ thấp nhất ở nhóm CER giữa. Tỉ lệ đổi dự đoán ở nhóm CER từ 25% trở lên cao hơn nhóm dưới 10% ở cả bốn mô hình. Chỉ SVM có tỉ lệ tăng qua từng khoảng. Các chênh lệch theo khoảng CER được trình bày dưới dạng mô tả. Nhóm CER từ 25% trở lên chủ yếu là ảnh trang web nhiều cột (Bảng \ref{tab:ocr-sources}), nên cần diễn giải mức CER cùng nguồn ảnh. Mô hình kết hợp chưa có kết quả trong lượt này.

| Mô hình | Toàn tập [KTC 95%] | CER < 10% | 10% ≤ CER < 25% | CER ≥ 25% |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 10,0% [6,7; 13,3] | 6,5% | 14,5% | 9,8% |
| TF-IDF + SVM | 11,7% [8,0; 15,7] | 3,2% | 5,5% | 16,4% |
| PhoBERT (đơn) | 21,0% [16,0; 26,0] | 14,5% | 7,3% | 27,3% |
| PhoBERT (ensemble) | 18,0% [13,7; 22,7] | 9,7% | 5,5% | 24,6% |

Bảng: Tỉ lệ đổi dự đoán trên ảnh thật theo mô hình và khoảng CER. KTC 95% toàn tập được tính bằng bootstrap theo tin nguồn. \label{tab:rq3-flips}

Trong phân tích bổ sung theo nguồn, tỉ lệ đổi dự đoán trên trang web và Facebook lần lượt là 10,5% và 8,3% với hồi quy logistic, 13,6% và 5,6% với SVM. Chênh lệch quan sát của cả hai mô hình đều nhỏ hơn chênh lệch CER toàn tập giữa hai nguồn (42,34% và 12,00% ở Bảng \ref{tab:ocr-sources}), phù hợp dự đoán cho mô hình túi từ. Hai cấu hình PhoBERT cũng cho chênh lệch quan sát nhỏ hơn chênh lệch CER toàn tập (23,7% và 12,5% với PhoBERT đơn, 20,6% và 9,7% với ensemble). Khi chia theo sai số ký tự không tính thứ tự, tỉ lệ quan sát của hồi quy logistic tăng qua các khoảng, còn SVM và hai cấu hình PhoBERT không theo xu hướng này. Nhóm sai số từ 10% trở lên chỉ có 8 ảnh.

Bảng \ref{tab:rq3-review} áp dụng các ngưỡng đã đăng ký trên 150 ảnh của nửa đánh giá. Các ngưỡng chuyển từ 70,0% đến 84,0% ảnh sang rà thủ công. Tỉ lệ bắt ca quan sát được của PhoBERT đơn và ensemble lần lượt là 78,3% và 76,9% trên nửa đánh giá. KTC 95% của hiệu số so với rà ngẫu nhiên chứa 0 ở cả bốn mô hình. Chưa có bằng chứng độ tin cậy OCR trung bình giúp bắt được nhiều ca đổi dự đoán hơn rà ngẫu nhiên ở cùng tỉ lệ chuyển rà.

| Mô hình | Ảnh chuyển rà | Ca đổi được bắt [KTC 95%] | Hiệu so với rà ngẫu nhiên [KTC 95%] | Ca đổi trong phần tự động |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 82,7% | 13/15 [66,7%; 100,0%] | +4,0 [−15,3; +19,3] | 7,7% |
| TF-IDF + SVM | 84,0% | 15/17 [71,4%; 100,0%] | +4,2 [−12,6; +18,0] | 8,3% |
| PhoBERT (đơn) | 75,3% | 18/23 [59,1%; 94,7%] | +2,9 [−14,8; +18,0] | 13,5% |
| PhoBERT (ensemble) | 70,0% | 20/26 [58,3%; 93,1%] | +6,9 [−9,4; +22,8] | 13,3% |

Bảng: Kết quả rà thủ công trên nửa đánh giá. Hiệu so với rà ngẫu nhiên tính bằng điểm phần trăm. KTC 95% của tỉ lệ bắt ca và hiệu số tính bằng bootstrap theo tin nguồn. \label{tab:rq3-review}

Từ kết quả ở Bảng \ref{tab:rq3-review}, vì các ngưỡng đã đăng ký chuyển 70,0%–84,0% ảnh sang rà thủ công mà chưa có bằng chứng về lợi thế của độ tin cậy OCR trung bình so với rà ngẫu nhiên, ứng dụng triển khai nên hiển thị chỉ số này như thông tin tham khảo cho người dùng thay vì dùng làm ngưỡng cứng để chặn dự đoán.

### Mức thay đổi Macro F1 trên ảnh dựng

Kết quả trên ảnh thật trả lời về độ nhạy của dự đoán với đầu vào OCR và hiệu quả của điểm tin cậy nhận dạng khi tìm ca đổi dự đoán. Chúng không xác định dự đoán nào đúng, nên không thay thế phép đo chất lượng phân loại có nhãn chuẩn. Tương quan âm giữa điểm nhận dạng và CER cũng không bảo đảm ngưỡng nhận dạng hữu ích cho phân loại; hai phép đo có mục tiêu khác nhau.

Sau khi mở test (mục \ref{sec:test-results}), nhóm đo trên 100 tin nguồn với đúng ba checkpoint đã đóng băng: TF-IDF + LR, TF-IDF + SVM và PhoBERT seed 42. Các trang của cùng một tin được ghép theo thứ tự trước khi dự đoán. Cả ba nhánh dùng cùng trọng số và chuẩn hóa văn bản tự do. Mốc là văn bản hiển thị gốc của chính các ảnh dựng. KTC 95% của hiệu số dùng bootstrap ghép cặp 1.000 lần theo tin nguồn. Theo đăng ký trước khi mở test, chỉ xác nhận mức giảm ở từng cặp mô hình–loại ảnh nếu hiệu số âm và cận trên KTC dưới 0.

| Mô hình | Loại ảnh | Macro F1 gốc | Macro F1 OCR | ΔMacro F1 [KTC 95%] |
|---|---|---:|---:|---:|
| TF-IDF + LR | Sạch | 0,5269 | 0,5135 | −0,0134 [−0,0488; +0,0142] |
| TF-IDF + LR | Nhiễu | 0,5269 | 0,5004 | −0,0266 [−0,0706; +0,0067] |
| TF-IDF + SVM | Sạch | 0,5392 | 0,5530 | +0,0138 [−0,0162; +0,0534] |
| TF-IDF + SVM | Nhiễu | 0,5392 | 0,5443 | +0,0051 [−0,0402; +0,0526] |
| PhoBERT seed 42 | Sạch | 0,6109 | 0,5962 | −0,0147 [−0,0835; +0,0606] |
| PhoBERT seed 42 | Nhiễu | 0,6109 | 0,5302 | −0,0807 [−0,1685; +0,0059] |

Bảng: Hiệu Macro F1 (OCR trừ gốc) trên ảnh dựng từ test. Hiệu được tính trước khi làm tròn. \label{tab:rq3-synth}

Cả sáu KTC ở Bảng \ref{tab:rq3-synth} đều chứa 0: chưa có bằng chứng khác biệt cho từng cặp và không cặp nào đạt tiêu chí xác nhận mức giảm. Ước lượng điểm của ΔMacro F1 trên ảnh nhiễu thấp hơn trên ảnh sạch ở cả ba mô hình, kể cả SVM có hiệu số dương ở hai loại ảnh. So sánh này chỉ mang tính mô tả. Kết quả áp dụng cho điều kiện dựng ảnh đã thử; tập test không được dùng để chọn lại mô hình, cấu hình OCR hay ngưỡng rà soát.
