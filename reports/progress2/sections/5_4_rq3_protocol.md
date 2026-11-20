## Ảnh hưởng của OCR đến dự đoán và cơ chế rà soát
\label{sec:rq3-protocol}

Thiết kế đánh giá so sánh hai đầu vào của cùng một mô hình đã cố định: văn bản được người chép từ ảnh và văn bản OCR của chính ảnh đó. Hai nhánh dùng cùng hàm chuẩn hóa văn bản tự do và cùng bộ phân loại; thay đổi duy nhất được khảo sát là nguồn văn bản. Cả hai nhánh dùng hàm \texttt{preprocess\_free\_text()} thay cho cách ghép các trường dữ liệu; mô hình kết hợp dùng biến thể bỏ cờ thiếu trường. Việc đối chiếu dựa trên mã ảnh để tránh ghép nhầm các bản của những tin khác nhau.

Với mô hình $f_m$, đặt $y^{\mathrm{ref}}_{im}=f_m(r_i)$ và $y^{\mathrm{ocr}}_{im}=f_m(h_i)$. Tỉ lệ đổi dự đoán được định nghĩa:

$$
\operatorname{FlipRate}_m=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\!\left[y^{\mathrm{ocr}}_{im}\ne y^{\mathrm{ref}}_{im}\right].
$$

Tỉ lệ này được mô tả theo mô hình và theo các khoảng CER đã xác định trước. Một dự đoán thay đổi chưa đủ để kết luận trở thành sai: dự đoán từ bản chép cũng có thể sai. Chỉ khi có nhãn phân loại chuẩn mới tính được Macro F1 và hiệu số $\Delta F=F^{\mathrm{ocr}}-F^{\mathrm{ref}}$. Phép so sánh hiệu số dùng paired bootstrap trên cùng các tin nguồn; các trang hoặc biến thể của cùng một tin được giữ cùng cụm. Nếu khoảng tin cậy của hiệu số chứa không, kết luận là “chưa có bằng chứng khác biệt”.

Để hỗ trợ sử dụng thực tế, đặt $q_i$ là điểm OCR tổng hợp của ảnh và chọn ngưỡng $\tau$: ảnh có $q_i<\tau$ hoặc thiếu điểm được chuyển sang rà thủ công. Trước khi chạy, phải ghi rõ cách tổng hợp điểm, tiêu chí chọn ngưỡng, quy tắc xử lý điểm thiếu và cách chia dữ liệu. Ngưỡng được chọn trên một phần ảnh thật hoặc trên ảnh dựng từ tập validation; nếu dùng ảnh thật, các bản cùng nguồn tin phải ở cùng phía của phép chia. Mỗi mô hình có một ngưỡng $\tau$ riêng và giá trị $\tau$ phải được ghi vào sổ đăng ký trước khi đo trên phần đánh giá; ứng dụng triển khai sử dụng ngưỡng $\tau$ của mô hình được chọn sau bước đóng băng mô hình. Hiệu quả sau chọn ngưỡng được đo trên phần còn lại, không chọn lại ngưỡng theo phần đánh giá.

Ảnh dựng từ tập test được giữ cho đánh giá sau khi mở khóa test theo giao thức chung. Kết quả của chúng không được dùng để chọn ngưỡng rà soát. Khi có nhãn chuẩn và được phép đánh giá, cần báo đồng thời độ phủ tự động, khối lượng chuyển sang người và chất lượng phân loại trên phần được giữ, vì một ngưỡng loại nhiều ảnh có thể làm chất lượng phần còn lại trông thuận lợi hơn.

Phần này trình bày giao thức, chưa báo số đo hoặc ngưỡng đã chọn. Kết quả sẽ được điền từ nguồn số liệu đã kiểm tra sau khi bản chép, đầu ra OCR và dự đoán của các mô hình đã sẵn sàng.

Ảnh dựng hiển thị văn bản có cấu trúc và còn các dòng “(trống)”. Vì vậy, hiệu số Macro F1 trên ảnh dựng chỉ đo ảnh hưởng của nhiễu OCR, không đo ảnh hưởng do mất cấu trúc trường. Ảnh hưởng của việc mất cấu trúc cần được đánh giá riêng.
