## Ảnh hưởng của OCR đến dự đoán và cơ chế rà soát
\label{sec:rq3-protocol}

Thiết kế đánh giá so sánh hai đầu vào của cùng một mô hình đã cố định: văn bản được người chép từ ảnh và văn bản OCR của chính ảnh đó. Hai nhánh dùng cùng hàm chuẩn hóa văn bản tự do, không ghép các trường dữ liệu như dữ liệu huấn luyện, và cùng bộ phân loại; mô hình kết hợp dùng biến thể bỏ cờ thiếu trường. Việc đối chiếu dựa trên mã ảnh để tránh ghép nhầm các bản của những tin khác nhau.

Với mô hình $f_m$, đặt $y^{\mathrm{ref}}_{im}=f_m(r_i)$ và $y^{\mathrm{ocr}}_{im}=f_m(h_i)$. Tỉ lệ đổi dự đoán được định nghĩa:

$$
\operatorname{FlipRate}_m=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\!\left[y^{\mathrm{ocr}}_{im}\ne y^{\mathrm{ref}}_{im}\right].
$$

Tỉ lệ này được mô tả theo mô hình và theo ba khoảng CER xác định trước: dưới 10%, từ 10% đến dưới 25%, và từ 25% trở lên. Một dự đoán thay đổi chưa đủ để kết luận trở thành sai: dự đoán từ bản chép cũng có thể sai. Chỉ khi có nhãn phân loại chuẩn mới tính được Macro F1 và hiệu số $\Delta F=F^{\mathrm{ocr}}-F^{\mathrm{ref}}$. Phép so sánh hiệu số dùng paired bootstrap trên cùng các tin nguồn; các trang hoặc biến thể của cùng một tin được giữ cùng cụm. Nếu khoảng tin cậy của hiệu số chứa không, kết luận là “chưa có bằng chứng khác biệt”.

Để hỗ trợ sử dụng thực tế, đặt $q_i$ là trung bình độ tin cậy của các dòng có điểm trong ảnh $i$; dòng không có điểm bị bỏ qua. Ảnh có $q_i<\tau$, hoặc không có dòng nào có điểm, được chuyển sang rà thủ công. Ngưỡng chỉ được chọn trên ảnh thật. Các tin nguồn được chia ngẫu nhiên với hạt giống cố định thành hai nửa bằng nhau, mọi ảnh của cùng một tin nằm ở cùng một nửa. Trên nửa dùng để chọn, $\tau$ là giá trị nhỏ nhất sao cho tập ảnh chuyển rà chứa ít nhất 80% số ảnh đổi dự đoán. Mỗi mô hình có một ngưỡng $\tau$ riêng; giá trị $\tau$ được ghi vào sổ đăng ký trước khi đo trên nửa còn lại và không được chọn lại theo nửa này. Trên nửa đánh giá, nhóm báo cáo tỉ lệ ảnh chuyển rà, tỉ lệ ca đổi dự đoán được bắt kèm khoảng tin cậy 95% bootstrap theo tin nguồn, và tỉ lệ đổi dự đoán trong phần được xử lý tự động. Để so sánh với rà ngẫu nhiên cùng tỉ lệ chuyển rà trên nửa đánh giá, nhóm tính hiệu số giữa tỉ lệ bắt ca đổi dự đoán và tỉ lệ ảnh chuyển rà, ước lượng khoảng tin cậy 95% bằng bootstrap ghép cặp theo tin nguồn với 1.000 lần lấy mẫu lại và kết luận “chưa có bằng chứng độ tin cậy OCR tốt hơn rà ngẫu nhiên” nếu khoảng tin cậy chứa 0. Ứng dụng triển khai dùng ngưỡng $\tau$ của mô hình được chọn sau bước đóng băng mô hình.

Ảnh dựng từ tập test được giữ cho đánh giá sau khi mở khóa test theo giao thức chung. Kết quả của chúng không được dùng để chọn ngưỡng rà soát. Khi có nhãn chuẩn và được phép đánh giá, cần báo đồng thời độ phủ tự động, khối lượng chuyển sang người và chất lượng phân loại trên phần được giữ, vì một ngưỡng loại nhiều ảnh có thể làm chất lượng phần còn lại trông thuận lợi hơn.

Phần này trình bày giao thức, chưa báo số đo hoặc ngưỡng đã chọn. Kết quả sẽ được điền từ nguồn số liệu đã kiểm tra sau khi bản chép, đầu ra OCR và dự đoán của các mô hình đã sẵn sàng.

Ảnh dựng hiển thị văn bản có cấu trúc và còn các dòng “(trống)”. Vì vậy, hiệu số Macro F1 trên ảnh dựng chỉ đo ảnh hưởng của nhiễu OCR, không đo ảnh hưởng do mất cấu trúc trường. Ảnh hưởng của việc mất cấu trúc cần được đánh giá riêng.
