## Pipeline nhận dạng chữ và sai số ký tự
\label{sec:ocr-cer}

Nhận dạng ký tự quang học chuyển ảnh tin tuyển dụng thành văn bản trước khi phân loại. Pipeline gồm hai bước: phát hiện vùng chữ và nhận dạng nội dung từng vùng. Nhóm dùng bộ phát hiện PP-OCRv5_mobile_det của PaddleOCR để lấy các đa giác bao quanh dòng chữ \cite{paddleocr_detection}. Các vùng được sắp xếp theo vị trí, hiệu chỉnh phối cảnh rồi đưa vào VietOCR với cấu hình vgg_transformer để nhận dạng tiếng Việt \cite{vietocr}. Cấu hình nhận dạng được cố định trước khi đánh giá. Thứ tự đọc là một nguồn sai số riêng: một ảnh có nhiều cột có thể nhận đúng ký tự nhưng ghép thành chuỗi sai thứ tự.

Gọi $r_i$ là văn bản tham chiếu đã được người đối chiếu với ảnh và $h_i$ là chuỗi OCR của ảnh $i$. Sai số ký tự được tính bằng khoảng cách chỉnh sửa tối thiểu \cite{levenshtein1966,torchmetrics_cer}:

$$
\operatorname{CER}_i=\frac{S_i+D_i+I_i}{N_i},
$$

trong đó $S_i$, $D_i$, $I_i$ lần lượt là số phép thay thế, xóa và chèn ký tự; $N_i$ là số ký tự của chuỗi tham chiếu sau chuẩn hóa. CER càng nhỏ thì chuỗi OCR càng gần tham chiếu. Do phép chèn cũng được tính, CER có thể lớn hơn một. Tham chiếu rỗng sau chuẩn hóa không có mẫu số hợp lệ và phải được xử lý trước khi chấm.

Hai chuỗi được áp dụng cùng quy tắc chuẩn hóa: Unicode NFC, bỏ emoji và ký hiệu trang trí theo hàm chấm, bỏ dấu đầu dòng, quy các biến thể gạch ngang về cùng ký tự và gộp khoảng trắng. Chữ hoa, chữ số và dấu tiếng Việt được giữ trong lượt chấm chính. Một lượt phụ bỏ dấu trên cả hai chuỗi để khảo sát phần sai số liên quan đến dấu; đây là một thước đo bổ sung, không thay thế CER giữ dấu. Ký hiệu cho vùng không đọc chắc trong bản chép được giữ theo quy tắc chấm hiện hành; vì vậy cần công bố số vùng này như một hạn chế của tham chiếu.

Với một nhóm ảnh, báo cáo trung bình và trung vị CER theo ảnh. Trung bình theo ảnh cho mỗi ảnh cùng trọng số, còn CER toàn tập là tổng số phép chỉnh sửa chia tổng số ký tự tham chiếu, nên hai cách tổng hợp có thể khác nhau khi độ dài tin không đồng đều. Ảnh thật, ảnh dựng sạch và ảnh dựng nhiễu được trình bày riêng. Ảnh dựng có bố cục và văn bản được kiểm soát nên kết quả của chúng chỉ phản ánh một điều kiện đầu vào thuận lợi hơn, cần đối chiếu với ảnh thật trước khi diễn giải khả năng áp dụng.

Độ tin cậy OCR là điểm do bộ nhận dạng trả về cho từng dòng, không phải xác suất đã được hiệu chuẩn rằng cả tin được đọc đúng. Có thể tổng hợp các điểm hữu hạn thành một điểm trung bình theo ảnh để khảo sát quan hệ với CER; ảnh thiếu điểm cần được báo riêng. Quan hệ này sẽ được đánh giá bằng dữ liệu quan sát, không được suy ra chỉ từ giá trị điểm của bộ nhận dạng.
