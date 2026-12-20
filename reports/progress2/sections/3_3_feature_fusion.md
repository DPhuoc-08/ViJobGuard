## Ghép đặc trưng thủ công với biểu diễn Transformer
\label{sec:fusion-theory}

PhoBERT tạo một vectơ biểu diễn toàn tin từ token `<s>`. Các dấu hiệu rủi ro như lương bất thường, yêu cầu nộp phí và chữ bị che giấu có thể được mã hóa thành vectơ riêng. Phép ghép muộn nối hai vectơ trước đầu phân loại, để đầu phân loại học cách sử dụng ngữ cảnh cùng tín hiệu có cấu trúc. Đây là một cách kết hợp văn bản với dữ liệu bảng đã được mô tả trong \cite{gu2021multimodal}.

Đặc trưng số được chuẩn hóa bằng thống kê học từ phần huấn luyện của từng fold. Giá trị thiếu được xử lý theo quy tắc ở mục \ref{sec:risk-features}. Các tín hiệu thủ công có thể bổ sung thông tin nhưng cũng có thể lặp lại thông tin trong văn bản hoặc phản ánh cách thu thập dữ liệu. Vì vậy, giá trị bổ sung của chúng phải được đo bằng so sánh với PhoBERT đơn và bằng cách lần lượt bỏ từng nhóm đặc trưng, theo thiết kế ở mục \ref{sec:rq2}.
