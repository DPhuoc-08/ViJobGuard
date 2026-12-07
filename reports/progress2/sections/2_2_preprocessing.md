## Tiền xử lý
\label{sec:preprocessing}

Mục này gom các bước biến một tin thành đầu vào của mô hình. Các bước giống nhau khi huấn luyện và khi đánh giá.

1. **Làm sạch từng trường.** Bỏ thẻ HTML, giải mã thực thể HTML, chuẩn hóa Unicode NFC, gộp khoảng trắng thừa và sửa một lỗi hiếm do mã che bị chèn giữa các ký tự.
2. **Ghép trường.** Một hàm ghép duy nhất (`build_text()`) xếp 19 trường theo thứ tự cố định thành bốn nhóm: tiêu đề, mô tả, công ty và các trường khác. Mỗi trường có tên trường đứng trước. Các cột nhãn không bao giờ được đưa vào văn bản.
3. **Xử lý trường thiếu.** Trường trống được ghi "(trống)". Các mô hình có dùng đặc trưng rủi ro còn nhận thêm cờ thiếu trường (mục \ref{sec:risk-features}).
4. **Chuẩn hóa chuỗi đã ghép.** Bỏ biểu tượng cảm xúc, chuyển chữ thường, gộp lại khoảng trắng, theo cách làm của bài báo ViReCAX \cite{nguyen2026virecax}. Chữ số, ký tự đặc biệt và từ dừng được giữ.
5. **Biểu diễn cho TF-IDF.** n-gram âm tiết, không tách từ; từ vựng và trọng số idf chỉ học từ phần huấn luyện, và học lại trong từng fold khi cross-validation (mục \ref{sec:classic-method}).
6. **Biểu diễn cho PhoBERT.** Các trường cách nhau bằng `</s>`, văn bản được tách từ bằng VnCoreNLP \cite{vu2018vncorenlp}, mã hóa bằng bộ mã hóa của PhoBERT và cắt ở 256 token, giữ phần đầu (mục \ref{sec:phobert-method}).
7. **Mã hóa nhãn.** Ba nhãn theo thứ tự cố định CLEAN, WARNING, SEEDING; với PhoBERT chúng ứng với 0, 1, 2. File dự đoán của mọi mô hình ghi xác suất theo đúng thứ tự này.

Nhóm **không tăng cường dữ liệu**: không sinh thêm tin, không lấy mẫu lại theo lớp. Mất cân bằng lớp chỉ được xử lý bằng trọng số lớp khi cross-validation chọn như vậy.

Văn bản tự do (người dùng dán vào ứng dụng, đầu ra OCR, bản chép của ảnh thật) đi qua bước làm sạch và chuẩn hóa nhưng không được ghép theo trường và không được điền "(trống)" cho các trường không có (mục \ref{sec:input-formats}).
