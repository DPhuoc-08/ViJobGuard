# Phần OCR và ảnh hưởng đến phân loại — ghi chú vấn đáp

## Giải thích phần phụ trách

Pipeline phát hiện vùng chữ bằng PaddleOCR, hiệu chỉnh từng vùng rồi nhận dạng bằng VietOCR. Ảnh thật có bản chép do người đối chiếu làm tham chiếu; ảnh dựng có văn bản nguồn. CER đo sai số ký tự sau khi áp dụng cùng quy tắc chuẩn hóa lên cả hai chuỗi. Báo cáo tách ảnh thật, ảnh sạch, ảnh nhiễu và tách trung bình theo ảnh khỏi CER toàn tập. Điểm OCR là điểm của bộ nhận dạng, chưa phải xác suất cả tin đúng. So sánh dự đoán từ OCR và bản chép trên cùng tin giúp mô tả độ nhạy của mô hình với lỗi OCR. Tỉ lệ đổi nhãn không đồng nghĩa tỉ lệ sai, còn hiệu số Macro F1 cần nhãn chuẩn. Ngưỡng rà người phải được chọn trên dữ liệu dành cho chọn ngưỡng, đánh giá trên phần khác; ảnh dựng từ test không được dùng chọn ngưỡng. Khi chưa có dữ liệu đã duyệt hoặc chưa mở khóa test, chỉ trình bày giao thức và không tự điền kết quả.

## Mười câu hỏi dự kiến

1. **Vì sao tách phát hiện và nhận dạng?** Phát hiện xác định vị trí dòng; nhận dạng suy ra ký tự trên vùng đã cắt. Hai bước có kiểu lỗi khác nhau.
2. **CER tính thế nào?** Tổng thay thế, xóa, chèn tối thiểu chia số ký tự tham chiếu sau chuẩn hóa; mẫu số phải khác không.
3. **CER có thể lớn hơn một không?** Có, vì số ký tự chèn không bị giới hạn bởi độ dài tham chiếu.
4. **Tại sao chuẩn hóa hai phía?** Để tránh phạt khác biệt trình bày đã quyết định bỏ qua; vẫn giữ dấu và chữ số trong phép chấm chính.
5. **Bỏ dấu có che lỗi không?** Có thể; do đó CER bỏ dấu chỉ dùng bổ sung bên cạnh CER giữ dấu.
6. **Trung bình CER và CER toàn tập khác gì?** Một bên cho ảnh cùng trọng số; một bên cho ký tự tham chiếu cùng trọng số.
7. **Điểm OCR cao có bảo đảm chữ đúng?** Không. Cần đo quan hệ điểm với lỗi và đánh giá cơ chế chuyển người trên dữ liệu riêng.
8. **Đổi dự đoán có nghĩa là OCR làm mô hình sai không?** Không. Cần nhãn chuẩn mới xác định đúng/sai của từng dự đoán.
9. **Tránh rò rỉ khi chọn ngưỡng thế nào?** Chia dữ liệu theo tin nguồn trước khi chọn, không dùng ảnh từ test; giữ nguyên ngưỡng khi đo trên phần đánh giá.
10. **KTC của hiệu số F1 chứa không thì nói gì?** Chưa có bằng chứng khác biệt theo phép so sánh đã thực hiện, không kết luận mô hình tương đương.

Ghi chú: đây là bản chuẩn bị lý thuyết; cập nhật kết quả thực nghiệm và giới hạn sau khi dữ liệu, dự đoán và bảng được duyệt.
