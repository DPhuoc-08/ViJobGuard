## Kế hoạch giai đoạn cuối
\label{sec:final-plan}

Giai đoạn cuối có ba phần việc: đánh giá trên tập test, hoàn thiện ứng dụng, và tổng hợp sản phẩm nộp.

### Đánh giá trên tập test

Sau khi nộp báo cáo này, nhóm đóng băng các mô hình trong bảng so sánh chính, kể cả mô hình được chọn ở mục 7. Với PhoBERT, mô hình được đóng băng là lần chạy seed 42 huấn luyện trên toàn bộ tập huấn luyện, vì tham số nhiệt độ và ngưỡng rà soát ở mục \ref{sec:calib-results} được học trên dự đoán ngoài fold của chính cấu hình này; ensemble ba seed chỉ dùng để báo số trên validation cho câu hỏi nghiên cứu thứ nhất. Mỗi mô hình đóng băng đi kèm tham số nhiệt độ và ngưỡng rà soát học trên dự đoán ngoài fold của đúng mô hình đó, trước khi mở test. Sau đó tập test được mở một lần cho các mô hình đã đóng băng. Trên tập test, nhóm báo Macro F1 và khoảng tin cậy của các mô hình, Macro F1 ở ba dạng đầu vào, và ảnh hưởng của OCR trên các ảnh dựng từ tin test. Không có lựa chọn nào được thực hiện trên tập test; mốc so sánh của mỗi mô hình là số validation của chính mô hình đã đóng băng (với PhoBERT là seed 42, không phải ensemble); nếu kết quả trên test khác validation, báo cáo cuối kỳ sẽ nêu khác biệt đó thay vì chọn lại. Mọi thay đổi làm sau khi mở test sẽ được báo riêng như phân tích sau, không thay cho kết quả đã đóng băng.

### Ứng dụng

**Hiện trạng.** Bản đầu tiên của ứng dụng gồm một REST API viết bằng FastAPI, với các đường dẫn kiểm tra trạng thái, dự đoán và trang tài liệu API, cùng một giao diện Gradio gọi vào API này. Ứng dụng dùng mô hình baseline TF-IDF + hồi quy logistic huấn luyện trên tập huấn luyện. Trọng số được lưu ở một kho riêng tư trên Hugging Face Hub, đúng điều kiện sử dụng của ViReCAX. Ứng dụng không lưu văn bản người dùng nhập và không trả lại văn bản của bộ dữ liệu. Một bộ ca kiểm thử do nhóm tự viết được chạy tự động trên địa chỉ công khai. Ứng dụng đang chạy trên gói miễn phí của Render. Gói này có hai giới hạn: ứng dụng ngủ khi không có truy cập, nên yêu cầu đầu tiên sau đó mất gần một phút; và bộ nhớ không đủ để chạy PhoBERT cùng OCR.

**Bản cuối.** Bản cuối của ứng dụng cần các phần sau.

- Chọn mô hình cho ứng dụng: so sánh bằng CV trên hai dạng phụ giữa mô hình được chọn ở mục 7 và một bản huấn luyện trộn nhiều dạng đầu vào. Nếu bản trộn được chọn, giả thuyết được ghi vào sổ đăng ký trước khi chạy, validation chạy một lần, và báo cáo cuối kỳ nêu rõ. Việc chọn này cần xong trước khi mở test để mô hình của ứng dụng nằm trong danh sách đóng băng; nếu không kịp, báo cáo cuối kỳ ghi rõ mô hình của ứng dụng không có số trên test. Vì phép chọn dùng dự đoán ngoài fold ở hai dạng phụ, số độ bền của mô hình được chọn trên chính các dự đoán đó không còn là ước lượng không thiên lệch. Nếu mô hình được chọn là mô hình kết hợp, ứng dụng dùng biến thể bỏ cờ thiếu trường, vì văn bản tự do không có trường.
- Đầu vào ảnh: người dùng tải ảnh, ứng dụng chạy OCR, người dùng sửa được văn bản OCR rồi dự đoán lại.
- Kết quả: hiển thị xác suất của ba nhãn sau hiệu chuẩn. Tham số nhiệt độ và ngưỡng rà soát phải được học lại cho đúng mô hình được triển khai (mục \ref{sec:calib-results}).
- Khuyến nghị rà soát thủ công: khi độ tin cậy OCR dưới ngưỡng chọn ở phần đánh giá OCR (mục \ref{sec:rq3-protocol}), hoặc khi độ chắc của mô hình dưới ngưỡng rà soát. Hai ngưỡng được chọn riêng, nên tỉ lệ chuyển rà của luật kết hợp sẽ cao hơn từng ngưỡng riêng lẻ; tỉ lệ này sẽ được đo trên nửa ảnh thật dùng để đánh giá ngưỡng OCR, không dùng nửa đã chọn ngưỡng và không dùng ảnh dựng từ test, trước khi triển khai.
- Giải thích: hiển thị các tín hiệu rủi ro tìm thấy trong tin (Phúc và Phước).
- Kiểm thử: bộ ca biên và đo độ trễ (Hiệp). Ứng dụng được coi là xong khi mọi ca kiểm thử đạt trên địa chỉ công khai.
- Nơi chạy: tùy mô hình được chọn ở mục 7. Gói hiện tại chạy được TF-IDF + hồi quy logistic nhưng không đủ cho PhoBERT cùng OCR. Bản cuối có thêm OCR, nên nhóm đo bộ nhớ cần cho OCR cùng mô hình được chọn, rồi chọn nền tảng phù hợp trong ngân sách triển khai đã nêu ở đề cương. Nhóm chuẩn bị video demo dự phòng nếu dịch vụ đám mây gặp lỗi lúc bảo vệ.

Giao diện sẽ nhắc người dùng dán đủ tin (lương, công ty, liên hệ) khi có thể. Kết quả ở mục \ref{sec:input-formats} cho thấy trên dạng bài đăng mô phỏng, Macro F1 giảm và tỉ lệ tin cần rà soát tăng; tỉ lệ thực tế trên văn bản người dùng nhập sẽ được đo trên văn bản tự do và ảnh OCR.

### Sản phẩm nộp cuối kỳ

Báo cáo cuối kỳ gộp Báo cáo tiến độ 1 đã sửa, báo cáo này và phần ứng dụng. Nhóm nộp kèm mã nguồn dạng ZIP có hướng dẫn tái lập, slide trình bày, và tài liệu chuẩn bị vấn đáp của từng thành viên. Nếu còn thời gian sau các việc trên, nhóm thử hai hướng mới so với ViReCAX: kiểm thử hành vi của mô hình theo kiểu CheckList \cite{ribeiro2020checklist}, và chức năng báo một tin giống bao nhiêu tin đã biết trong dữ liệu (chỉ trả số đếm, không trả văn bản của ViReCAX).
