## Kế hoạch giai đoạn cuối
\label{sec:final-plan}

Giai đoạn cuối có bốn phần việc: hoàn tất phép đo OCR trên ảnh dựng từ test, hoàn tất câu hỏi nghiên cứu thứ hai bằng mô hình kết hợp, hoàn thiện ứng dụng, và tổng hợp sản phẩm nộp. Tập test đã được dành cho một lần mở duy nhất với ba mô hình đóng băng ở báo cáo này (mục \ref{sec:test-results}). Giai đoạn cuối không mở test thêm lần nào; phép đo OCR trên ảnh dựng dưới đây thuộc chính lần mở này. Mô hình nào được huấn luyện hoặc chọn sau lần mở đó chỉ có số cross-validation và validation, và báo cáo cuối kỳ ghi rõ điều này.

### Ảnh hưởng của OCR lên Macro F1 trên ảnh dựng từ test

Câu hỏi nghiên cứu thứ ba còn thiếu mức thay đổi Macro F1 khi tin đi qua OCR (mục \ref{sec:rq3-protocol}). Phép đo này dùng ảnh dựng từ tin của tập test và thuộc lần mở test của ba mô hình đóng băng: nó chỉ chạy khi đã có bằng chứng mở khóa test, dùng đúng ba mô hình đó với trọng số trùng tổng kiểm đã đóng băng, và chấm theo điều kiện đã ghi vào sổ đăng ký trước khi mở test. Kết quả chỉ để báo cáo, không dùng để chọn lại mô hình, cấu hình OCR hay ngưỡng rà soát. Nếu phép đo chưa xong trước khi nộp báo cáo này, nó được hoàn tất ở giai đoạn cuối trên cùng lần mở đó.

### Mô hình kết hợp và câu hỏi nghiên cứu thứ hai

Mô hình kết hợp PhoBERT với đặc trưng rủi ro đã có mã huấn luyện nhưng chưa có kết quả (mục \ref{sec:rq2}). Ở giai đoạn cuối, nhóm chạy đúng thiết kế đã đăng ký trước: cross-validation 5 fold theo cụm với cùng các fold của PhoBERT, huấn luyện toàn tập huấn luyện với ba seed, đọc validation một lần sau khi cả ba seed đã huấn luyện xong, và ablation bỏ từng nhóm đặc trưng chỉ trên cross-validation. Kết luận đặc trưng rủi ro bổ sung giá trị chỉ được viết khi cả hai điều kiện của luật đã đăng ký cùng đạt. Mô hình kết hợp không có số test.

Biến thể bỏ cờ thiếu trường được huấn luyện riêng để đo trên ảnh thật trong câu hỏi nghiên cứu thứ ba (mục \ref{sec:rq3-protocol}), vì văn bản tự do và văn bản OCR không có cấu trúc trường. Kết quả của biến thể này được báo cùng bảng tỉ lệ đổi dự đoán của các mô hình khác. Các đặc trưng còn lại (lương, từ khóa, chữ che giấu) phải được trích bằng cùng một hàm khi huấn luyện và khi dự đoán trên văn bản tự do; nếu lúc huấn luyện chúng lấy từ trường có cấu trúc thì phân bố đặc trưng ở hai lúc sẽ lệch nhau, và đây sẽ được nêu là hạn chế của phép so sánh.

### Ứng dụng

**Hiện trạng.** Bản đầu tiên của ứng dụng gồm một REST API viết bằng FastAPI, với các đường dẫn kiểm tra trạng thái, dự đoán và trang tài liệu API, cùng một giao diện Gradio gọi vào API này. Ứng dụng dùng mô hình TF-IDF + hồi quy logistic huấn luyện trên tập huấn luyện. Trọng số được lưu ở một kho riêng tư trên Hugging Face Hub, đúng điều kiện sử dụng của ViReCAX. Ứng dụng không lưu văn bản người dùng nhập và không trả lại văn bản của bộ dữ liệu. Ứng dụng đang chạy trên gói miễn phí của Render; gói này ngủ khi không có truy cập và không đủ bộ nhớ để chạy PhoBERT cùng OCR.

**Bản cuối.** Bản cuối của ứng dụng cần các phần sau.

- **Chọn mô hình cho ứng dụng.** Ứng viên mặc định là PhoBERT seed 42, mô hình được chọn ở mục \ref{sec:model-selection}. Người dùng thường dán bài đăng hoặc chụp trang tuyển dụng, không nhập theo từng trường, nên nhóm so sánh mô hình này với một bản huấn luyện trộn nhiều dạng đầu vào. Lợi ích trên hai dạng *page* và *post* (mục \ref{sec:input-formats}) chỉ được đo bằng cross-validation trên cùng các fold, so bằng hiệu số từng fold. Nếu bản trộn được chọn, giả thuyết được ghi vào sổ đăng ký trước khi chạy, validation chạy một lần và chỉ ở dạng có cấu trúc, để kiểm bản trộn không làm kém dạng chính; dạng phụ không được đo trên validation (mục \ref{sec:input-def}). Bản trộn không có số test, và ứng dụng ghi rõ điều này. Ngoài Macro F1, lựa chọn còn phải cân nhắc độ bền với OCR, độ trễ và bộ nhớ: trên ảnh thật, PhoBERT đổi dự đoán ở 21,0% số ảnh so với 10,0% của TF-IDF + hồi quy logistic (mục \ref{sec:rq3-protocol}), và ưu thế của PhoBERT so với mô hình này chưa chắc chắn (mục \ref{sec:model-selection}).
- **Nơi chạy.** Trước khi chốt mô hình cho ứng dụng, nhóm đo bộ nhớ và thời gian xử lý trên CPU của OCR cùng từng mô hình ứng viên. Ứng viên nào không chạy được trên một nền tảng trong ngân sách triển khai đã nêu ở đề cương thì không được chọn; nền tảng được chốt theo mức đo của mô hình được chọn.
- **Đầu vào ảnh.** Người dùng tải ảnh, ứng dụng chạy OCR, người dùng sửa được văn bản OCR rồi dự đoán lại. Văn bản tự do và văn bản OCR đi qua hàm chuẩn hóa văn bản tự do, không ghép trường (mục \ref{sec:input-def}).
- **Kết quả và khuyến nghị rà soát.** Ứng dụng hiển thị xác suất của ba nhãn sau hiệu chuẩn và khuyến nghị rà soát thủ công khi độ chắc của mô hình dưới ngưỡng rà soát. Tham số nhiệt độ và ngưỡng được học lại trên dự đoán ngoài fold ở dạng có cấu trúc của đúng mô hình được triển khai (mục \ref{sec:calib-results}). Vì ngân sách rà soát 20% được đặt trên dạng có cấu trúc, nhóm đo thêm tỉ lệ chuyển rà theo cùng ngưỡng trên văn bản chép tay và văn bản OCR của 300 ảnh thật. Số này chỉ để mô tả mức rà thực tế trong ứng dụng, không dùng để chọn lại ngưỡng. Độ tin cậy OCR được hiển thị như thông tin tham khảo, không dùng làm ngưỡng chặn dự đoán, vì trên ảnh thật, khoảng tin cậy 95% của hiệu số giữa rà theo độ tin cậy OCR và rà ngẫu nhiên đều chứa 0 ở cả bốn mô hình (mục \ref{sec:rq3-protocol}).
- **Giải thích.** Mỗi dấu hiệu rủi ro tìm thấy trong tin được hiển thị kèm câu trích từ chính văn bản người dùng nhập và một khuyến nghị xác minh có nguồn. Đây là gợi ý để người dùng tự kiểm tra, không thay cho kết luận của mô hình.
- **Triển khai và kiểm thử.** Trọng số được triển khai phải trùng tổng kiểm SHA-256 đã ghi trong danh sách đóng băng: bản đóng băng trước khi mở test, hoặc bản trộn đã đăng ký và đóng băng sau khi được chọn; đường dẫn kiểm tra trạng thái trả về mã và tổng kiểm của mô hình. Bộ ca biên cho văn bản và ảnh do nhóm tự viết, không lấy tin của ViReCAX. Ứng dụng được coi là xong khi mọi ca kiểm thử đạt trên địa chỉ công khai, kèm số đo độ trễ và bộ nhớ. Nhóm quay một video demo ngắn để dùng nếu dịch vụ đám mây gặp lỗi lúc bảo vệ.

Giao diện nhắc người dùng dán đủ tin (lương, công ty, liên hệ) khi có thể, vì ở mục \ref{sec:input-formats}, Macro F1 giảm khi tin chỉ còn dạng bài đăng.

### Sản phẩm nộp cuối kỳ

Báo cáo cuối kỳ gộp Báo cáo tiến độ 1 đã sửa, báo cáo này và phần ứng dụng, trình bày theo bảy bước của đề bài môn học. Số liệu và định nghĩa được thống nhất giữa các mục trước khi ghép. Nhóm nộp kèm mã nguồn dạng ZIP có hướng dẫn tái lập từ dữ liệu thô đến từng số chính, mô hình đã lưu theo cách không phân phối lại dữ liệu ViReCAX, slide trình bày và tài liệu chuẩn bị vấn đáp của từng thành viên. Bảng \ref{tab:final-plan} tóm tắt người phụ trách.

Bảng: Phân công giai đoạn cuối \label{tab:final-plan}

| Việc | Phụ trách (dự phòng) |
|---|---|
| Phép đo OCR trên ảnh dựng từ test | Đạt (Phước) |
| Ứng dụng bản cuối: chọn mô hình, nơi chạy, luồng ảnh, khuyến nghị rà soát | Phước (Đạt) |
| Lớp giải thích của ứng dụng | Phúc (Phước) |
| OCR trong ứng dụng | Đạt (Phước) |
| Bộ ca biên, độ trễ và bộ nhớ | Hiệp (Khang) |
| Triển khai bản cuối với trọng số đã ghi tổng kiểm | Khang (Phước) |
| Video demo dự phòng | Đạt (Khang) |
| Báo cáo cuối kỳ: dàn ý, sửa BC1 và BC2, mục ứng dụng, ghép và kiểm tra | Phước (Hiệp) |
| Mã nguồn ZIP, hướng dẫn tái lập, cách nộp mô hình | Hiệp (Khang) |
| Slide bảo vệ | Khang (Phúc) |
| Chuẩn bị vấn đáp | Mỗi thành viên; Đạt điều phối câu hỏi chung |

Nếu còn thời gian sau các việc trên, nhóm thử hai hướng mới so với ViReCAX: kiểm thử hành vi của mô hình theo kiểu CheckList \cite{ribeiro2020checklist} trên tin của tập huấn luyện hoặc validation, và chức năng báo một tin giống bao nhiêu tin đã biết trong tập huấn luyện. Chức năng thứ hai chỉ trả số đếm, không trả văn bản và không kế thừa nhãn của tin ViReCAX.
