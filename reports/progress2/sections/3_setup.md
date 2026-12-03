## Thiết lập thực nghiệm
\label{sec:setup}

Mục này mô tả dữ liệu, giao thức đánh giá và cách làm chung của mọi thí nghiệm trong báo cáo. Cấu hình riêng của từng mô hình nằm ở mục \ref{sec:classic-method} (TF-IDF với hồi quy logistic và SVM) và mục \ref{sec:phobert-method} (PhoBERT).

### Dữ liệu

Mọi thí nghiệm dùng bộ dữ liệu ViReCAX phiên bản v2 của Báo cáo tiến độ 1 (mục \ref{sec:bc1-summary}), gồm 11.425 tin tuyển dụng, chia thành 8.437 tin huấn luyện, 1.000 tin validation và 1.988 tin test. Nhãn là ba lớp CLEAN, WARNING, SEEDING của bộ dữ liệu gốc \cite{nguyen2026virecax}. Các tin gần trùng được gom thành cụm; cột fold cố định từ trước chia tập huấn luyện thành năm fold sao cho mỗi cụm nằm trọn trong một fold.

Văn bản đầu vào của mô hình là văn bản đã chuẩn hóa từ 19 trường của tin theo thứ tự cố định. Văn bản tự do (người dùng dán vào ứng dụng, đầu ra OCR, bản chép của ảnh thật) đi qua cùng bước chuẩn hóa nhưng không được ghép theo trường và không được điền "(trống)" cho các trường không có (mục \ref{sec:input-formats}).

### Giao thức đánh giá

Giao thức được chốt trước khi chạy và áp dụng cho mọi mô hình:

1. Mọi thống kê học từ dữ liệu (từ vựng và idf của TF-IDF, hiệu chuẩn, trung vị, ngưỡng) chỉ học từ tập huấn luyện, và học lại bên trong từng fold khi cross-validation.
2. Cấu hình được chọn bằng 5-fold cross-validation theo cột fold có sẵn, không chia lại. Điểm cross-validation báo bằng trung bình và độ lệch chuẩn qua năm fold, không kèm khoảng tin cậy.
3. Tập validation chỉ chạy một lần cho mỗi cấu hình đã chọn. Macro F1 trên validation kèm khoảng tin cậy 95% bằng bootstrap 1.000 lần theo tin (hạt giống 42). So sánh hai mô hình dùng paired bootstrap trên cùng các tin; khoảng tin cậy của hiệu số chứa 0 thì kết luận là chưa có bằng chứng khác biệt.
4. Tập test được khóa và không dùng để chọn bất cứ thứ gì. Báo cáo này không có kết quả test; test chỉ được mở một lần sau khi nộp báo cáo.
5. Giả thuyết, dự đoán và luật chọn của mỗi thí nghiệm được ghi vào sổ đăng ký trước khi chạy. Mọi so sánh đã chạy đều được báo, kể cả so sánh không ủng hộ giả thuyết.

Độ đo chính là Macro F1 (định nghĩa ở mục \ref{sec:metrics-theory}); accuracy và precision, recall, F1 từng lớp báo kèm.

### Phần cứng và hạt giống

TF-IDF với hồi quy logistic và SVM chạy trên CPU, hạt giống 42. PhoBERT chạy trên một GPU NVIDIA T4 của Kaggle; cross-validation dùng hạt giống 42, mô hình cuối chạy với ba hạt giống 42, 43 và 44. Chi tiết tham số và thời gian ở mục \ref{sec:classic-method} và \ref{sec:phobert-method}.

### Sử dụng công cụ AI

Nhóm dùng công cụ AI hỗ trợ viết mã và văn bản, và không dùng AI để tạo đáp án chuẩn, trừ một trường hợp nêu ở cuối đoạn này.

**Dùng vào việc gì.** Các thành viên dùng Claude (qua Claude Code); một thành viên còn dùng thêm Antigravity (Gemini hoặc Claude) cho phần ảnh dựng và OCR. Các việc gồm soạn nháp mã nguồn và bộ kiểm thử (mô hình, đánh giá, đặc trưng rủi ro, phân tích lỗi, hiệu chuẩn, phân tích chất lượng nhãn, ứng dụng, công cụ đo OCR), soạn nháp các mục của báo cáo và ghi chú vấn đáp, soạn nhận xét review pull request, và chấm thử báo cáo theo danh sách tiêu chí trong thư mục `qa/`.

**Phần của người.** Người phụ trách đọc lại mọi thay đổi trước khi mở pull request, chạy kiểm thử và kiểm tra cơ học của thư mục `qa/`, và đối chiếu mọi số trong báo cáo với tệp đầu ra và `facts.yaml`. Mọi pull request qua review chéo của thành viên khác.

**Đáp án do người làm.** Nhãn ba lớp lấy từ bộ dữ liệu gốc, không do nhóm hay AI gán. Mẫu 50 tin đọc tay của phân tích chất lượng nhãn do một thành viên tự gán mù, không dùng AI. Ở phân tích lỗi (mục \ref{sec:error-analysis}), mã nguyên nhân do Claude soạn nháp cho mẫu đọc tay đã bị bỏ và không được dùng; mục đó chỉ gồm các phép đếm. Mẫu 20 tin dùng để kiểm tra bộ phát hiện chữ che giấu do người tự đọc và xác nhận.

**Bản chép ảnh thật.** Bản chép chuẩn của 300 ảnh thật được làm theo quy trình có AI hỗ trợ: ảnh đầu tiên do người gõ tay hoàn toàn; 29 ảnh tiếp theo có bản nháp (9 ảnh lấy từ chính hệ OCR đang đánh giá, 20 ảnh do trợ lý AI soạn), và cả 30 bản đầu được người đối chiếu từng dòng với ảnh gốc (xem mục \ref{sec:rq3-protocol}); 270 ảnh mở rộng đều có trợ lý AI tạo bản nháp ứng viên, nhưng người rà làm theo ba cách khác nhau. Ảnh 031 đến 120: một thành viên đối chiếu từng dòng với ảnh gốc, giữ nguyên 89 trong 90 bản và sửa một bản. Ảnh 121 đến 210: một thành viên tự xác nhận các chỗ sửa theo gợi ý đọc ảnh của trợ lý AI (16 trong 90 tệp có sửa so với bản nháp). Phần ảnh cuối, đến ảnh 300: một thành viên rà tay trước, sau đó dùng trợ lý AI đối chiếu từng dòng để đề xuất sửa và tự duyệt 62 dòng sửa trên 33 trong 90 tệp. Trong khối 270 ảnh mở rộng, chỉ phần 031 đến 120 là rà từng dòng, nên chỉ phần này được coi là bản chép do người làm; hai phần còn lại được ghi là bản chép có AI hỗ trợ, và chưa có đối chiếu độc lập cho hai phần đó.

**Ngoại lệ.** Kiểm định bộ trích đặc trưng rủi ro (mục \ref{sec:risk-features}) dùng nhãn tham chiếu do Claude gán mù hai lượt độc lập vì nhóm chưa có nhãn do người gán. Vì vậy số đo độ chính xác của bộ trích đặc trưng chỉ cho biết mức khớp với nhãn do Claude gán, không phải với nhãn của người; hạn chế này được nhắc lại ở mục \ref{sec:risk-features}.
