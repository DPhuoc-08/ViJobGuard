## Phụ lục: khai báo sử dụng công cụ AI
\label{sec:ai-use}

Nhóm dùng công cụ AI hỗ trợ viết mã và văn bản, và không dùng AI để tạo đáp án chuẩn, trừ một trường hợp nêu ở cuối đoạn này.

**Dùng vào việc gì.** Các thành viên dùng Claude (qua Claude Code); một thành viên còn dùng thêm Antigravity (Gemini hoặc Claude) cho phần ảnh dựng và OCR. Các việc gồm soạn nháp mã nguồn và bộ kiểm thử (mô hình, đánh giá, đặc trưng rủi ro, phân tích lỗi, hiệu chuẩn, phân tích chất lượng nhãn, ứng dụng, công cụ đo OCR), soạn nháp các mục của báo cáo và ghi chú vấn đáp, soạn nhận xét review pull request, và chấm thử báo cáo theo danh sách tiêu chí trong thư mục `qa/`.

**Phần của người.** Người phụ trách đọc lại mọi thay đổi trước khi mở pull request, chạy kiểm thử và kiểm tra cơ học của thư mục `qa/`, và đối chiếu mọi số trong báo cáo với tệp đầu ra và `facts.yaml`. Mọi pull request qua review chéo của thành viên khác.

**Đáp án do người làm.** Nhãn ba lớp lấy từ bộ dữ liệu gốc, không do nhóm hay AI gán. Mẫu 50 tin đọc tay của phân tích chất lượng nhãn do một thành viên tự gán mù, không dùng AI. Ở phân tích lỗi (mục \ref{sec:error-analysis}), mã nguyên nhân do Claude soạn nháp cho mẫu đọc tay đã bị bỏ và không được dùng; mục đó chỉ gồm các phép đếm. Mẫu 20 tin dùng để kiểm tra bộ phát hiện chữ che giấu do người tự đọc và xác nhận.

**Bản chép ảnh thật.** Bản chép chuẩn của 300 ảnh thật được làm theo quy trình có AI hỗ trợ: ảnh đầu tiên do người gõ tay hoàn toàn; 29 ảnh tiếp theo có bản nháp (9 ảnh lấy từ chính hệ OCR đang đánh giá, 20 ảnh do trợ lý AI soạn), và cả 30 bản đầu được người đối chiếu từng dòng với ảnh gốc (xem mục \ref{sec:rq3-protocol}); 270 ảnh mở rộng đều có trợ lý AI tạo bản nháp ứng viên, nhưng người rà làm theo ba cách khác nhau. Ảnh 031 đến 120: một thành viên đối chiếu từng dòng với ảnh gốc, giữ nguyên 89 trong 90 bản và sửa một bản. Ảnh 121 đến 210: một thành viên tự xác nhận các chỗ sửa theo gợi ý đọc ảnh của trợ lý AI (16 trong 90 tệp có sửa so với bản nháp). Phần ảnh cuối, đến ảnh 300: một thành viên rà tay trước, sau đó dùng trợ lý AI đối chiếu từng dòng để đề xuất sửa và tự duyệt 62 dòng sửa trên 33 trong 90 tệp. Trong khối 270 ảnh mở rộng, chỉ phần 031 đến 120 là rà từng dòng, nên chỉ phần này được coi là bản chép do người làm; hai phần còn lại được ghi là bản chép có AI hỗ trợ, và chưa có đối chiếu độc lập cho hai phần đó.

**Ngoại lệ.** Kiểm định bộ trích đặc trưng rủi ro (mục \ref{sec:risk-features}) dùng nhãn tham chiếu do Claude gán mù hai lượt độc lập vì nhóm chưa có nhãn do người gán. Vì vậy số đo độ chính xác của bộ trích đặc trưng chỉ cho biết mức khớp với nhãn do Claude gán, không phải với nhãn của người; hạn chế này được nhắc lại ở mục \ref{sec:risk-features}.
