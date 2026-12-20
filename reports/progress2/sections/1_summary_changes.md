## Bài toán
\label{sec:intro}

Tin tuyển dụng trên các trang rao vặt và mạng xã hội có thể thiếu thông tin, mâu thuẫn, hoặc phóng đại quyền lợi để thu hút người tìm việc. Đồ án xây dựng ViJobGuard, một hệ thống phân loại tin tuyển dụng tiếng Việt thành ba mức CLEAN, WARNING và SEEDING theo định nghĩa của bộ dữ liệu ViReCAX \cite{nguyen2026virecax}. Đầu vào là văn bản của tin hoặc ảnh chụp màn hình; với ảnh, văn bản được trích bằng OCR rồi đi qua cùng đường phân loại. Về mặt học máy, đây là bài toán phân loại văn bản ba lớp có giám sát với nhãn không cân bằng. Độ đo chính là Macro F1, để hai lớp cần cảnh báo có trọng số ngang lớp CLEAN (mục \ref{sec:metrics-theory}). Khi mô hình chưa đủ chắc chắn, hệ thống khuyến nghị người dùng rà soát thủ công thay vì chỉ đưa ra một nhãn.

Báo cáo trả lời ba câu hỏi nghiên cứu đã nêu trong đề cương:

1. PhoBERT tinh chỉnh có cho Macro F1 cao hơn TF-IDF kết hợp hồi quy logistic không.
2. Các đặc trưng rủi ro có cấu trúc (thiếu trường, lương, từ khóa, chữ bị che giấu) có bổ sung giá trị cho PhoBERT không.
3. OCR ảnh hưởng thế nào đến kết quả phân loại, và độ tin cậy OCR có giúp nhận ra các trường hợp cần rà soát thủ công không.

Ngoài ba câu hỏi này, báo cáo phân tích thêm hiệu chuẩn xác suất và ngưỡng rà soát, độ tin cậy của nhãn, và độ bền của mô hình khi dạng đầu vào thay đổi.

## Tóm tắt Báo cáo tiến độ 1 và các thay đổi
\label{sec:bc1-summary}

### Kết quả chính của Báo cáo tiến độ 1

Báo cáo tiến độ 1 xây dựng bộ dữ liệu ViReCAX phiên bản v2 gồm 11.425 tin, chia thành 8.437 tin huấn luyện, 1.000 tin validation và 1.988 tin test, rồi phân tích khám phá trên tập huấn luyện. Ba nhãn CLEAN, WARNING và SEEDING được dùng đúng theo định nghĩa của ViReCAX: CLEAN là tin đủ và rõ thông tin, WARNING là tin thiếu, mơ hồ, mâu thuẫn hoặc không xác minh được, SEEDING là tin có thông tin thêm thắt hoặc phóng đại để thu hút. Các nhãn này thể hiện mức độ bất thường của tin theo bộ dữ liệu, không phải kết luận pháp lý rằng một tin là lừa đảo.

Năm phát hiện của báo cáo trước định hình cách làm trong báo cáo này. Thứ nhất, bộ chia gốc có rò rỉ: tập huấn luyện chứa 7.960 cặp tin gần trùng với độ tương đồng từ 0,7 trở lên, và 17,0% tin validation cùng 17,6% tin test có một tin gần trùng trong tập huấn luyện. Bộ v2 loại các tin rò rỉ khỏi validation và test, gom tin gần trùng thành cụm và chia 5-fold theo cụm. Thứ hai, 35,1% cặp gần trùng mang nhãn khác nhau, trong khi cả 28 cặp được đọc tay đều là cùng một tin đăng lại; điều này gợi ý nhãn có nhiễu. Thứ ba, 18,2% ô của các trường đầu vào bị trống, và việc thiếu trường gắn chặt với nhãn WARNING. Thứ tư, ở giới hạn 256 token của PhoBERT, 41,8% tin huấn luyện bị cắt và 26,3% tin mất hẳn nhóm trường cuối (lương, tuổi và các trường khác). Thứ năm, tập ảnh gồm 300 ảnh chụp màn hình thật và 141 cặp ảnh dựng, với điều kiện chụp khác nhau giữa hai nguồn.

### Những gì thay đổi sau Báo cáo tiến độ 1

**Giao thức đánh giá.** Mọi cấu hình được chọn bằng 5-fold CV theo cụm trên tập huấn luyện. Tập validation chỉ chạy một lần cho mỗi cấu hình đã chọn, kèm khoảng tin cậy bootstrap 95%; đơn vị lấy mẫu lại (theo tin hay theo cụm tin gần trùng) được nêu cùng từng kết quả. Tập test được khóa trong suốt quá trình làm mô hình, không dùng để chọn bất cứ thứ gì, và chỉ chạy một lần cho các mô hình đã đóng băng (mục \ref{sec:setup}). Điểm mới so với báo cáo trước là giả thuyết, dự đoán và luật chọn của mỗi thí nghiệm được ghi vào một sổ đăng ký và commit trước khi chạy. Một số thí nghiệm lệch khỏi quy trình này, và mỗi trường hợp đều được ghi trong sổ. Với lần fine-tune PhoBERT đầu tiên trên một fold, giả thuyết đã được commit trong file cấu hình trước khi chạy, nhưng dòng trong sổ được thêm sau. Với PhoBERT trên validation, cách báo khoảng tin cậy cho ba seed được chốt sau khi đã có số validation; validation không chạy lại. Các phân tích CER theo loại ảnh và độ tin cậy OCR được đăng ký sau khi nhóm đã xem số thăm dò trên một phần nhỏ ảnh thật. Phân tích hiệu chuẩn của PhoBERT được đăng ký khi Macro F1 trên validation của mô hình này đã biết, nhưng tham số và ngưỡng của nó chỉ học trên dự đoán ngoài fold. Với so sánh TF-IDF cộng đặc trưng rủi ro, khoảng tin cậy nêu trong dự đoán đã đăng ký không được dùng, vì nhóm thống nhất báo kết quả CV bằng trung bình và độ lệch chuẩn qua fold. Một kiểm tra tự động đối chiếu thứ tự commit giữa sổ đăng ký và từng dòng kết quả. Kiểm tra này chỉ so thứ tự commit, không so được thời điểm thí nghiệm thực sự chạy.

**Mô hình.** Ngoài baseline TF-IDF + hồi quy logistic, nhóm thử thêm ba họ mô hình: TF-IDF + SVM tuyến tính, PhoBERT, và PhoBERT kết hợp với đặc trưng rủi ro. Mô hình kết hợp dùng bốn nhóm đặc trưng rủi ro và chưa có kết quả trong báo cáo này (mục \ref{sec:rq2}). Cờ thiếu trường và đặc trưng lương đến từ phát hiện thứ ba và thứ tư ở trên; từ khóa đến từ phân tích n-gram đặc trưng của từng nhãn, và đặc trưng chữ bị che giấu đến từ phân tích tín hiệu che giấu trong Báo cáo tiến độ 1.

**Dạng đầu vào.** Ứng dụng nhận văn bản tự do hoặc ảnh chụp màn hình, trong khi dữ liệu huấn luyện có cấu trúc theo trường. Vì vậy nhóm định nghĩa ba dạng đầu vào cho cùng một tin: dạng có cấu trúc dùng để huấn luyện và đánh giá chính, cùng hai dạng phụ (trang tuyển dụng và bài đăng) dùng để đo độ bền (mục \ref{sec:input-def}). Văn bản tự do, gồm văn bản người dùng dán vào, đầu ra OCR và bản chép ảnh thật, đi qua cùng bước chuẩn hóa nhưng không được ghép theo trường. Trong một thử nghiệm trước, việc đưa cả tin vào trường mô tả rồi ghi "(trống)" cho các trường còn lại làm TF-IDF + hồi quy logistic đoán WARNING cho phần lớn số tin.

**Phân tích mới.** Báo cáo này thêm ba phân tích. Phân tích hiệu chuẩn xác suất và ngưỡng rà soát theo độ chắc của mô hình thực hiện cam kết của đề cương về khuyến nghị rà soát thủ công (mục \ref{sec:calib-results}). Phân tích độ tin cậy của nhãn tiếp nối phát hiện về nhãn khác nhau giữa các tin đăng lại (mục \ref{sec:label-quality}). Phân tích độ bền theo dạng đầu vào đo khoảng cách giữa điều kiện đánh giá và điều kiện sử dụng thực tế (mục \ref{sec:input-formats}).

**Ứng dụng.** Một bản ứng dụng đầu tiên đã chạy trên internet với mô hình baseline, nhằm kiểm tra sớm đường đi từ văn bản người dùng nhập đến dự đoán. Kế hoạch cho bản cuối nằm ở mục \ref{sec:final-plan}.

Một số lỗi trình bày được phát hiện sau khi nộp báo cáo trước sẽ được sửa trong báo cáo cuối kỳ.
