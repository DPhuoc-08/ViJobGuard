## Phân tích lỗi của mô hình được chọn
\label{sec:error-analysis}

Mục này phân tích lỗi của mô hình được chọn ở mục \ref{sec:model-selection}, tức PhoBERT tinh chỉnh với hạt giống 42, không phải mô hình gộp ba hạt giống. Phần đếm lỗi dùng dự đoán ngoài fold (OOF) trên 8.437 tin huấn luyện, nên không dùng tập validation hay test để rút ra nhận xét. Nhãn dự đoán là nhãn có xác suất lớn nhất. Trọng tâm là hai lớp cần cảnh báo: tin WARNING và SEEDING bị đoán thành CLEAN, vì đây là lỗi làm người dùng tin nhầm tin có vấn đề là tin bình thường.

### Số lượng lỗi theo loại

Bảng \ref{tab:err-oof} là ma trận nhầm lẫn OOF của PhoBERT hạt giống 42 (số tin; hàng là nhãn thật).

| Nhãn thật | Đoán CLEAN | Đoán WARNING | Đoán SEEDING | Tổng |
|---|---|---|---|---|
| CLEAN | 2.977 | 262 | 415 | 3.654 |
| WARNING | 730 | 1.506 | 531 | 2.767 |
| SEEDING | 306 | 224 | 1.486 | 2.016 |

Bảng: Ma trận nhầm lẫn OOF của PhoBERT hạt giống 42 trên tập huấn luyện. \label{tab:err-oof}

Tin WARNING bị đoán CLEAN là 730 trên 2.767 tin WARNING (26,4%, khoảng tin cậy Wilson 95% từ 24,8% đến 28,1%). Tin SEEDING bị đoán CLEAN là 306 trên 2.016 tin SEEDING (15,2%, khoảng từ 13,7% đến 16,8%). Tính chung, 1.036 trong 4.783 tin WARNING hoặc SEEDING (21,7%) bị đoán CLEAN. Lỗi còn lại lớn nhất là WARNING bị đoán SEEDING (531 tin, 19,2% số tin WARNING) và CLEAN bị đoán SEEDING (415 tin, 11,4% số tin CLEAN). Trên validation, kết quả cùng chiều: 80 trong 307 tin WARNING (26,1%) và 41 trong 246 tin SEEDING (16,7%) bị đoán CLEAN. So với hai mô hình TF-IDF, PhoBERT bị đoán CLEAN ít hơn ở lớp SEEDING (15,2%, so với 23,0% của LR và 34,7% của SVM trên OOF), còn ở lớp WARNING thì xấp xỉ LR (26,4% so với 25,9%) và thấp hơn SVM (32,2%); đây là so sánh mô tả, không kiểm định.

### Ví dụ lỗi

Bảng \ref{tab:err-examples} nêu bốn tin bị PhoBERT đoán CLEAN: hai tin WARNING và hai tin SEEDING, lấy hai tin đầu của mỗi nhãn trong một mẫu ngẫu nhiên (hạt giống 42, mỗi cụm tin gần trùng một tin) trong số tin bị đoán sai. Bốn tin chỉ để minh họa, không đại diện cho toàn bộ lỗi. Nội dung được tóm lược, không trích tên công ty, số điện thoại, tên người hay địa chỉ.

| Nhãn gốc | Nội dung chính của tin | Điều đáng chú ý |
|---|---|---|
| WARNING | Tập đoàn tuyển nhân viên chăm sóc khách hàng và chốt đơn; mô tả, điều kiện và quyền lợi đều có; lương cứng cộng phần trăm doanh số. | Trường lương ghi hình thức khoán với khoảng từ 7 đến 50 triệu đồng; lời giải thích đi kèm nhãn trong dữ liệu ghi thông tin hợp đồng và lương không nhất quán. |
| WARNING | Tuyển nhân viên bán hàng cho một khu vực; mô tả ngắn, không yêu cầu bằng cấp hay kinh nghiệm; lương 8 đến 9 triệu đồng mỗi tháng. | Văn bản đủ đọc; lý do WARNING là chưa xác thực được công ty có đúng địa chỉ nêu hay không. |
| SEEDING | Tuyển nhân viên kinh doanh đèn LED; mô tả nhiệm vụ dài và chi tiết; lương 10 đến 20 triệu đồng. | Lời giải thích đi kèm nhãn ghi mô tả có nêu quyền lợi hấp dẫn người đọc, nhưng đoạn đó không nổi bật trong văn bản. |
| SEEDING | Tuyển nhân viên phục vụ tại một cơ sở dịch vụ; lương cơ bản 5 triệu đồng, kèm tiền boa và lời nêu thu nhập trung bình 9 đến 11 triệu đồng mỗi tháng. | Theo nhóm, lời nêu thu nhập cao hơn nhiều so với lương cơ bản; lời giải thích đi kèm nhãn không nêu lý do cụ thể. |

Bảng: Bốn tin WARNING hoặc SEEDING bị PhoBERT đoán CLEAN (nội dung tóm lược). \label{tab:err-examples}

Ở cả bốn tin, văn bản đều đọc như một tin tuyển dụng bình thường; dấu hiệu khiến tin bị gán nhãn nằm ở mức lương không nhất quán, ở việc không xác thực được công ty, hoặc ở một lời hứa thu nhập. Nhóm chưa đếm các dấu hiệu này trên toàn bộ tập huấn luyện nên chưa kết luận chúng là nguyên nhân chung.

### Nguyên nhân được kiểm bằng số: tin thiếu trường

WARNING được định nghĩa là tin thiếu, mơ hồ, mâu thuẫn hoặc không xác minh được thông tin, và số trường trống là một dấu hiệu đếm được. Nhóm đếm số trường trống trong 19 trường đầu vào của từng tin và so tỉ lệ bị đoán CLEAN giữa các nhóm. Phép đếm này là phân tích thêm, không đăng ký trước, do người viết chọn sau khi đã thấy Bảng \ref{tab:err-oof}.

| Số trường trống | Số tin WARNING | Bị đoán CLEAN | Tỉ lệ [KTC Wilson 95%] |
|---|---|---|---|
| 0 | 251 | 74 | 29,5% [24,2%; 35,4%] |
| 1 đến 2 | 674 | 259 | 38,4% [34,8%; 42,2%] |
| 3 đến 5 | 725 | 294 | 40,6% [37,0%; 44,2%] |
| 6 trở lên | 1.117 | 103 | 9,2% [7,7%; 11,1%] |

Bảng: Tin WARNING bị PhoBERT đoán CLEAN theo số trường trống (OOF). \label{tab:err-missing}

Tin WARNING có từ 6 trường trống trở lên hiếm khi bị đoán CLEAN (9,2%), trong khi nhóm có từ 1 đến 5 trường trống bị đoán CLEAN ở mức 38,4% đến 40,6%. Số trường trống trung bình của tin WARNING bị đoán CLEAN là 3,21, gần với tin CLEAN (2,98) và thấp hơn nhiều so với tin WARNING được đoán đúng (5,97). Phép đếm này phù hợp với cách giải thích sau: tin WARNING mà thiếu nhiều trường thì mô hình nhận ra được, còn tin WARNING có đủ phần lớn các trường nhưng bị gán nhãn vì lý do khác (mâu thuẫn, không xác thực được) thì trông giống tin CLEAN. Đây là mối liên hệ trong dữ liệu, chưa phải thí nghiệm nhân quả. Ở tin SEEDING, tỉ lệ bị đoán CLEAN không đổi theo số trường trống một cách rõ ràng (từ 11,6% đến 20,8%), nên số trường trống không giải thích lỗi của lớp này.

### Nhóm tin thuộc cặp gần trùng khác nhãn

Một nguồn lỗi khác có thể là nhãn nhiễu: 719 tin huấn luyện thuộc ít nhất một cặp gần trùng (độ tương đồng từ 0,7) mang hai nhãn khác nhau. Trong số tin WARNING và SEEDING, nhóm này gồm 514 tin. Tỉ lệ bị PhoBERT đoán CLEAN ở nhóm này là 18,7%, so với 22,0% ở phần còn lại (4.269 tin). Hiệu số −0,0334 có khoảng tin cậy 95% theo cụm là [−0,0922; +0,0443], chứa 0, nên chưa có bằng chứng rằng nhóm có nhãn xung đột bị đoán CLEAN nhiều hơn hay ít hơn. Nhóm này được định nghĩa từ các cặp gần trùng mang hai nhãn khác nhau: mô hình thấy hai văn bản gần như giống nhau nhưng nhãn gốc khác nhau, nên chênh lệch phần nào có sẵn từ cách định nghĩa nhóm.

### Hạn chế

Việc gán mã nguyên nhân bằng tay cho một mẫu 50 tin chưa được làm: nhóm không dùng mã do AI gán thay cho người đọc, nên mục này chỉ gồm các phép đếm. Số trường trống là một thước đo thô; một trường được coi là trống khi chỉ có khoảng trắng hoặc không có giá trị. Bốn tin ví dụ được chọn ngẫu nhiên rồi tóm lược. Bốn bản tóm lược đã được đối chiếu với tin gốc. Mọi số trong mục đều trên tập huấn luyện (OOF) trừ khi nói rõ là validation.
