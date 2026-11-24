## Độ bền theo dạng đầu vào
\label{sec:input-formats}

Dữ liệu ViReCAX có cấu trúc: mỗi tin có đủ các trường, kể cả những trường để trống. Người dùng ứng dụng thì thường chỉ có ảnh chụp một trang tuyển dụng hoặc một bài đăng trên mạng xã hội. Để ước lượng mô hình giảm bao nhiêu khi đầu vào ít thông tin hơn, cùng một tin được ghép theo ba dạng: dạng có cấu trúc dùng để huấn luyện (mọi trường, có tên trường, trường trống ghi "(trống)"); dạng trang tuyển dụng (chỉ các trường có giá trị, vẫn có tên trường); và dạng bài đăng (chỉ tiêu đề và mô tả, không có tên trường). Cả ba dạng dùng cùng một hàm ghép văn bản và cùng bước chuẩn hóa.

Mô hình của mỗi fold được huấn luyện trên dạng có cấu trúc, rồi dự đoán fold giữ lại ở cả ba dạng. Hiệu số giữa dạng phụ và dạng có cấu trúc được tính trong từng fold, sau đó lấy trung bình và độ lệch chuẩn qua 5 fold. Theo giao thức, dạng phụ không được đo trên validation. Mục này không báo khoảng tin cậy bootstrap theo tin, vì tập huấn luyện có các cụm tin gần trùng. Số ở đây là trung bình theo fold, nên có thể lệch chút ít ở chữ số thứ tư so với số tính gộp trên toàn bộ dự đoán ngoài fold ở mục \ref{sec:calib-results}.

| Mô hình | Có cấu trúc | Trang tuyển dụng | Hiệu số | Bài đăng | Hiệu số |
|---|---|---|---|---|---|
| TF-IDF + LR | 0,6336 ± 0,0157 | 0,6152 ± 0,0160 | −0,0184 ± 0,0049 | 0,5665 ± 0,0137 | −0,0670 ± 0,0112 |
| PhoBERT | 0,6921 ± 0,0159 | 0,6533 ± 0,0224 | −0,0388 ± 0,0124 | 0,6130 ± 0,0116 | −0,0790 ± 0,0066 |

Bảng: Macro F1 CV (trung bình ± độ lệch chuẩn qua 5 fold) theo dạng đầu vào. Hiệu số là dạng phụ trừ dạng có cấu trúc, tính trong từng fold. Ở cả hai mô hình và cả hai dạng phụ, Macro F1 giảm ở 5/5 fold. \label{tab:formats}

Bảng \ref{tab:formats} cho thấy Macro F1 giảm ở mọi fold khi bỏ bớt thông tin. Mức giảm nhỏ khi chỉ bỏ các dòng "(trống)" (dạng trang tuyển dụng) và lớn hơn khi chỉ còn tiêu đề và mô tả (dạng bài đăng). Như vậy, một phần thông tin mà mô hình dùng nằm ở việc trường nào bị bỏ trống và ở các trường ngoài mô tả, như lương, liên hệ và yêu cầu. Đây cũng là loại tín hiệu mà nhóm đặc trưng thiếu trường được thiết kế để nắm bắt.

Ở cả ba dạng, Macro F1 CV trung bình của PhoBERT lớn hơn của TF-IDF + LR (phép so sánh có kiểm định giữa hai mô hình nằm ở mục so sánh mô hình), nhưng mức giảm của PhoBERT khi chuyển dạng lớn hơn: −0,0388 so với −0,0184 ở dạng trang tuyển dụng, và −0,0790 so với −0,0670 ở dạng bài đăng. Nhóm chưa kiểm định có cặp hiệu số giữa hai mức giảm này, nên chỉ ghi nhận đây là xu hướng. Một cách giải thích có thể là PhoBERT dựa nhiều hơn vào khuôn có cấu trúc của dữ liệu huấn luyện, nhưng nhóm chưa kiểm tra giải thích này.

Kết quả này nối với mục \ref{sec:calib-results}: khi đầu vào là bài đăng, tỉ lệ tin được chuyển sang rà soát tăng từ khoảng 20% lên khoảng 34%. Cơ chế rà soát vì vậy bù một phần cho mức giảm Macro F1, bằng cách để người dùng tự kiểm tra nhiều tin hơn. Ứng dụng nên khuyến khích người dùng nhập đủ các trường khi có thể. Với văn bản tự do (dán trực tiếp hoặc lấy từ OCR), ứng dụng không ghép theo dạng có cấu trúc, vì việc ghi "(trống)" cho mọi trường ngoài mô tả làm mô hình gần như chỉ đoán WARNING. Ảnh hưởng của OCR lên các dạng này được đánh giá riêng ở mục \ref{sec:rq3-protocol}.
