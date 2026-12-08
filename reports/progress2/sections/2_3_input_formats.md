## Ba dạng đầu vào và văn bản tự do
\label{sec:input-def}

Dữ liệu ViReCAX có cấu trúc theo trường: mỗi tin có đủ 19 trường, kể cả những trường để trống. Người dùng ứng dụng thì thường chỉ có ảnh chụp một trang tuyển dụng hoặc một bài đăng trên mạng xã hội. Để đo khoảng cách này, cùng một tin được ghép theo ba dạng (Bảng \ref{tab:input-def}). Cả ba dạng dùng cùng một hàm ghép và cùng bước chuẩn hóa ở mục \ref{sec:preprocessing}.

| Dạng | Cách ghép | Mô phỏng | Dùng ở đâu |
|---|---|---|---|
| Có cấu trúc | Đủ 19 trường, có tên trường, trường trống ghi "(trống)" | Tin có đủ trường như trên trang rao vặt gốc | Huấn luyện, cross-validation, validation, test; mọi so sánh chính |
| Trang tuyển dụng | Chỉ các trường có giá trị, có tên trường | Ảnh chụp một trang tuyển dụng | Dự đoán ngoài fold và test |
| Bài đăng | Chỉ tiêu đề và mô tả, không có tên trường | Bài đăng trên mạng xã hội | Dự đoán ngoài fold và test |

Bảng: Ba dạng đầu vào của cùng một tin. \label{tab:input-def}

Mô hình chỉ được huấn luyện trên dạng có cấu trúc. Hai dạng phụ dùng để kiểm tra độ bền trên dữ liệu có nhãn, không phải hiệu năng trên tin người dùng thật; chúng không được đo trên validation, nên không ảnh hưởng luật chạy validation một lần. Kết quả ở mục \ref{sec:input-formats}.

Văn bản tự do, gồm văn bản người dùng dán vào ứng dụng, đầu ra OCR và bản chép của ảnh thật, không có trường. Văn bản này đi qua bước làm sạch và chuẩn hóa như trên, nhưng không được ghép theo trường và không được điền "(trống)" cho các trường không có. Lý do: trong một thử nghiệm trước của nhóm, việc đặt cả tin vào trường mô tả rồi ghi "(trống)" cho các trường còn lại làm TF-IDF + hồi quy logistic đoán WARNING cho phần lớn số tin.
