## Mô hình PhoBERT tinh chỉnh
\label{sec:phobert-method}

PhoBERT được chọn làm mô hình ngữ cảnh để đối chiếu với mô hình cơ sở TF-IDF kết hợp hồi quy logistic. Lý do chọn: đây là mô hình đơn ngữ được tiền huấn luyện cho tiếng Việt \cite{nguyen2020phobert}, cỡ bản base đủ nhỏ để huấn luyện nhiều lần trên một GPU miễn phí, và bài báo ViReCAX cũng dùng đúng bản này \cite{nguyen2026virecax}. Cơ sở lý thuyết đã trình bày ở mục \ref{sec:phobert-theory}.

### Từ một tin đến đầu vào của mô hình

Mỗi tin đi qua bốn bước, giống nhau khi huấn luyện và khi đánh giá.

1. **Dựng văn bản.** 19 trường của tin được ghép theo thứ tự cố định gồm bốn nhóm: (i) tiêu đề, ngành nghề; (ii) mô tả, kinh nghiệm, học vấn, chứng chỉ, quyền lợi; (iii) tên công ty, địa điểm, số điện thoại, tên người liên hệ; (iv) số lượng tuyển, loại hợp đồng, loại lương, lương tối thiểu, lương tối đa, giới tính, tuổi tối thiểu, tuổi tối đa. Mỗi trường có tên trường đứng trước, các trường cách nhau bằng `</s>`, trường thiếu được ghi "(trống)". Các cột nhãn không bao giờ được đưa vào văn bản.
2. **Chuẩn hóa.** Các trường đã qua làm sạch nền từ trước (bỏ thẻ HTML, chuẩn hóa Unicode NFC). Chuỗi ghép được bỏ biểu tượng cảm xúc, chuyển chữ thường và gộp khoảng trắng, theo cách tiền xử lý của bài báo ViReCAX \cite{nguyen2026virecax}. Số điện thoại và tên người liên hệ đã được tác giả dữ liệu che sẵn.
3. **Tách từ.** VnCoreNLP \cite{vu2018vncorenlp} tách từ cho toàn bộ văn bản. Dấu phân cách `</s>` được thay tạm bằng một ký hiệu khác trước khi tách rồi khôi phục, vì bộ tách từ làm hỏng chuỗi này. Kết quả được lưu theo nội dung văn bản để các lần chạy sau dùng lại và cho cùng đầu vào.
4. **Mã hóa và cắt.** Bộ mã hóa của PhoBERT chia từ thành đơn vị con và cắt ở 256 token: giữ phần đầu, bỏ phần cuối. Trong mỗi lô, các chuỗi được đệm đến chiều dài của chuỗi dài nhất trong lô.

Văn bản tự do (người dùng dán vào ứng dụng, văn bản đọc từ ảnh) không đi qua bước dựng văn bản: theo quy ước chung, loại đầu vào này chỉ được chuẩn hóa rồi tách từ, không được gán tên trường và không được điền "(trống)" cho các trường không có.

**Ảnh hưởng của giới hạn 256 token.** Trên tập huấn luyện, 41,8% số tin dài hơn 256 token, và tỉ lệ này khác nhau theo nhãn: 30,8% ở CLEAN, 45,5% ở WARNING và 56,9% ở SEEDING. Vì cắt phần cuối, tiêu đề không bao giờ bị mất; nhóm thông tin công ty mất hoàn toàn ở 18,9% số tin và nhóm lương, tuổi mất hoàn toàn ở 26,3% số tin. Đồ án giữ cách cắt phần đầu cho mọi thí nghiệm PhoBERT và chưa so sánh với cách đổi thứ tự trường hay cắt đầu kết hợp cuối. Đây là một hạn chế: mô hình không thấy một phần các trường mà mô hình dựa trên toàn văn bản vẫn dùng được.

### Kiến trúc

Mô hình là PhoBERT-base \cite{nguyen2020phobert} với một đầu phân loại ba lớp, dựng bằng thư viện Transformers \cite{wolf2020transformers}. Hình \ref{fig:phobert-arch} tóm tắt luồng dữ liệu; các phần như sau, kích thước lấy từ tệp cấu hình của mô hình \cite{phobert_config}.

1. **Lớp nhúng.** Mỗi token con được ánh xạ thành một vectơ 768 chiều từ bảng 64.001 token, cộng với vectơ vị trí (tối đa 258 vị trí), rồi qua chuẩn hóa lớp và dropout.
2. **Bộ mã hóa.** 12 khối mã hóa Transformer giống nhau (mục \ref{sec:phobert-theory}). Mỗi khối có self-attention 12 đầu và một mạng truyền thẳng hai lớp 768 → 3.072 → 768; sau mỗi khối con có kết nối tắt và chuẩn hóa lớp.
3. **Đầu phân loại.** Lấy vectơ của token `<s>` ở lớp cuối, cho qua dropout, một lớp tuyến tính 768 → 768, hàm tanh, dropout, rồi lớp tuyến tính 768 → 3 cho ra ba giá trị logit.

Hình: Kiến trúc PhoBERT-base với đầu phân loại ba lớp. Số trong ngoặc là kích thước ma trận; sơ đồ vẽ bằng TikZ trong bản LaTeX. \label{fig:phobert-arch}

**Hàm kích hoạt.** Mạng truyền thẳng trong mỗi khối mã hóa dùng GELU \cite{phobert_config}. Trọng số chú ý trong self-attention được chuẩn hóa bằng softmax. Đầu phân loại dùng tanh giữa hai lớp tuyến tính. Ở đầu ra, softmax biến ba logit thành xác suất của CLEAN, WARNING và SEEDING; xác suất này được dùng khi tính hàm mất mát (mục \ref{sec:phobert-config}) và khi dự đoán. Dropout có tỉ lệ 0,1 ở lớp nhúng, trong self-attention, sau mỗi khối con và ở đầu phân loại (đầu phân loại không đặt tỉ lệ riêng nên dùng tỉ lệ chung).

**Số tham số.** Bảng \ref{tab:phobert-params} đếm tham số theo từng phần. Tổng là 135.000.579 tham số, trong đó đầu phân loại mới chỉ có 592.899; mọi tham số đều được cập nhật khi fine-tune.

| Thành phần | Số tham số |
|---|---:|
| Lớp nhúng (token, vị trí, chuẩn hóa lớp) | 49.353.216 |
| 12 khối mã hóa (mỗi khối 7.087.872) | 85.054.464 |
| Đầu phân loại (768 → 768 → 3) | 592.899 |
| **Tổng** | **135.000.579** |

Bảng: Số tham số của PhoBERT-base với đầu phân loại ba lớp (đơn vị: tham số). Đếm bằng thư viện Transformers từ cấu hình `vinai/phobert-base` với ba nhãn. \label{tab:phobert-params}
