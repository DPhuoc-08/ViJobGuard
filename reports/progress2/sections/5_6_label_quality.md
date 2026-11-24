## Độ tin cậy của nhãn
\label{sec:label-quality}

Paper ViReCAX báo hệ số đồng thuận giữa người gán κ = 0,60 trên 250 mẫu, và nhiều lỗi của mô hình nằm ở ranh giới WARNING–SEEDING. Mục này ước lượng có bao nhiêu tin trong tập huấn luyện mang nhãn đáng ngờ, bằng confident learning \cite{northcutt2021confident} trên xác suất ngoài fold của TF-IDF + LR và PhoBERT (mục \ref{sec:calib-theory}). Bốn dự đoán và các ngưỡng đánh giá được ghi vào sổ đăng ký trước khi chạy. Phân tích chỉ dùng tập huấn luyện. Tin bị gắn cờ không bị xóa, và mô hình không được huấn luyện lại; kết quả chỉ dùng để giải thích giới hạn của các con số ở mục trước.

### Số tin bị gắn cờ

Với mỗi lớp $j$, ngưỡng $t_j$ là xác suất trung bình của lớp $j$ trên các tin mang nhãn $j$. Một tin được gợi ý nhãn $k$ nếu xác suất lớp $k$ đạt $t_k$ (chọn lớp có xác suất lớn nhất khi nhiều lớp cùng đạt), và bị gắn cờ khi nhãn gợi ý khác nhãn gốc. Bảng \ref{tab:label-quality} tóm tắt kết quả. TF-IDF + LR gắn cờ 1.672 trên 8.437 tin (19,8%), PhoBERT gắn cờ 1.732 tin (20,5%). Tỉ lệ nhiễu ước lượng từ ma trận chung đã hiệu chỉnh $Q$ là 28,1% với TF-IDF + LR và 24,7% với PhoBERT. Hai tỉ lệ này cùng cỡ với mức bất đồng khoảng 26,0% suy ra từ κ = 0,60 của ViReCAX (công thức $(1-\kappa)(1-\sum_k \pi_k^2)$ với $\pi_k$ là tỉ lệ các lớp trong toàn bộ dữ liệu).

| Mô hình | Tin bị gắn cờ | Cờ WARNING↔SEEDING | Nhiễu ước lượng ($Q$) | Tỉ lệ cờ nhóm A | Tỉ lệ cờ nhóm B | Hiệu A − B [KTC 95%] |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 1.672 (19,8%) | 515 (30,8%) | 28,1% | 32,7% | 18,6% | 0,1407 [0,1057; 0,1799] |
| PhoBERT | 1.732 (20,5%) | 544 (31,4%) | 24,7% | 32,8% | 19,4% | 0,1344 [0,0979; 0,1755] |

Bảng: Confident learning trên 8.437 tin huấn luyện. Nhóm A gồm 719 tin nằm trong một cặp tin gần trùng (độ tương đồng ≥ 0,7) mà hai tin mang nhãn khác nhau; nhóm B là 7.718 tin còn lại. KTC bootstrap theo cụm tin gần trùng, 1.000 lần. \label{tab:label-quality}

Dự đoán rằng ít nhất một nửa số cờ thuộc cặp WARNING↔SEEDING không đúng với cả hai mô hình: cặp này chỉ chiếm khoảng 31% số cờ. Bảng \ref{tab:flag-pairs} cho thấy hướng gắn cờ phổ biến nhất là tin mang nhãn WARNING được gợi ý CLEAN (423 tin với TF-IDF + LR, 544 tin với PhoBERT). Như vậy, nhãn đáng ngờ không tập trung ở ranh giới WARNING–SEEDING như nhóm dự kiến, mà ở ranh giới CLEAN–WARNING nhiều không kém.

| Nhãn gốc → nhãn gợi ý | TF-IDF + LR | PhoBERT |
|---|---|---|
| CLEAN → WARNING | 213 | 214 |
| CLEAN → SEEDING | 315 | 249 |
| WARNING → CLEAN | 423 | 544 |
| WARNING → SEEDING | 362 | 361 |
| SEEDING → CLEAN | 206 | 181 |
| SEEDING → WARNING | 153 | 183 |

Bảng: Số tin bị gắn cờ theo cặp nhãn. \label{tab:flag-pairs}

Hai mô hình gắn cờ phần lớn khác nhau nhưng trùng nhau nhiều hơn mức ngẫu nhiên: 942 tin bị cả hai gắn cờ, chỉ số Jaccard của hai tập cờ là 0,383, so với 0,112 nếu hai tập cùng cỡ được chọn ngẫu nhiên.

### Kiểm tra không cần người đọc: tin đăng lại khác nhãn

Một tin được đăng lại gần như nguyên văn nhưng mang nhãn khác thì ít nhất một trong hai nhãn khó có thể đúng. Nếu cờ của confident learning phản ánh nhãn sai, các tin thuộc cặp như vậy (nhóm A) phải bị gắn cờ nhiều hơn phần còn lại (nhóm B). Kết quả ở Bảng \ref{tab:label-quality} khớp với dự đoán này ở cả hai mô hình: tỉ lệ cờ của nhóm A là khoảng 33%, so với khoảng 19% ở nhóm B, và khoảng tin cậy của hiệu số không chứa 0. Phép kiểm tra này không phụ thuộc vào phán đoán của người đọc.

### Đọc tay mù

Một thành viên đọc 50 tin lấy ngẫu nhiên (seed 42) từ tập cờ của TF-IDF + LR và gán lại nhãn mà không thấy nhãn gốc lẫn nhãn gợi ý; thứ tự tin được xáo trộn. Nhãn của người đọc khác nhãn gốc ở 31 tin (62,0%, KTC Wilson 95% [48,2%; 74,1%]), đạt mức 30% đã đăng ký. Trong 31 tin này, có 24 tin người đọc chọn đúng nhãn mà mô hình gợi ý. Cận dưới 48,2% lớn hơn cả cận trên 38,3% của mức bất đồng suy ra từ κ giữa từng cặp người gán của ViReCAX (0,41–0,77, ứng với 14,9%–38,3%).

Bảng \ref{tab:flag-examples} nêu năm tin trong số 24 tin nói trên, mỗi tin thuộc một hướng sửa nhãn khác nhau. Các tin được chọn để minh họa nên không đại diện cho toàn bộ tập cờ. Nội dung được tóm lược, không trích số điện thoại, tên người hay địa chỉ.

| Nhãn gốc → nhãn gợi ý | Nội dung chính của tin | Lý do nhãn gốc đáng ngờ |
|---|---|---|
| WARNING → CLEAN | Quán ăn tuyển phục vụ ca trưa; mô tả chỉ một câu nêu giờ làm và lương theo giờ, các trường quận, hình thức và loại lương đều có. | Tin ngắn nhưng không thiếu thông tin cốt lõi và không mâu thuẫn. Ranh giới giữa "sơ sài" và "ngắn nhưng đủ" không rõ. |
| WARNING → SEEDING | Công ty bất động sản tuyển chuyên viên kinh doanh, lương cơ bản thấp, hứa hoa hồng gần như toàn bộ giao dịch, "thu nhập không giới hạn", khách hàng "giàu và siêu giàu". | Thông tin đủ, nhưng quyền lợi bị phóng đại để thu hút. Đây là dấu hiệu của SEEDING. |
| CLEAN → SEEDING | Tuyển nhân viên kinh doanh bất động sản, không cần kinh nghiệm, nhấn "hoa hồng cao" tính theo hàng chục triệu mỗi giao dịch; khoảng lương trong trường dữ liệu rất rộng. | Lời hứa thu nhập không tương xứng với yêu cầu đầu vào. Gán CLEAN thì bỏ qua yếu tố phóng đại. |
| SEEDING → WARNING | Tuyển cộng tác viên bán thực phẩm chức năng trực tuyến, "không bỏ vốn, không nhập hàng, không cọc", "khả năng chốt đơn rất cao"; số liên hệ trong mô tả bị ẩn, lương tính theo ngày. | Có lời mời chào, nhưng điểm chính là tin không cho xác minh được: không rõ công việc, cách trả lương và người liên hệ. |
| SEEDING → CLEAN | Xưởng tuyển thợ may có kinh nghiệm, giờ làm cố định, nghỉ chủ nhật, lương từ 6 đến 9 triệu đồng; tiêu đề có cụm "lương cao". | Ngoài cụm "lương cao" ở tiêu đề, tin rõ ràng và mức lương bình thường. Nhãn gốc có thể dựa vào cụm từ ở tiêu đề. |

Bảng: Năm tin bị gắn cờ mà nhãn người đọc trùng nhãn gợi ý của mô hình. Nội dung tóm lược đã bỏ thông tin cá nhân. \label{tab:flag-examples}

Các ví dụ cho thấy hai kiểu nhãn đáng ngờ. Kiểu thứ nhất là tranh chấp quanh tiêu chí "thiếu thông tin": một tin ngắn có thể bị gán WARNING dù không thiếu gì cốt lõi. Kiểu thứ hai là tranh chấp quanh tiêu chí "phóng đại": cùng kiểu lời hứa thu nhập có tin được gán CLEAN, có tin được gán SEEDING, và một cụm từ đơn lẻ như "lương cao" có thể kéo tin sang SEEDING. Cả hai kiểu đều phù hợp với việc cờ phân bố ở cả ranh giới CLEAN–WARNING lẫn WARNING–SEEDING như Bảng \ref{tab:flag-pairs}.

### Hạn chế

Kết quả đọc tay có ba hạn chế. Thứ nhất, chỉ có một người đọc và không có mẫu đối chứng gồm các tin không bị gắn cờ, nên chưa so trực tiếp được tỉ lệ bất đồng trên tin bị gắn cờ với tỉ lệ trên tin chọn ngẫu nhiên. Mốc κ ở trên đến từ người gán khác, làm theo hướng dẫn gán nhãn của ViReCAX, nên chỉ dùng để tham chiếu. Thứ hai, người đọc gán SEEDING cho 46,0% số tin, trong khi SEEDING chỉ chiếm 23,9% tập huấn luyện; một phần chênh lệch có thể do mẫu được lấy từ tin bị gắn cờ, một phần có thể do người đọc hiểu nhãn SEEDING rộng hơn người gán gốc. Thứ ba, một cờ có thể đến từ lỗi của mô hình chứ không phải nhãn sai. Phép kiểm tra trên tin đăng lại khác nhãn là bằng chứng không phụ thuộc người đọc, nhưng nó chỉ bao phủ 719 tin.

Hệ quả cho các mục khác là: nếu khoảng một phần năm đến một phần tư nhãn của tập huấn luyện không chắc chắn, Macro F1 trên validation và test bị giới hạn bởi chất lượng nhãn, không chỉ bởi mô hình. Các chênh lệch nhỏ giữa mô hình cần được đọc cùng với giới hạn này.
