## Độ bền theo dạng đầu vào
\label{sec:input-formats}

Mục này đo Macro F1 giảm bao nhiêu khi đầu vào ít thông tin hơn, dùng ba dạng đầu vào định nghĩa ở mục \ref{sec:input-def}: dạng có cấu trúc dùng để huấn luyện, dạng trang tuyển dụng và dạng bài đăng.

Mô hình của mỗi fold được huấn luyện trên dạng có cấu trúc, rồi dự đoán fold giữ lại ở cả ba dạng. Hiệu số giữa dạng phụ và dạng có cấu trúc được tính trong từng fold, sau đó lấy trung bình và độ lệch chuẩn qua 5 fold. Theo giao thức, dạng phụ không được đo trên validation. Mục này không báo khoảng tin cậy bootstrap theo tin, vì tập huấn luyện có các cụm tin gần trùng. Số ở đây là trung bình theo fold, nên có thể lệch chút ít ở chữ số thứ tư so với số tính gộp trên toàn bộ dự đoán ngoài fold ở mục \ref{sec:calib-results}.

| Mô hình | Có cấu trúc | Trang tuyển dụng | Hiệu số | Bài đăng | Hiệu số |
|---|---|---|---|---|---|
| TF-IDF + LR | 0,6336 ± 0,0157 | 0,6152 ± 0,0160 | −0,0184 ± 0,0049 | 0,5665 ± 0,0137 | −0,0670 ± 0,0112 |
| PhoBERT | 0,6921 ± 0,0159 | 0,6533 ± 0,0224 | −0,0388 ± 0,0124 | 0,6130 ± 0,0116 | −0,0790 ± 0,0066 |
| TF-IDF + SVM | 0,6303 ± 0,0160 | 0,6095 ± 0,0137 | −0,0208 ± 0,0037 | 0,5881 ± 0,0208 | −0,0422 ± 0,0064 |

Bảng: Macro F1 CV (trung bình ± độ lệch chuẩn qua 5 fold) theo dạng đầu vào. Hiệu số là dạng phụ trừ dạng có cấu trúc, tính trong từng fold. Ở cả ba mô hình và cả hai dạng phụ, Macro F1 giảm ở 5/5 fold. \label{tab:formats}

Bảng \ref{tab:formats} cho thấy Macro F1 giảm ở mọi fold khi đầu vào khác dạng huấn luyện. Mức giảm nhỏ khi chỉ bỏ các dòng "(trống)" (dạng trang tuyển dụng) và lớn hơn khi chỉ còn tiêu đề và mô tả (dạng bài đăng). Mức giảm này gồm hai phần chưa tách được. Phần thứ nhất là mất thông tin: dạng bài đăng không còn các trường ngoài mô tả như lương, liên hệ và yêu cầu. Phần thứ hai là lệch khuôn văn bản: mô hình chỉ được huấn luyện trên dạng có cấu trúc, mà dạng trang tuyển dụng gần như không mất thông tin (trường không xuất hiện thì vẫn là trường trống) nhưng vẫn làm Macro F1 giảm. Với PhoBERT, giới hạn 256 token có thể là một yếu tố nữa: ở dạng có cấu trúc, các dòng "(trống)" chiếm một phần token, nên phần mô tả được giữ lại có thể khác nhau giữa các dạng; nhóm chưa đo tỉ lệ tin bị cắt theo từng dạng. Muốn tách hai phần này, có thể huấn luyện trên chính dạng phụ rồi đo trên dạng đó.

Ở cả ba dạng, Macro F1 CV trung bình của PhoBERT lớn hơn của TF-IDF + LR và TF-IDF + SVM (phép so sánh có kiểm định giữa các mô hình nằm ở mục so sánh mô hình), nhưng mức giảm của PhoBERT khi chuyển dạng lớn hơn: −0,0388 so với −0,0184 ở dạng trang tuyển dụng, và −0,0790 so với −0,0670 ở dạng bài đăng. Nhóm chưa kiểm định có cặp hiệu số giữa hai mức giảm này, nên chỉ ghi nhận đây là xu hướng. Một cách giải thích có thể là PhoBERT dựa nhiều hơn vào khuôn có cấu trúc của dữ liệu huấn luyện, nhưng nhóm chưa kiểm tra giải thích này. TF-IDF + SVM giảm gần bằng TF-IDF + LR ở dạng trang tuyển dụng (−0,0208), nhưng giảm ít hơn cả hai mô hình kia ở dạng bài đăng (−0,0422). Đây cũng chỉ là so sánh mô tả; hai mô hình tuyến tính dùng cùng đặc trưng TF-IDF, nên nhóm chưa có giải thích cho chênh lệch này.

Kết quả này nối với mục \ref{sec:calib-results}: trên dạng bài đăng mô phỏng, tỉ lệ tin được chuyển sang rà soát tăng từ khoảng 20% lên 29,6%–34,7% tùy mô hình, và Macro F1 trên phần giữ lại vẫn cao hơn trên toàn bộ. Nhóm chưa đo xem cơ chế rà soát bù được bao nhiêu cho mức giảm Macro F1. Hai dạng phụ là mô phỏng từ dữ liệu ViReCAX, không phải hiệu năng thực tế trên tin người dùng nhập vào. Với văn bản tự do (dán trực tiếp hoặc lấy từ OCR), ứng dụng không ghép theo dạng có cấu trúc, vì trong một thử nghiệm trước của nhóm, việc ghi "(trống)" cho mọi trường ngoài mô tả làm TF-IDF + LR đoán WARNING cho phần lớn số tin. Ảnh hưởng của OCR lên các dạng này được đánh giá riêng ở mục \ref{sec:rq3-protocol}.
