## Chia dữ liệu
\label{sec:data-split}

Mọi thí nghiệm dùng bộ dữ liệu ViReCAX phiên bản v2 của Báo cáo tiến độ 1 (mục \ref{sec:bc1-summary}), gồm 11.425 tin tuyển dụng. Nhãn là ba lớp CLEAN, WARNING, SEEDING của bộ dữ liệu gốc \cite{nguyen2026virecax}. Bảng \ref{tab:data-split} cho kích thước ba tập.

| Tập | Số tin | Tỉ lệ (%) | Dùng để |
|---|---|---|---|
| Huấn luyện | 8.437 | 73,8 | huấn luyện và 5-fold cross-validation |
| Validation | 1.000 | 8,8 | một lần chạy cho mỗi cấu hình đã chọn |
| Test | 1.988 | 17,4 | đánh giá cuối, một lần |

Bảng: Kích thước ba tập của bộ v2 (đơn vị: tin và phần trăm của 11.425 tin). \label{tab:data-split}

Lý do chia như vậy:

- **Giữ bộ chia của ViReCAX.** Nhóm không chia lại từ đầu, để kết quả đối chiếu được với bài báo gốc. Tập huấn luyện giữ nguyên.
- **Bỏ tin rò rỉ.** Ở v2, các tin validation và test có một tin gần trùng trong tập huấn luyện bị loại (mục \ref{sec:bc1-summary}). Tập validation giảm từ 1.205 xuống 1.000 tin và tập test từ 2.412 xuống 1.988 tin. Vì vậy tỉ lệ của hai tập này nhỏ đi, và so sánh với bài báo chỉ ở mức tham chiếu, không cùng tập đánh giá.
- **Chọn cấu hình bằng cross-validation thay cho một tập validation lớn.** Tập huấn luyện được chia thành năm fold cố định từ trước; các tin gần trùng được gom thành cụm và mỗi cụm nằm trọn trong một fold. Mỗi cấu hình được chấm trên cả 8.437 tin ngoài fold, nhiều hơn hẳn 1.000 tin validation.
