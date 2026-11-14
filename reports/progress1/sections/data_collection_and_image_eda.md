# Nội dung để ghép báo cáo — mục 2.1, 2.2 và 3.5.2 (#49)

Bản cập nhật bộ 300 ảnh ngày 14/11/2026, đã chèn vào báo cáo chung (Prism ML-Progress); chỉnh tiếp theo review ngày 14/11/2026:
`latex/sections/2_1_nguon_du_lieu.tex`, `2_2_phuong_phap_thu_thap.tex`, `3_5_2_eda_anh.tex`
(bản LaTeX giống hệt ở `reports/progress1/sections/latex/`). Nguồn kiểm tra: `docs/data_card.md`,
`docs/real_recruitment_images_collection.md`, `docs/ocr_render.md`, B16 và H11 trên `origin/main`;
quy trình gán nhãn lấy từ bản tóm tắt paper ViReCAX do Đạt cung cấp (mục 3.5–3.6), trích dẫn paper [1].

## 2.1 Nguồn dữ liệu

ViJobGuard sử dụng ViReCAX, bộ dữ liệu do nhóm nghiên cứu Trường Đại học Công nghệ
Thông tin, ĐHQG-HCM xây dựng [1]. Bộ gốc gồm 12.054 tin tuyển dụng tiếng Việt từ
muaban.net, đăng trong khoảng tháng 5/2022 đến tháng 7/2023 và thuộc 27 nhóm ngành.
Nhóm nhận dữ liệu trực tiếp từ tác giả ngày 27/10/2026 theo thỏa thuận sử dụng cho
nghiên cứu và giáo dục. Trong dự án này, nhóm không tự thu thập lại kho tin
muaban.net bằng API, web scraping hay khảo sát; nguồn văn bản là bộ dữ liệu có sẵn.
Sau bước làm sạch và loại tin gần trùng với train, bản v2 của nhóm có 11.425 tin:
8.437 train, 1.000 validation và 1.988 test. Đây là bản xử lý của ViJobGuard, cần
phân biệt với quy mô và cách chia gốc của ViReCAX.

Nhóm mở rộng đầu vào bằng tập cặp ảnh–văn bản gồm hai nguồn. Nguồn thứ nhất là 300
ảnh chụp màn hình tin tuyển dụng thực tế, mỗi ảnh một tin khác nhau: 30 ảnh chụp
ngày 10/11/2026 và 270 ảnh chụp ngày 14/11/2026. Trong đó có 228 trang tin trên 19
website (trang tuyển dụng và mục tuyển dụng của công ty) và 72 bài Facebook công
khai thuộc 19 trang và 5 nhóm tuyển dụng. Nguồn thứ hai là ảnh dựng từ `text_base`
của 100 tin lấy ngẫu nhiên ở test v2, seed 42: 141 trang nội dung, mỗi trang có một
bản sạch và một bản nhiễu, tổng cộng 282 ảnh. Như vậy tập ảnh gồm 582 file nhưng
không phải 582 tin độc lập; mọi trang và biến thể của một tin giữ chung liên kết
nguồn. Ảnh dựng từ test chỉ phục vụ đánh giá OCR sau khi cố định cấu hình, không
dùng chọn mô hình, tham số hoặc ngưỡng.

Dữ liệu ViReCAX không được phát tán; các bản văn bản chỉ được lưu nội bộ trên
Kaggle private theo thỏa thuận. Ảnh và metadata nằm trên Drive nhóm ở chế độ Hạn
chế, giữ danh sách truy cập hiện hành. Tên và địa điểm trong ViReCAX nếu trùng với
người hay tổ chức thật là ngẫu nhiên; mọi ví dụ công bố chỉ trích đoạn ngắn đã che
tên, số điện thoại và địa chỉ, không công bố nguyên tin.

## 2.2 Phương pháp thu thập

Với nguồn văn bản có sẵn, nhóm liên hệ tác giả ViReCAX, gửi User Agreement có chữ
ký của giảng viên hướng dẫn, nhận các file dữ liệu rồi kiểm tra cấu trúc cột,
nhãn, mã tin và số lượng từng tập bằng công cụ trong repo. Nhóm lưu bản gốc riêng,
làm sạch nền, dựng văn bản đầu vào, loại tin gần trùng với train ở ngưỡng cosine
0,7 và đóng băng bản v2 kèm checksum. Các bước xử lý chi tiết được trình bày ở
mục tiền xử lý; người sử dụng đọc qua `load_data()` để kiểm tra checksum thay vì
sửa trực tiếp bộ đã đóng băng.

Nhãn ViReCAX do nhóm tác giả xây dựng, không phải nhãn do ViJobGuard tự gán lại.
Theo mô tả quy trình gán nhãn của ViReCAX [1], ba người gán nhãn chuẩn thực hiện năm
vòng thử, mỗi vòng 50 mẫu, để chỉnh hướng dẫn; sau đó đào tạo thêm năm người bản
ngữ. Mỗi mẫu chính thức được một người khác rà chéo và người gán ban đầu sửa theo
phản hồi. Ba mức của bài toán phân loại tin là CLEAN (rõ ràng, đầy đủ), WARNING
(thiếu, mơ hồ, mâu thuẫn hoặc không xác minh được) và SEEDING (thêm thắt, phóng đại
để thu hút); SEEDING không đồng nghĩa với kết luận lừa đảo. Ngoài nhãn tin, bộ dữ
liệu có nhãn khía cạnh và câu giải thích. Kappa trung bình của nhãn tin trong đánh
giá cuối được báo cáo là 0,60; đây là kết quả của ViReCAX, không phải mức đồng thuận
trên bộ ảnh mở rộng.

Với ảnh thật, nhóm mở từng tin công khai trong trình duyệt và chụp màn hình trên máy
tính, ghi URL nguồn và thời điểm chụp có múi giờ. 30 ảnh đầu chụp ngày 10/11/2026 (23 trang web chụp bằng trình duyệt, 7 bài Facebook chụp màn hình máy tính); 270 ảnh
bổ sung được chụp bằng trình duyệt Firefox điều khiển tự động: lấy liên kết tin từ
trang danh sách, mở từng tin rồi chụp đúng khung đang hiển thị, sau đó xem lại từng
ảnh và loại tin trùng, trang bắt đăng nhập, bài không phải tin tuyển dụng hoặc ảnh
lộ phần bình luận. Hai trang có xác minh chống bot được bỏ qua. Bản HTML lưu lúc chụp có cho 18 ảnh cũ và toàn bộ 270 ảnh mới;
5 ảnh website cũ (real_014, real_020, real_024, real_029, real_030) không có HTML; bài Facebook có liên kết ghi trong
`links.txt`. Ngày đăng và ngày chụp lưu riêng, không dùng ngày tải thay cho ngày
chụp. Mỗi ảnh có mã `real_001`–`real_300`, SHA-256 và record JSON khớp với
`real_meta.csv`; công cụ kiểm tra bảo đảm đủ 300 mã liên tục và không có URL nguồn
trùng; metadata còn ghi nền, mô tả kiểu chữ, emoji và dấu hiệu chữ che giấu. Nhóm
chuẩn bị bản che thông tin cá nhân riêng cho ảnh dùng trong báo cáo. Về văn bản tham chiếu, 30 file đầu (real_001–real_030) có AI hỗ trợ và đã được Đạt rà.
90 file real_031–real_120 do AI hỗ trợ chép và trợ lý đối chiếu ảnh, chưa ghi nhận
Đạt đã tự rà phiên bản cuối. Phần real_121–real_300 đang được hoàn thiện;
bộ tham chiếu 300 ảnh chưa hoàn tất. Quy tắc chép là: giữ hoa/thường, dấu câu, xuống dòng, bỏ
emoji, dùng `[?]` cho chỗ không đọc chắc; không nhận nhãn CLEAN, WARNING hay SEEDING
chỉ từ việc chép chữ.

Với ảnh dựng, script lấy 100 tin từ test v2 qua loader chung; script chỉ đọc hai cột
`recruitment_id` và `text_base`, không dùng cột nhãn. Pillow dựng ba mẫu giao diện,
ba họ font và ba cỡ chữ; tin dài chia thành nhiều trang, mỗi trang có cặp sạch và
nhiễu với cùng văn bản tham chiếu. Nhiễu gồm mờ, xoay và nén, được cố định bằng
seed để tái lập. Ghép đáp án các trang phải khớp toàn bộ `text_base` của tin nguồn.

Văn bản và metadata dạng bảng lưu CSV UTF-8; đáp án từng ảnh là TXT UTF-8 chuẩn NFC;
ảnh gốc gồm JPEG/PNG, ảnh dựng là PNG. Manifest, cấu hình và record nguồn lưu JSON,
kèm checksum để kiểm tra toàn vẹn. Công cụ gồm Python, pandas, Pillow, trình
duyệt/công cụ chụp màn hình, Selenium điều khiển Firefox, các script kiểm tra nguồn
và SHA-256; không sử dụng API thu thập của nền tảng hoặc khảo sát mới cho phần mở
rộng ảnh. Trình duyệt tự động chỉ được dùng để mở và chụp các tin công khai làm ảnh;
HTML lưu kèm là bằng chứng nguồn, không phải một kho văn bản tin được thu thập để
huấn luyện.

## 3.5.2 EDA ảnh

Phân tích tách ba nhóm: 300 ảnh thật, 141 ảnh dựng sạch và 141 ảnh dựng nhiễu.
Độ sáng là trung bình mức xám trong khoảng 0–255; độ tương phản là độ lệch chuẩn
mức xám; độ nét là phương sai Laplacian bốn láng giềng. Quy tắc nền tối dùng
trung vị mức xám dưới 128, không đồng nhất với mô tả nền bằng mắt trong metadata.

**B16. Thống kê chất lượng ảnh.** Mỗi ô ghi trung bình / trung vị, trừ số ảnh,
khoảng độ phân giải và tỷ lệ nền tối. Các con số lấy từ `B16_image_stats.md`.

| Chỉ số | Ảnh thật | Dựng sạch | Dựng nhiễu |
|---|---:|---:|---:|
| Số ảnh | 300 | 141 | 141 |
| Chiều rộng (px) | 1255 / 1280 | 679 / 640 | 714 / 690 |
| Chiều cao (px) | 1473 / 1600 | 960 / 960 | 985 / 984 |
| Số megapixel | 1,86 / 2,05 | 0,65 / 0,61 | 0,7 / 0,68 |
| Dung lượng (KB) | 424,8 / 405,7 | 70,2 / 75,5 | 308,5 / 312,3 |
| Độ sáng | 231,1 / 238,7 | 150 / 235,4 | 148,1 / 223,8 |
| Độ tương phản | 45,9 / 45 | 35,8 / 37 | 32,4 / 30,7 |
| Độ nét | 3052,3 / 3076,6 | 3684,8 / 3816,8 | 836,8 / 768,6 |
| Nền tối (%) | 2,3 | 47,5 | 47,5 |
| Rộng × cao, khoảng (px) | 817–1280 × 743–1600 | 640–720 × 960 | 660–770 × 974–998 |
| Định dạng | 20 JPEG, 280 PNG | 141 PNG | 141 PNG |

Trung vị độ nét giảm từ 3.816,8 ở ảnh dựng sạch xuống 768,6 ở ảnh nhiễu, trong khi
ảnh thật đạt 3.076,6; 270 ảnh thật mới chụp bằng trình duyệt nét hơn 30 ảnh đầu
(trung vị 3.121 so với 1.594). Ảnh nhiễu vì thế khắt khe hơn bộ ảnh thật về độ nét.
Ảnh thật gần như toàn nền sáng (7/300 ảnh nền tối, đều là bài Facebook chế độ tối),
còn 47,5% trang ảnh dựng nền tối; khi phân tích OCR cần tách theo nền và nguồn ảnh,
không quy toàn bộ chênh lệch cho bộ nhận dạng.

**H11. Phân bố độ sáng, độ nét và độ phân giải theo nhóm ảnh.** Dùng file
`reports/progress1/figures/H11_image_stats.png` đã có trong repo.

H11 cho thấy ảnh dựng có hai cụm nền sáng/tối còn ảnh thật tập trung ở nền sáng, và
độ nét phân tách ba nhóm rõ hơn; 52/141 ảnh nhiễu (36,9%) có độ nét thấp hơn ảnh
thật mờ nhất (579). Ảnh thật mới là ảnh chụp trình duyệt máy tính rộng 1.280 px, cao
tới 1.600 px (264/300 ảnh dọc), có trung vị 2,05 megapixel, gấp khoảng ba lần ảnh
dựng; mọi ảnh thật đều chụp trên máy tính nên chưa đại diện cho ảnh chụp từ điện
thoại.

Về đa dạng, ảnh thật có 43 nguồn (19 website, 24 nhóm/trang Facebook), 97 ảnh chứa
emoji và 2 ảnh có chữ che giấu; 7 trang tuyển dụng lớn chiếm 194 ảnh nên bố cục lặp
lại nhiều; font được mô tả theo hình thức nhìn thấy, không khẳng định tên font đã
xác minh. Ảnh dựng có ba mẫu giao diện Facebook/ghi chú/tuyển dụng với lần lượt
43/48/50 trang, ba font DejaVu Sans/Liberation Sans/Liberation Serif và cỡ 18/20/22
px; 39 trang có emoji, 3 trang có chữ kiểu Unicode. Luật EDA ghi nhận dấu hiệu chữ
che giấu ở 33 trang thuộc 31 tin, là phép đếm hình thức chứ không suy luận ý định
người đăng và không thay thế kiểm chứng precision của bộ phát hiện trên train. Bố
cục lặp của ảnh thật, số ảnh nền tối và chữ che giấu ít, cùng số mẫu giao diện/font
hữu hạn của ảnh dựng là hạn chế khi khái quát kết quả cho các nền tảng hoặc thiết bị
khác.

## Tài liệu tham khảo

[1] V.-Q. H. Nguyen, B.-K. P. Truong, A. H. Tran, D. T. Pham, S. T. Luu,
T.-H. Do. *Abnormal job postings detection with explanation on Vietnamese job
hunter platforms*. Neural Computing and Applications 38:445 (2026).
DOI: 10.1007/s00521-026-12153-5.

## Trạng thái bàn giao

Ngày 12/11/2026 đã chèn ba mục vào báo cáo chung trên Prism, đúng số mục 2.1, 2.2, 3.5.2 của khung
ở #4, kèm hình `latex/figures/H11_image_stats.png` và mục `nguyen2026virecax` trong `references.bib`.
Biên dịch bằng XeLaTeX trên Prism: chỉ còn cảnh báo thay cỡ font của template; đã xem từng trang PDF
(số mục, trích dẫn [1], Bảng 1 có tiêu đề ở trên, Hình 1 có tiêu đề ở dưới, không tràn lề). Tải lại
Prism xác nhận các thay đổi đã lưu. Tên mục 2, 3 và 3.5 trong `main.tex` cần Phước đối chiếu với khung
của thầy (ml-data.pdf); `fit_hcmus.sty` thêm font mono dự phòng vì Prism không có Consolas.
