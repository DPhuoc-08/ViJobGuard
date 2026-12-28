# ViJobGuard — ôn vấn đáp cả dự án

**Cách mở đầu trong 30 giây.** ViJobGuard giúp người đọc sàng lọc tin tuyển dụng tiếng Việt theo ba nhãn CLEAN, WARNING và SEEDING. Nhóm so sánh mô hình tuyến tính với PhoBERT, nghiên cứu tín hiệu rủi ro và đo mức thay đổi dự đoán khi văn bản đi qua OCR. Với ảnh chụp, người đọc cần kiểm tra bản chép trước khi dựa vào kết quả. Nhãn dự đoán không xác minh được nhà tuyển dụng hoặc ý định lừa đảo.

Các liên kết trong từng câu trỏ tới **mục báo cáo BC2**. Tên một số tệp nguồn theo dàn ý cũ. Khi ôn, che phần sau câu hỏi, trả lời bằng lời của mình rồi mở nguồn để kiểm tra.

## Dữ liệu và cách đo

**01. Vì sao phải chia lại dữ liệu?** Tin đăng lại có thể khiến một tin gần giống xuất hiện ở cả hai phía. Nhóm loại tin gần trùng với train khỏi tập đánh giá và giữ các tin cùng cụm ở cùng fold khi chọn cấu hình. Xem [Chia dữ liệu](../../reports/progress2/sections/2_1_data_split.md) và [mục 5.1](../../reports/progress2/sections/5_1_protocol.md).

**02. Mỗi tập được phép dùng vào việc gì?** Trong 11.425 tin v2, 8.437 tin train dùng huấn luyện và CV năm fold. Với 1.000 tin validation, mỗi cấu hình đã chọn chạy một lần. 1.988 tin test dành cho đánh giá cuối. Xem [Chia dữ liệu](../../reports/progress2/sections/2_1_data_split.md).

**03. Vì sao không chỉ báo accuracy?** Accuracy đếm tỉ lệ tin đúng nên chịu ảnh hưởng lớn của lớp đông. Macro F1 lấy trung bình F1 của ba lớp với trọng số bằng nhau. Cần xem thêm recall của WARNING để biết mô hình bỏ sót bao nhiêu ca cảnh báo. Xem [Độ đo và bootstrap](../../reports/progress2/sections/2_5_metrics_bootstrap.md) và [mục 6.4](../../reports/progress2/sections/6_4_test_eval.md).

**04. Một tin bị gắn cờ nghi sai nhãn có được tự sửa không?** Không. Dự đoán ngoài fold có thể phản ánh thiên lệch chung của mô hình. Nhóm dùng cờ để ưu tiên kiểm tra và đối chiếu nhãn, giữ nguyên dữ liệu đánh giá. Xem [mục 7.4](../../reports/progress2/sections/5_6_label_quality.md).

## Mô hình và quyết định chọn

**05. Vì sao giữ TF-IDF + LR và SVM?** Hai mô hình cùng dùng đặc trưng âm tiết và cặp âm tiết, chi phí CPU thấp. LR học qua mất mát logarit, SVM tuyến tính chú trọng biên phân cách. So sánh trên cùng fold giúp tách ảnh hưởng của bộ phân loại. Xem [Mô hình tuyến tính](../../reports/progress2/sections/4_1_classic_models.md).

**06. PhoBERT đọc đầu vào thế nào và dễ mất gì?** Tách từ tiếng Việt, mã hóa thành các đơn vị con rồi dùng biểu diễn của token đầu để phân loại. Giới hạn 256 token có thể làm mất yêu cầu đặt cọc ở cuối một tin dài. Xem [Phương pháp PhoBERT](../../reports/progress2/sections/4_2_phobert_method.md).

**07. Vì sao chọn PhoBERT seed 42?** Seed 42 đã được định trước, có dự đoán ngoài fold để hiệu chuẩn và đạt Macro F1 validation 0,6892. Khoảng tin cậy của chênh lệch với ứng viên rẻ hơn kế tiếp nằm trên 0. Không dùng điểm test để đổi seed. Xem [Chọn mô hình tốt nhất](../../reports/progress2/sections/7_model_selection.md).

**08. Chọn PhoBERT có nghĩa RQ1 đúng với mọi seed?** Không. So với LR trên validation, khoảng tin cậy của chênh lệch ở seed 42 nằm trên 0. Với mô hình gộp ba seed, khoảng này chứa 0. Cần nói rõ cách gộp và mức dao động giữa các lần huấn luyện. Xem [RQ1](../../reports/progress2/sections/5_2_rq1.md).

**09. Ghép đặc trưng rủi ro để kiểm tra điều gì?** Nối 35 đặc trưng như lương bất thường, từ khóa, chữ che giấu và cờ thiếu trường với 768 chiều PhoBERT. BC2 chưa có số. Lượt chạy từ tối 20/12 theo thiết kế đã đăng ký không đạt điều kiện nào trong hai điều kiện: hiệu CV dương 0/5 fold, hiệu ensemble trên val +0,0006 [−0,0134; +0,0149]. Kết luận: chưa có bằng chứng bổ sung giá trị, không phải "hai mô hình bằng nhau". Mô hình này không có số test. Xem [bảng kết quả RQ2](../../reports/progress2/figures/B20_hybrid.md). Xem [mục 3.3](../../reports/progress2/sections/3_3_feature_fusion.md) và [mục 6.6 của báo cáo cuối](../../reports/final/sections/latex/6_6_rq2.tex).

**10. Vì sao học trung vị lương trong từng fold?** Nếu tính trên cả tập trước khi chia, thông tin của fold giữ lại đã đi vào đặc trưng. Khi gặp văn bản tự do, nhóm còn phải bỏ cờ thiếu trường để tránh tạo tín hiệu giả. Xem [Đặc trưng rủi ro](../../reports/progress2/sections/4_3_risk_features.md) và [mục 8](../../reports/progress2/sections/8_final_plan.md).

## G4 và giới hạn suy luận

**11. Mở test một lần thì tại sao báo được nhiều bảng?** G4 ngày 11/12/2026 chạy một lượt đã định cho các mô hình đóng băng. Các bảng theo lớp, theo dạng đầu vào và bootstrap dùng dự đoán đã lưu. Xem [mục 5.1](../../reports/progress2/sections/5_1_protocol.md) và [mục 6.4](../../reports/progress2/sections/6_4_test_eval.md).

**12. Kết quả nào ủng hộ dự đoán G4?** Với cả ba mô hình, Macro F1 test có cấu trúc nằm trong khoảng tin cậy 95% validation tương ứng. Thứ tự giữ nguyên, điểm trên page và post đều thấp hơn. Đây là kiểm tra dự đoán đã đăng ký, chưa chứng minh hai tập tương đương. Số liệu lấy từ [mục 6.4](../../reports/progress2/sections/6_4_test_eval.md) và [mục 7.6](../../reports/progress2/sections/7_6_summary_table.md).

| Mô hình | Macro F1 val | Macro F1 test | Accuracy test | Macro F1 page / post trên test |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0,6548 | 0,6316 | 0,6489 | 0,6111 / 0,5488 |
| TF-IDF + SVM | 0,6364 | 0,6121 | 0,6424 | 0,5859 / 0,5691 |
| PhoBERT seed 42 | 0,6892 | 0,6921 | 0,7103 | 0,6361 / 0,5946 |

**13. Mô hình nào có dấu hiệu quá khớp rõ nhất?** SVM có khoảng cách Macro F1 train và test lớn nhất, từ 0,9572 xuống 0,6121. Nhiễu nhãn và khác biệt giữa các tập cũng có thể góp phần. Xem [mục 7.1](../../reports/progress2/sections/7_1_fit_analysis.md).

**14. Vì sao dùng bootstrap ghép cặp?** Mỗi lần lấy mẫu lại các tin, giữ đúng cùng danh sách tin cho hai hệ thống rồi tính hiệu điểm. Cách này giữ quan hệ giữa hai dự đoán trên cùng tin. Khoảng chứa 0 nghĩa là chưa đủ bằng chứng về khác biệt. Xem [Độ đo và bootstrap](../../reports/progress2/sections/2_5_metrics_bootstrap.md).

## OCR, ứng dụng và giới hạn

**15. Vì sao CER cao mà dự đoán có thể không đổi?** CER đo số phép sửa ký tự chia cho độ dài bản chép. Đọc đảo cột làm CER tăng dù nhiều từ khóa còn nguyên. Trên 300 ảnh thật, CER toàn tập là 37,40%, sai số bỏ thứ tự là 4,57%. Xem [mục 6.7](../../reports/progress2/sections/5_4_rq3_protocol.md).

**16. FlipRate 21,0% của PhoBERT có nghĩa mất 21 điểm accuracy?** Không. Đây là tỉ lệ ảnh thật mà nhãn dự đoán thay đổi khi thay bản chép bằng OCR. Cả hai nhánh đều có thể sai. Muốn tính mất bao nhiêu điểm phải có nhãn chuẩn. Xem [mục 6.7](../../reports/progress2/sections/5_4_rq3_protocol.md).

**17. Kết luận gì từ ảnh dựng có nhãn?** Với 100 tin nguồn, ghép các trang theo tin trước khi tính ΔMacro F1 bằng điểm OCR trừ điểm gốc. Ở PhoBERT, ước lượng là −0,0147 trên ảnh sạch và −0,0807 trên ảnh nhiễu. Cả sáu khoảng tin cậy 95% của ba mô hình × hai điều kiện đều chứa 0. Chưa đủ bằng chứng kết luận điểm giảm. Xem [mục 6.7](../../reports/progress2/sections/5_4_rq3_protocol.md).

**18. Ngưỡng OCR O4 có hữu ích hơn rà ngẫu nhiên?** Chọn trên một nửa ảnh thật theo tin nguồn, đánh giá trên nửa còn lại. Không dùng ảnh dựng từ test để chọn. Có 70–84% ảnh được chuyển rà và cả bốn khoảng tin cậy của mức lợi so với rà ngẫu nhiên đều chứa 0. Chỉ dùng cờ để nhắc kiểm tra. Xem [mục 6.7](../../reports/progress2/sections/5_4_rq3_protocol.md).

**19. OCR thiếu điểm nhưng mô hình phân loại rất chắc thì sao?** Vẫn đề nghị kiểm tra bản chép. O4 xét độ tin cậy dòng OCR. P1 xét độ chắc phân loại sau hiệu chuẩn. Mô hình có thể rất chắc trên văn bản đã đọc thiếu một dòng. Xem [Hiệu chuẩn và ngưỡng rà soát](../../reports/progress2/sections/5_5_calibration_review.md) và [mục 6.7](../../reports/progress2/sections/5_4_rq3_protocol.md).

**20. Vì sao nên dán cả tin và cho phép sửa OCR?** Dạng post chỉ có tiêu đề và mô tả nên mất tín hiệu về lương, công ty và liên hệ. Văn bản người dùng sửa được chuẩn hóa trực tiếp trước dự đoán. Không điền hàng loạt trường trống giả. Xem [Ba dạng đầu vào](../../reports/progress2/sections/2_3_input_formats.md) và [mục 6.4](../../reports/progress2/sections/6_4_test_eval.md).

**21. Vì sao app dùng `b8_lr` dù PhoBERT seed 42 có Macro F1 test 0,6921, và luật chọn lại ra `b8_lr_mix`?** Điểm 0,6921 thuộc đúng checkpoint PhoBERT trên test có cấu trúc. PhoBERT vẫn chạy được trên CPU, nhưng tốn bộ nhớ hơn nhiều (khoảng 2,5 GB so với 165 MB), trong khi app còn phải chạy OCR. Vì vậy A2 chỉ so hai bản LR. Theo luật đã đăng ký, `b8_lr_mix` được chọn nhờ CV trên dạng `page` và `post`; trên validation có cấu trúc, KTC của chênh lệch với `b8_lr` chứa 0. Tuy vậy, bản trộn chưa có ngưỡng OCR riêng khi tới hạn triển khai, nên app giữ `b8_lr` để còn đọc được ảnh. Đây là chỗ lệch so với luật và được ghi rõ trong báo cáo. Điểm test của `b8_lr` là 0,6316 ở dạng có cấu trúc nhưng chỉ 0,5488 ở dạng `post`; `b8_lr_mix` không có điểm test. Xem [CV theo dạng đầu vào](../../reports/progress2/figures/A2_app_model_cv.md), [kết quả validation](../../reports/progress2/figures/A2_val.md) và [yêu cầu A2](https://github.com/DPhuoc-08/ViJobGuard/issues/217).

## Buổi hỏi chéo đề xuất

Mỗi người trả lời ba câu ngoài phần mình phụ trách, tối đa một phút mỗi câu. Người hỏi đọc câu hỏi, người trả lời đóng tài liệu. Sau mỗi lượt, mở nguồn đối chiếu rồi ghi những câu còn vướng vào [trao đổi của nhóm](https://github.com/DPhuoc-08/ViJobGuard/issues/226). Bảng dưới là phân công đề xuất, chưa ghi nhận kết quả.

| Người hỏi | Người trả lời | Ba câu | Trọng tâm |
|---|---|---|---|
| Hiệp | Đạt | 05, 06, 09 | Mô hình tuyến tính, PhoBERT, ghép đặc trưng |
| Khang | Hiệp | 10, 15, 19 | Thống kê theo fold, OCR, hai ngưỡng |
| Phúc | Khang | 04, 16, 18 | Nhiễu nhãn, FlipRate, chọn ngưỡng |
| Phước | Phúc | 08, 11, 17 | Seed, khóa test, ảnh dựng |
| Đạt | Phước | 06, 13, 15 | Cắt token, quá khớp, CER |

Mẫu ghi sau buổi hỏi chéo — **Người trả lời · số câu · ý còn thiếu · nguồn cần đọc · kết quả khi hỏi lại**. Nếu cả ba câu đều đạt, ghi rõ số câu đã kiểm tra.
