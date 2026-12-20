# PhoBERT và so sánh với TF-IDF + LR (RQ1) — ghi chú vấn đáp

## Giải thích phần phụ trách

**Câu hỏi.** Trên dữ liệu đã khử trùng lặp, PhoBERT tinh chỉnh có đạt Macro F1 cao hơn TF-IDF kết hợp hồi quy logistic (LR) một cách có ý nghĩa thống kê không, nhất là ở WARNING và SEEDING? Bài toán có ba lớp: CLEAN, WARNING, SEEDING. Macro F1 là trung bình F1 của ba lớp, mỗi lớp trọng số như nhau.

**Vì sao thử PhoBERT.** TF-IDF đếm âm tiết và cụm hai âm tiết, gần như bỏ qua ngữ cảnh. PhoBERT là bộ mã hóa Transformer tiếng Việt (12 lớp, tiền huấn luyện kiểu RoBERTa), biểu diễn mỗi từ phụ thuộc cả câu.

**Đường đi của một tin.** Ghép 19 trường theo thứ tự cố định (trường thiếu ghi "(trống)", không đưa cột nhãn vào) → bỏ biểu tượng cảm xúc, chuyển chữ thường → tách từ bằng VnCoreNLP → mã hóa BPE, cắt còn 256 token đầu → vectơ của token `<s>` → lớp phân loại ba lớp. Toàn bộ tham số được fine-tune bằng cross-entropy, AdamW, kích thước lô 16.

**Chọn cấu hình.** 5-fold cross-validation trên 8.437 tin train, các tin gần trùng cùng cụm nằm cùng fold. Hai tốc độ học (2e-5 và 3e-5), tối đa 4 epoch, luật chọn ghi sổ đăng ký trước. Chọn 3e-5, 4 epoch. Sau đó train lại trên toàn bộ train với ba hạt giống 42, 43, 44 và dự đoán validation đúng một lần. Các bước này không dùng tập test.

**Kết quả.**

| So sánh | TF-IDF + LR | PhoBERT | Hiệu số |
|---|---|---|---|
| Cross-validation (trung bình năm fold) | 0,6336 | 0,6921 | +0,0585, cao hơn ở 5/5 fold |
| Validation, hạt giống 42 | 0,6548 | 0,6892 | +0,0344, KTC 95% [+0,0047; +0,0646] |
| Validation, mô hình gộp ba hạt giống | 0,6548 | 0,6828 | +0,0280, KTC 95% [-0,0015; +0,0581] |
| Test có cấu trúc (1.988 tin), hạt giống 42 | 0,6316 [0,6084; 0,6532] | 0,6921 [0,6706; 0,7132] | +0,0606, KTC 95% [+0,0398; +0,0822] |

Hạt giống 43 và 44 cũng có KTC của hiệu số chứa 0. TF-IDF + SVM trên test: 0,6121 [0,5896; 0,6328]. Test mở đúng một lần (11/12) cho ba mô hình đã đóng băng và chỉ để báo cáo, không dùng chọn lại mô hình hay cấu hình.

**Kết luận:** trên validation, kết quả phụ thuộc hạt giống và cách gộp, nên chưa có bằng chứng chắc chắn. Trên test có cấu trúc, KTC hiệu số PhoBERT − LR không chứa 0: PhoBERT seed 42 cao hơn LR. Kết luận này chỉ cho test có cấu trúc và một hạt giống; mô hình gộp không chạy trên test.

**Kết quả cuối.**

- PhoBERT seed 42 là mô hình được chọn (luật chọn trên CV và validation, chốt trước khi mở test). Test không đổi lựa chọn này.
- Giả thuyết đăng ký trước cho lượt test đúng ở cả ba mô hình: Macro F1 test nằm trong KTC validation của chính nó, thứ tự PhoBERT > LR > SVM giữ nguyên, dạng trang tuyển dụng và bài đăng đều thấp hơn dạng có cấu trúc. Nằm trong KTC không chứng minh val và test tương đương.
- Ảnh dựng từ 100 tin test (phần của Đạt): sáu KTC của hiệu Macro F1 OCR trừ văn bản gốc (ba mô hình × ảnh sạch/nhiễu) đều chứa 0. Nghĩa là chưa có bằng chứng OCR làm giảm điểm ở cặp nào; không có nghĩa OCR không ảnh hưởng, vì mẫu nhỏ nên KTC rộng.

**Chỗ lệch và giới hạn phải tự nói ra.**

- Đăng ký trước là: trung bình ± độ lệch chuẩn ba hạt giống, và KTC bootstrap trên hạt giống 42. Mô hình gộp được quyết định sau khi đã có số validation.
- Lượt chạy thử fold 0 có trước lưới tham số và dòng sổ đăng ký của nó được ghi sau.
- PhoBERT chỉ thấy 256 token đầu, còn LR dùng toàn văn bản.
- Lưới nhỏ, epoch được chọn nằm ở biên; điểm cross-validation có thể hơi lạc quan.
- Validation chỉ có 1.000 tin.

## Câu hỏi dự kiến

1. **Vậy PhoBERT có tốt hơn TF-IDF + LR không?** Trên cross-validation, điểm cao hơn ở cả năm fold nhưng không có kiểm định. Trên validation chưa chắc: hạt giống 42 có KTC hiệu số không chứa 0, còn hạt giống 43, 44 và mô hình gộp thì chứa 0. Chứa 0 nghĩa là chưa có bằng chứng khác biệt, không có nghĩa là hai mô hình bằng nhau. Trên test có cấu trúc, hiệu số +0,0606 [+0,0398; +0,0822] không chứa 0, nên với mô hình đã chọn thì PhoBERT cao hơn; test gấp đôi validation nên KTC hẹp hơn.

2. **Hạt giống 42 cho điểm cao nhất, có phải chọn vì thế không?** Không. Đó là hạt giống đã chạy cross-validation theo cấu hình đăng ký trước nên có dự đoán ngoài fold, cần cho hiệu chuẩn và ngưỡng rà soát. Sổ đăng ký cũng ghi nó làm đại diện trước khi chạy validation. Điểm của nó tình cờ cao nhất, nên phải báo cả hai hạt giống còn lại.

3. **Paired bootstrap làm gì? Vì sao không so hai khoảng tin cậy riêng?** Lấy mẫu lại các tin validation 1.000 lần, mỗi lần chấm cả hai mô hình trên cùng các tin rồi tính hiệu số. Hai mô hình đúng sai tương quan nhau, nên xét thẳng hiệu số mới đúng; hai khoảng riêng chồng nhau chưa nói được hiệu số có chứa 0 hay không. Khoảng này chỉ phản ánh việc chọn tin, không phản ánh dao động do hạt giống.

4. **Chênh lệch trên cross-validation rõ như vậy, sao validation lại không chắc?** Validation chỉ có 1.000 tin nên KTC rộng, và hiệu số ở đây (+0,028 đến +0,034 với mô hình gộp và hạt giống 42) nhỏ hơn mức trên cross-validation (+0,0585). Cross-validation còn là nơi chọn cấu hình nên có thể lạc quan. Đồ án chưa tách được mỗi nguyên nhân đóng góp bao nhiêu.

5. **Mô hình gộp là gì? Vì sao nói nó là chỗ lệch?** Trung bình xác suất của ba hạt giống rồi lấy lớp lớn nhất. Nó không nằm trong phân tích đã đăng ký và được quyết định sau khi đã thấy số validation, nên phải báo cạnh phân tích đã đăng ký chứ không thay thế. Gộp thường cho điểm cao hơn trung bình các thành phần, nên phần chênh đó không phải phát hiện.

6. **Self-attention hoạt động thế nào, vì sao chia cho căn bậc hai của số chiều khóa?** Mỗi token có truy vấn, khóa, giá trị. Tích truy vấn với khóa qua softmax cho trọng số, đầu ra là tổng có trọng số của các giá trị. Số chiều lớn làm tích vô hướng lớn, softmax bão hòa và gradient rất nhỏ; phép chia giữ độ lớn ổn định.

7. **Vì sao phải tách từ trước khi đưa vào PhoBERT?** Dấu cách tiếng Việt tách âm tiết chứ không tách từ. PhoBERT được tiền huấn luyện trên văn bản đã tách bằng RDRSegmenter của VnCoreNLP ("tuyển_dụng"). Bỏ bước này thì đầu vào và các đơn vị con khác với dữ liệu mô hình đã học. Đồ án chưa đo mức giảm điểm nếu bỏ.

8. **Cắt ở 256 token mất gì? Sao không dùng 512?** PhoBERT chỉ có 258 vị trí nên không lên 512 được. Trên train, 41,8% tin bị cắt (CLEAN 30,8%, WARNING 45,5%, SEEDING 56,9%). Do giữ phần đầu, tiêu đề không mất, còn nhóm công ty mất hoàn toàn ở 18,9% và nhóm lương, tuổi ở 26,3% số tin. Chưa thử đổi thứ tự trường hay cắt đầu kết hợp cuối.

9. **Tránh rò rỉ dữ liệu thế nào?** Khử trùng lặp trước khi chia; tin gần trùng chung cụm và cả cụm ở một phần chia, một fold; cột nhãn không vào văn bản; cấu hình chọn bằng cross-validation trên train; validation mỗi mô hình dự đoán một lần và không dùng để đổi cấu hình; test giữ nguyên.

10. **Hai lớp khó thì sao? Vì sao WARNING lại kém trên validation?** SEEDING: PhoBERT cao hơn cả trên cross-validation (0,6679 so với 0,5778) và validation (0,6556 so với 0,6166). WARNING: cao hơn một ít trên cross-validation (0,6321 so với 0,6081) nhưng thấp hơn trên validation (0,6106 so với 0,6239); mô hình gộp đoán đúng 50,8% tin WARNING so với 57,0%, nhiều tin bị chuyển sang SEEDING. Nguyên nhân chưa kiểm chứng. Cắt mất trường công ty và lương là một giả thuyết, chưa phải kết luận. F1 từng lớp không có KTC.

11. **PhoBERT có overfit không? Vì sao vẫn giữ 4 epoch?** Có dấu hiệu. Chạy lại cross-validation có đo trên phần huấn luyện: Macro F1 train tăng từ 0,6480 (epoch 1) lên 0,8090 (epoch 4), fold giữ lại chỉ từ 0,6288 lên 0,6894; khoảng cách tăng từ 0,0192 lên 0,1196. Epoch 4 hơn epoch 3 chỉ +0,0001 trên fold giữ lại, còn loss giữ lại tăng ở cả 5 fold. Lần cross-validation đầu cho epoch 4 (0,6921) hơn epoch 3 (0,6824), nên luật đã đăng ký chọn 4 epoch; lần chạy lại chỉ để vẽ đường học, không để chọn lại. Cấu hình đã đóng băng trước khi mở test, đổi sau đó là chọn theo kết quả.

12. **Train in-sample 0,8064 mà test 0,6921, khoảng cách đó nói gì?** Đo bằng checkpoint seed 42 trên chính tập huấn luyện. Khoảng cách train − test của PhoBERT nhỏ nhất trong ba mô hình (LR 0,8542 → 0,6316, SVM 0,9572 → 0,6121), nhưng vẫn là dấu hiệu quá khớp. Một phần khoảng cách có thể do nhãn nhiễu; nhóm chưa tách được. Test bằng đúng điểm cross-validation (0,6921) là trùng hợp, chỉ cho thấy cross-validation không quá lạc quan so với test.

Ghi chú: số lấy từ mục 4.2, 5.2, 6.1, 6.4, 7, 7.1 và phần ảnh dựng ở 5.4 của báo cáo tiến độ 2 (`reports/progress2/sections/`), đối chiếu với `facts.yaml`.
