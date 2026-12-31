# PhoBERT, mã huấn luyện mô hình kết hợp và file mô hình của app — ghi chú vấn đáp

## Giải thích phần phụ trách

**Vai của Khang.** Phân tích văn bản, tiền xử lý và huấn luyện PhoBERT (RQ1). Với RQ2, Khang viết mã huấn luyện, gộp fold và báo cáo kết quả, cùng phần lưu và nạp mô hình; Phước phụ trách ma trận đặc trưng và bản đầu của mã kiến trúc ghép (`hybrid.py`), rồi chuẩn bị và chạy RQ2 trên GPU. Với app, Khang viết phần xuất mô hình từ file đóng băng trong `export_model.py`; bản đầu của file này là của Phước. Phước là người xuất file và triển khai bản cuối ngày 28/12.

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

## Mô hình kết hợp (RQ2)

**Câu hỏi.** Thêm đặc trưng rủi ro thủ công vào PhoBERT có làm Macro F1 tăng không?

**Cách ghép.** Nối vectơ 768 chiều của token `<s>` với 35 đặc trưng đã chuẩn hóa, qua một lớp ẩn 256 nút rồi ra ba lớp. PhoBERT được fine-tune cùng phần đầu. Thống kê của đặc trưng chỉ học từ phần huấn luyện của từng fold.

**Luật kết luận, đăng ký ngày 27/11, trước khi chạy.** Phải đạt cả hai điều kiện:

| Điều kiện | Kết quả | Đạt? |
|---|---|---|
| Hiệu số cross-validation dương ở ít nhất 4/5 fold | 0,6869 so với 0,6921; −0,0052 ± 0,0044, dương 0/5 fold | Không |
| KTC 95% của hiệu số trên validation (hai mô hình gộp ba hạt giống) nằm trên 0 | +0,0006 [−0,0134; +0,0149] | Không |

**Kết luận:** chưa có bằng chứng đặc trưng rủi ro bổ sung giá trị cho PhoBERT. Không nói đặc trưng "vô ích", cũng không nói hai mô hình "tương đương".

**Đối chứng.** Cùng kiến trúc nhưng mọi đặc trưng bằng 0 cũng đạt 0,6869. Vì vậy không quy mức giảm 0,0052 cho đặc trưng được.

**Không có số test.** RQ2 chạy từ tối 20/12, sau khi test đã mở ngày 11/12.

Nguồn: mục 6.6 của báo cáo cuối kỳ, [bảng kết quả RQ2](../../reports/progress2/figures/B20_hybrid.md).

## File mô hình của app

**App dùng `b8_lr`** (TF-IDF + LR), không dùng PhoBERT. File được xuất từ đúng file đóng băng đã chấm test, không huấn luyện lại.

| Mã SHA-256 | Là mã của | Đối chiếu với |
|---|---|---|
| `4d7d868f…1ff9` (`source_sha256`) | File đóng băng đã chấm test | `freeze_manifest.yaml` |
| `a8de08dc…bab0` (`sha256`) | File đã xuất, app tải về | `/health` trên Azure và Render |

- *Vì sao hai mã khác nhau:* khi xuất, script bỏ lớp bọc phụ thuộc `src/models/` để app nhận thẳng văn bản. Script kiểm xác suất trùng với file gốc trên văn bản train, lệch không quá 1e-12.
- *Khi khởi động:* app so mã của file với `meta.json`, sai mã thì không chạy.
- *Nơi chạy:* Azure Container Apps là bản chính, có đọc ảnh. Render là bản dự phòng, chỉ nhận văn bản.
- *Chỗ lệch phải tự nói ra:* luật chọn cho app ra bản huấn luyện trộn ba dạng (`b8_lr_mix`). Bản đó chưa có ngưỡng OCR riêng khi tới hạn triển khai, nên nhóm giữ `b8_lr` để còn đọc được ảnh.
- *Điểm test của `b8_lr`:* 0,6316 ở dạng có cấu trúc, 0,6111 ở dạng trang tuyển dụng, 0,5488 ở dạng bài đăng.

Nguồn: mục 8.1, 9.1 và 9.2 của báo cáo cuối kỳ.

## Câu hỏi dự kiến

1. **Vậy PhoBERT có tốt hơn TF-IDF + LR không?** Trên cross-validation, điểm cao hơn ở cả năm fold nhưng không có kiểm định. Trên validation chưa chắc: hạt giống 42 có KTC hiệu số không chứa 0, còn hạt giống 43, 44 và mô hình gộp thì chứa 0. Chứa 0 nghĩa là chưa có bằng chứng khác biệt, không có nghĩa là hai mô hình bằng nhau. Trên test có cấu trúc, hiệu số +0,0606 [+0,0398; +0,0822] không chứa 0, nên với mô hình đã chọn thì PhoBERT cao hơn; test gấp đôi validation nên KTC hẹp hơn.

2. **Hạt giống 42 cho điểm cao nhất, có phải chọn vì thế không?** Không. Đó là hạt giống đã chạy cross-validation theo cấu hình đăng ký trước nên có dự đoán ngoài fold, cần cho hiệu chuẩn và ngưỡng rà soát. Sổ đăng ký cũng ghi nó làm đại diện trước khi chạy validation. Điểm của nó tình cờ cao nhất, nên phải báo cả hai hạt giống còn lại.

3. **Paired bootstrap làm gì? Vì sao không so hai khoảng tin cậy riêng?** Lấy mẫu lại các tin validation 1.000 lần, mỗi lần chấm cả hai mô hình trên cùng các tin rồi tính hiệu số. Hai mô hình đúng sai tương quan nhau, nên xét thẳng hiệu số mới đúng; hai khoảng riêng chồng nhau chưa nói được hiệu số có chứa 0 hay không. Khoảng này chỉ phản ánh việc chọn tin, không phản ánh dao động do hạt giống.

4. **Chênh lệch trên cross-validation rõ như vậy, sao validation lại không chắc?** Validation chỉ có 1.000 tin nên KTC rộng, và hiệu số ở đây (+0,028 đến +0,034 với mô hình gộp và hạt giống 42) nhỏ hơn mức trên cross-validation (+0,0585). Cross-validation còn là nơi chọn cấu hình nên có thể lạc quan. Đồ án chưa tách được mỗi nguyên nhân đóng góp bao nhiêu.

5. **Mô hình gộp là gì? Vì sao nói nó là chỗ lệch?** Trung bình xác suất của ba hạt giống rồi lấy lớp lớn nhất. Nó không nằm trong phân tích đã đăng ký và được quyết định sau khi đã thấy số validation, nên phải báo cạnh phân tích đã đăng ký chứ không thay thế. Gộp thường cho điểm cao hơn trung bình các thành phần, nên phần chênh đó không phải phát hiện.

6. **Self-attention hoạt động thế nào, vì sao chia cho căn bậc hai của số chiều khóa?** Mỗi token có truy vấn, khóa, giá trị. Tích truy vấn với khóa qua softmax cho trọng số, đầu ra là tổng có trọng số của các giá trị. Số chiều lớn làm tích vô hướng lớn, softmax bão hòa và gradient rất nhỏ; phép chia giữ độ lớn ổn định.

7. **Vì sao phải tách từ trước khi đưa vào PhoBERT?** Dấu cách tiếng Việt tách âm tiết chứ không tách từ. PhoBERT được tiền huấn luyện trên văn bản đã tách bằng RDRSegmenter của VnCoreNLP ("tuyển_dụng"). Bỏ bước này thì đầu vào và các đơn vị con khác với dữ liệu mô hình đã học. Đồ án chưa đo mức giảm điểm nếu bỏ.

8. **Cắt ở 256 token mất gì? Sao không dùng 512?** PhoBERT chỉ có 258 vị trí nên không lên 512 được. Trên train, 41,8% tin bị cắt (CLEAN 30,8%, WARNING 45,5%, SEEDING 56,9%). Do giữ phần đầu, tiêu đề không mất, còn nhóm công ty mất hoàn toàn ở 18,9% và nhóm lương, tuổi ở 26,3% số tin. Chưa thử cách cắt khác trên PhoBERT. Có thử trên TF-IDF + LR bằng 5-fold cross-validation: chỉ giữ phần đầu làm giảm 0,0096 so với không cắt (thấp hơn ở 5/5 fold); giữ đầu và cuối thấp hơn giữ đầu 0,0145 (5/5 fold); đưa công ty, lương lên trước cho hiệu số −0,0048 ± 0,0091 (cao hơn ở 2/5 fold). Kết quả này không cho biết cách cắt nào tốt nhất với PhoBERT ([bảng so cách cắt](../../reports/progress2/figures/P0_truncation.md)).

9. **Tránh rò rỉ dữ liệu thế nào?** Khử trùng lặp trước khi chia; tin gần trùng chung cụm và cả cụm ở một phần chia, một fold; cột nhãn không vào văn bản; cấu hình chọn bằng cross-validation trên train; validation mỗi mô hình dự đoán một lần và không dùng để đổi cấu hình; test giữ nguyên.

10. **Hai lớp khó thì sao? Vì sao WARNING lại kém trên validation?** SEEDING: PhoBERT cao hơn cả trên cross-validation (0,6679 so với 0,5778) và validation (0,6556 so với 0,6166). WARNING: cao hơn một ít trên cross-validation (0,6321 so với 0,6081) nhưng thấp hơn trên validation (0,6106 so với 0,6239); mô hình gộp đoán đúng 50,8% tin WARNING so với 57,0%, nhiều tin bị chuyển sang SEEDING. Nguyên nhân chưa kiểm chứng. Cắt mất trường công ty và lương là một giả thuyết, chưa phải kết luận. F1 từng lớp không có KTC.

11. **PhoBERT có overfit không? Vì sao vẫn giữ 4 epoch?** Có dấu hiệu. Chạy lại cross-validation có đo trên phần huấn luyện: Macro F1 train tăng từ 0,6480 (epoch 1) lên 0,8090 (epoch 4), fold giữ lại chỉ từ 0,6288 lên 0,6894; khoảng cách tăng từ 0,0192 lên 0,1196. Epoch 4 hơn epoch 3 chỉ +0,0001 trên fold giữ lại, còn loss giữ lại tăng ở cả 5 fold. Lần cross-validation đầu cho epoch 4 (0,6921) hơn epoch 3 (0,6824), nên luật đã đăng ký chọn 4 epoch; lần chạy lại chỉ để vẽ đường học, không để chọn lại. Cấu hình đã đóng băng trước khi mở test, đổi sau đó là chọn theo kết quả.

12. **Train in-sample 0,8064 mà test 0,6921, khoảng cách đó nói gì?** Đo bằng checkpoint seed 42 trên chính tập huấn luyện. Khoảng cách train − test của PhoBERT nhỏ nhất trong ba mô hình (LR 0,8542 → 0,6316, SVM 0,9572 → 0,6121), nhưng vẫn là dấu hiệu quá khớp. Một phần khoảng cách có thể do nhãn nhiễu; nhóm chưa tách được. Test bằng đúng điểm cross-validation (0,6921) là trùng hợp, chỉ cho thấy cross-validation không quá lạc quan so với test.

13. **Điểm của mô hình kết hợp thấp hơn, vậy đặc trưng rủi ro có hại?** Không kết luận được. Bản đối chứng có mọi đặc trưng bằng 0 cũng thấp hơn PhoBERT trung bình 0,0052. Giữa bản đủ đặc trưng và đối chứng, hiệu số trung bình gần 0 và chỉ dương ở 2/5 fold. Độ dao động giữa các fold quá lớn để loại trừ một tác dụng nhỏ theo cả hai chiều.

14. **Vậy PhoBERT và mô hình kết hợp tương đương?** Cũng không nói vậy. KTC [−0,0134; +0,0149] còn chứa cả mức giảm lẫn mức tăng hơn 0,01, và nhóm không đặt trước mức chênh nào được coi là tương đương.

15. **PhoBERT điểm cao hơn, sao app không dùng?** Vì bộ nhớ và chi phí, không phải vì PhoBERT không chạy được trên CPU. Đo riêng từng mô hình trên CPU máy cá nhân, PhoBERT cần tới 2.538 MB và 156 ms mỗi văn bản, LR cần 165 MB và 2,1 ms. App còn phải chạy OCR trong cùng dịch vụ. Nhóm chưa đo PhoBERT chạy cùng OCR.

16. **Làm sao biết app đang chạy đúng mô hình trong báo cáo?** Mở `/health`, so `model_sha256` với `a8de08dc…bab0`. Trong `meta.json`, `source_sha256` phải khớp `freeze_manifest.yaml`. Không xuất lại file: mỗi lần xuất cho một mã khác, nên mã ở `/health` sẽ lệch với báo cáo.

Ghi chú: số lấy từ mục 4.2, 5.2, 6.1, 6.4, 7, 7.1 và phần ảnh dựng ở 5.4 của báo cáo tiến độ 2 (`reports/progress2/sections/`), đối chiếu với `facts.yaml`. Phần RQ2, app và cách cắt lấy từ báo cáo cuối kỳ (`reports/final/sections/latex/`) và các bảng đã dẫn.
