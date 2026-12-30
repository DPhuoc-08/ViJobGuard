# Dữ liệu, hiệu chuẩn, ngưỡng rà soát, độ tin cậy nhãn, app: ghi chú vấn đáp (Phước)

Bản v4 (CN 27/12/2026), cho buổi vấn đáp CN 03/01/2027. Bản v4 sửa phần app: app phục vụ `b8_lr`, không phải `b8_lr_mix`. Bản v3 thêm kết quả test, mô hình của app, ngưỡng của mô hình đó, lớp giải thích, hai phép thử về cắt văn bản, và kết quả RQ2 (cập nhật T2 21/12). Tên file nguồn theo dàn ý cũ của BC2, nên mở bằng liên kết.

**Ba câu phải nói đúng:**
1. PhoBERT là mô hình được chọn cho bài toán, có điểm test 0,6921. App dùng mô hình khác là `b8_lr`; ở dạng bài đăng, điểm test của nó chỉ là 0,5488. Đừng lấy 0,6921 để nói về app.
2. Theo luật đặt trước, bản được chọn cho app là `b8_lr_mix`, nhưng app **phục vụ `b8_lr`** vì bản trộn chưa có ngưỡng OCR. Đây là chỗ lệch so với luật, nên tự nói ra trước khi thầy hỏi.
3. Khoảng tin cậy chứa 0 thì nói "chưa có bằng chứng khác biệt", không nói "bằng nhau".

## Giải thích phần phụ trách

**Từ dùng nhiều lần.**
- *Macro F1:* trung bình F1 của ba lớp, mỗi lớp trọng số như nhau.
- *Validation (val):* 1.000 tin, mỗi cấu hình đã chọn chạy một lần. *Test:* 1.988 tin, mở một lần.
- *OOF (dự đoán ngoài fold):* xác suất của mỗi tin train do mô hình không học tin đó đưa ra.
- *KTC:* khoảng tin cậy 95% bằng bootstrap, tức lấy mẫu lại các tin 1.000 lần. So hai mô hình thì lấy mẫu ghép cặp trên cùng tin.
- *Ba dạng đầu vào:* có cấu trúc (đủ trường, trường thiếu ghi "(trống)"); trang tuyển dụng (`page`, bỏ các dòng trống); bài đăng (`post`, chỉ tiêu đề và mô tả).

**Dữ liệu.** Bộ v2 có 11.425 tin: 8.437 train, 1.000 val, 1.988 test. Bộ chia gốc bị rò rỉ: 17,0% tin val và 17,6% tin test có tin gần trùng trong train (cosine ≥ 0,7). Nhóm bỏ các tin này khỏi val và test, gom tin gần trùng thành cụm rồi chia 5 fold theo cụm. 35,1% cặp gần trùng mang nhãn khác nhau; đây là lý do làm phần độ tin cậy nhãn. Nguồn: [Chia dữ liệu](../../reports/progress2/sections/2_1_data_split.md), [findings](../../reports/progress1/findings.md).

**Lý thuyết TF-IDF, LR, SVM** (Phước viết, [nguồn](../../reports/progress2/sections/2_1_tfidf_linear.md)). TF-IDF cho trọng số cao với cụm âm tiết hay gặp trong một tin nhưng hiếm trong cả tập. LR và SVM cùng dùng đặc trưng này và điều chuẩn L2, nhưng khác ở bốn điểm: hàm mất mát (logarit so với hinge bình phương), cách xử lý ba lớp (một softmax chung so với ba bộ một-chống-phần-còn-lại), cách có xác suất (trực tiếp so với thêm bước Platt) và trọng số lớp (LR cân bằng, SVM không đặt). Vì vậy chênh lệch giữa hai mô hình không chỉ do hàm mất mát. Từ vựng học lại trong từng fold. Khi so Macro F1 giữa các mô hình trên CV, nhóm chỉ báo trung bình, độ lệch chuẩn và số fold cùng dấu. Phần ngưỡng rà soát có báo KTC theo tin trên OOF; khoảng này có thể hẹp hơn thực tế vì train có tin gần trùng.

**Chọn mô hình cho bài toán.** Luật có trước khi chạy val cho SVM và PhoBERT: lấy ứng viên có Macro F1 val cao nhất; nếu KTC của hiệu số với ứng viên rẻ hơn kế tiếp chứa 0 thì chọn theo độ trễ và bộ nhớ. PhoBERT seed 42 đạt 0,6892, hiệu số với SVM là +0,0528 [+0,0218; +0,0834], nên được chọn. So với LR thì kết luận phụ thuộc seed: seed 42 có KTC không chứa 0, còn mô hình gộp ba seed là +0,0280 [−0,0015; +0,0581], chứa 0. Nguồn: [Chọn mô hình](../../reports/progress2/sections/7_model_selection.md).

**Kết quả test.** Mở một lần ngày 11/12/2026 cho ba mô hình đã đóng băng, sau khi đã chọn xong. Nguồn: [bảng test](../../reports/progress2/figures/B18_compare_test.md).

| Mô hình | Macro F1 [KTC 95%] | Hiệu số so với LR [KTC 95%] | `page` / `post` |
|---|---|---|---|
| TF-IDF + LR | 0,6316 [0,6084; 0,6532] | – | 0,6111 / 0,5488 |
| TF-IDF + SVM | 0,6121 [0,5896; 0,6328] | −0,0194 [−0,0338; −0,0040] | 0,5859 / 0,5691 |
| PhoBERT seed 42 | 0,6921 [0,6706; 0,7132] | +0,0606 [+0,0398; +0,0822] | 0,6361 / 0,5946 |

- Các dự đoán đăng ký trước đều đúng: mỗi điểm test nằm trong KTC val của chính mô hình đó, thứ tự ba mô hình ở dạng có cấu trúc giữ nguyên, `page` và `post` thấp hơn dạng có cấu trúc.
- Điểm yếu: PhoBERT chỉ nhận ra 52,0% tin WARNING; 176 tin WARNING bị đoán thành CLEAN.

**P1: hiệu chuẩn và ngưỡng rà soát** (cam kết trong đề cương).
- *Hiệu chuẩn* là chỉnh để xác suất khớp với tỉ lệ đoán đúng. Nhóm dùng temperature scaling, $p=\mathrm{softmax}(z/T)$, với một tham số $T$ học trên OOF. LR có $T$ = 0,761 (thiếu tự tin), SVM 0,861, PhoBERT 1,429 (quá tự tin).
- *ECE*: chia độ chắc thành 15 khoảng đều, ở mỗi khoảng lấy trị tuyệt đối của hiệu giữa độ chắc trung bình và tỉ lệ đúng, rồi lấy trung bình có trọng số theo số tin. Trên OOF, tính chéo theo fold, ECE của LR từ 0,0633 xuống 0,0174, của PhoBERT từ 0,1050 xuống 0,0312.
- *Ngưỡng $\tau$:* độ chắc là xác suất lớn nhất sau hiệu chuẩn. $\tau$ là phân vị 20% của độ chắc trên OOF, vì ngân sách rà soát đặt trước là 20%. Tin có độ chắc dưới $\tau$ thì khuyến nghị người dùng xem lại.
- *Trên test*, dùng nguyên $T$ và $\tau$ cũ ([bảng ngưỡng trên test](../../reports/progress2/figures/P1_test.md)):

| Mô hình | Tỉ lệ rà | Macro F1 toàn bộ → giữ lại | Hiệu số [KTC 95%] | ECE trước → sau |
|---|---|---|---|---|
| LR | 19,4% | 0,6316 → 0,6780 | +0,0464 [+0,0349; +0,0577] | 0,0702 → 0,0285 |
| SVM | 19,3% | 0,6121 → 0,6647 | +0,0526 [+0,0392; +0,0651] | 0,0446 → 0,0190 |
| PhoBERT | 21,2% | 0,6921 → 0,7561 | +0,0640 [+0,0512; +0,0775] | 0,1078 → 0,0347 |

- Cả ba cao hơn mốc bỏ ngẫu nhiên cùng số tin. Val cho cùng chiều: PhoBERT +0,0644 [+0,0445; +0,0846].
- Điểm yếu: ở dạng `post`, tỉ lệ rà lên 31,5–34,8%. Riêng LR ở `post`, ECE tăng sau hiệu chuẩn (0,0302 → 0,0371).

**P2: độ tin cậy nhãn** (confident learning, Northcutt 2021). Với mỗi lớp, ngưỡng là xác suất trung bình của lớp đó trên các tin mang nhãn đó. Trong các lớp có xác suất đạt ngưỡng của chính lớp đó, lớp có xác suất cao nhất là nhãn gợi ý. Tin bị gắn cờ khi nhãn gợi ý khác nhãn gốc; không lớp nào đạt ngưỡng thì không gắn cờ. Nguồn: [bảng chất lượng nhãn](../../reports/progress2/figures/B23_label_quality.md).
- LR gắn cờ 1.672 tin (19,8%), PhoBERT 1.732 tin (20,5%), trùng nhau 942 tin.
- Cặp WARNING↔SEEDING chỉ chiếm khoảng 31% số cờ, nên dự đoán "ít nhất một nửa" **sai**. Hướng đông nhất là WARNING → CLEAN.
- Phước đọc mù 50 tin bị LR gắn cờ: 31 tin (62,0% [48,2%; 74,1%]) khác nhãn gốc.
- Chỉ gắn cờ, không xóa tin, không huấn luyện lại.
- Bằng chứng tự gán tay: `data/interim/p2_blind.csv` trên máy Phước, không commit vì chứa nội dung tin. [Phước chuẩn bị cách chứng minh, ví dụ lịch sử sửa file.]

**Mô hình của app: luật chọn `b8_lr_mix`, app phục vụ `b8_lr`.** Bản trộn dùng cùng cấu hình với `b8_lr` (TF-IDF + LR), nhưng mỗi tin train xuất hiện ba lần, ở ba dạng. Lý do trộn: app nhận văn bản tự do. Lý do dùng LR: tốn ít bộ nhớ khi chạy cùng OCR trên CPU. PhoBERT vẫn chạy được trên CPU, nên đừng nói PhoBERT "không chạy được".
- *Luật ghi trước khi chạy:* chọn bản trộn nếu hiệu số trung bình dương ở cả `page` và `post`, mỗi dạng kém ở tối đa 1/5 fold, và dạng có cấu trúc giảm không quá 0,01.

| Dạng (5-fold CV) | `b8_lr` | `b8_lr_mix` | Hiệu số | Số fold kém |
|---|---|---|---|---|
| Có cấu trúc | 0,6336 | 0,6283 | −0,0053 ± 0,0078 | 3/5 |
| `page` | 0,6152 | 0,6287 | +0,0135 ± 0,0082 | 0/5 |
| `post` | 0,5665 | 0,5936 | +0,0271 ± 0,0103 | 0/5 |

- *Val một lần, dạng có cấu trúc:* 0,6503 [0,6186; 0,6814]; hiệu số với `b8_lr` là −0,0045 [−0,0191; +0,0100], chứa 0.
- *Chỗ lệch so với luật:* app vẫn phục vụ `b8_lr`, vì bản trộn chưa có ngưỡng OCR riêng khi tới hạn triển khai. Đưa bản trộn lên thì chức năng đọc ảnh báo lỗi; mượn ngưỡng của `b8_lr` thì trái với cách chọn ngưỡng. Cái giá là phần chênh ở hai dòng `page` và `post` trong bảng trên.
- *Điểm test của `b8_lr`:* 0,6316 ở dạng có cấu trúc, 0,6111 ở `page`, 0,5488 ở `post`. Văn bản người dùng gần với hai dạng sau hơn. Bản trộn *không có điểm test*, vì test đã mở ngày 11/12, còn bản trộn huấn luyện ngày 13/12.
- *Ngưỡng app đang dùng (`b8_lr`):* $T$ = 0,761 và $\tau$ = 0,4928, chọn trên OOF dạng có cấu trúc. Vì vậy trên test, tỉ lệ rà là 19,4% ở dạng có cấu trúc nhưng 34,8% ở `post`. Ngưỡng OCR của `b8_lr` là 0,8914.
- *Ngưỡng riêng của bản trộn (app chưa dùng):* $T$ = 0,98754 và $\tau$ = 0,481113, chọn trên OOF gộp `page` và `post`. $T$ gần 1 nên hiệu chuẩn hầu như không đổi gì; tác dụng đến từ $\tau$. Đánh giá chéo theo fold: `page` rà 18,4%, hiệu số +0,0466; `post` rà 21,6%, +0,0505; cả hai tăng ở 5/5 fold. Trên val: rà 16,9%, +0,0284 [+0,0139; +0,0417].

Nguồn: [CV](../../reports/progress2/figures/A2_app_model_cv.md), [val](../../reports/progress2/figures/A2_val.md), [ngưỡng](../../reports/progress2/figures/P1_mix_evaluate.md), [bản nháp mục 8.1](../../reports/final/sections/latex/8_1_kien_truc_ung_dung.tex).

**App.** FastAPI và giao diện Gradio, đóng gói Docker. Người dùng dán văn bản, hoặc tải ảnh để OCR, sửa bản chép rồi mới bấm phân loại.
- *Nơi chạy:* bản có OCR ở Azure Container Apps, 2 vCPU, 4 GiB, từ 0 đến 1 bản chạy, tức là tự tắt khi không có ai dùng. Bản chỉ có văn bản ở Render.
- *Trạng thái:* bản cuối trên Azure (28/12) phục vụ `b8_lr` xuất từ file đóng băng đã chấm test. `/health` trả `model_sha256` = `a8de08dc…bab0`; `/explain` và `/ocr` đã chạy. Render cùng ngày cũng đã lên mã mới, trả cùng `model_sha256`, `/explain` đã chạy; bản này không cài OCR nên `/ocr` báo không sẵn sàng.
- *Số đo ngày 19/12, từ máy Phước, với `b8_lr`:* đánh thức từ trạng thái tắt 13,2 giây; ngày 20/12 đo lại được 13,1 giây và 11,7 giây (mỗi lần đo một lượt, số cuối do Hiệp đo). Phân loại văn bản: trung vị 0,139 giây, phân vị 95 là 0,202 giây (40 lượt tuần tự). Đọc ảnh: 7,9–35,6 giây (4 ảnh, 7 lượt). Bộ nhớ cao nhất khoảng 1,55 GB.
- *Số đo bản cuối (mục 9.2):* đánh thức 17,64 giây (29/12, một lượt, từ máy Phước). Phân loại văn bản trên Azure: trung vị 55–84 ms, phân vị 95 là 80–172 ms tùy độ dài. Ảnh mẫu ba dòng chữ: trung vị khoảng 2,5 giây; ảnh tin thật lâu hơn. Bộ nhớ cao nhất 1,50 GB khi gửi ba ảnh cùng lúc. Đủ 18/18 ca kiểm biên (28/12).
- *Riêng tư:* app không ghi nội dung vào log. Ảnh tải qua giao diện nằm tạm trên đĩa, bị xóa ngay sau khi đọc vào bộ nhớ; ảnh bị bỏ dở được xóa sau khoảng 15 phút.
- *Trọng số:* để ở kho riêng tư trên Hugging Face, vì từ vựng TF-IDF lấy từ tin ViReCAX. App so mã SHA-256 trước khi nạp.

**Lớp giải thích** ([code](../../app/explain.py), [bảng khuyến nghị](../../docs/explanation_advice.md)). Đây là luật từ khóa, chạy tách khỏi mô hình. Nó tìm 10 nhóm dấu hiệu, ví dụ đòi phí hay giữ giấy tờ gốc, rồi hiện câu trích từ chính văn bản người dùng, một lời khuyên và nguồn. Nó không đổi nhãn và **không giải thích vì sao mô hình chọn nhãn**. Hai lỗi đã sửa, đếm trên train dạng `page`:
- Luật đòi phí bắt nhầm "ko thu phí" và "khách đặt cọc": từ 120 còn 70 tin ([bảng tần suất](../../reports/final/tables/explain_rates.md)).
- Luật thiếu tên công ty bỏ sót vì nhầm "quận", "quản lý" với "quán": từ 19 lên 265 tin, cả 265 đều trống trường công ty.

**Phần văn bản PhoBERT bị cắt.** PhoBERT đọc tối đa 256 token; 41,8% tin train dài hơn mức này.
- *Mất gì* ([bảng câu rủi ro bị cắt](../../reports/progress2/figures/B10d_risk_after_cut.md)): 4,8% tin có ít nhất một câu rủi ro bị cắt hẳn; WARNING 8,6%, SEEDING 5,0%, CLEAN 1,8%.
- *Cắt cách khác thì sao* ([bảng so cách cắt](../../reports/progress2/figures/P0_truncation.md)): thử trên TF-IDF + LR, 5-fold CV. Cắt như PhoBERT làm giảm 0,0096 so với không cắt, thấp hơn ở 5/5 fold. Giữ đầu và cuối còn thấp thêm 0,0145, cũng 5/5 fold. Đưa công ty, lương lên trước rồi cắt: −0,0048 ± 0,0091, cao hơn ở 2/5 fold.
- Hai trong bốn dự đoán đăng ký trước **sai**: nhóm đoán hai cách sau sẽ cho điểm cao hơn. Cách cắt giữ nguyên.

**QA.** Script kiểm các số trong báo cáo có nguồn (bỏ qua số nguyên từ 10 trở xuống và số dạng năm), mỗi cấu hình chạy val tối đa một lần, và dòng đăng ký được commit trước kết quả. Nó không bắt được số bị thay bằng một số hợp lệ khác; phần này do người chấm đối chiếu.

## Câu hỏi dự kiến

### Kết quả và cách kết luận

1. **Mô hình của bạn có hơn baseline không?** Trên test có cấu trúc thì có: PhoBERT seed 42 cao hơn LR 0,0606 Macro F1, KTC [+0,0398; +0,0822] không chứa 0. Kết luận này chỉ cho một seed. Trên val, mô hình gộp ba seed có KTC chứa 0, nên ở đó chưa có bằng chứng khác biệt.

2. **KTC chứa 0 nghĩa là hai mô hình bằng nhau?** Không. Nghĩa là dữ liệu chưa đủ để nói bên nào cao hơn. Ví dụ `b8_lr_mix` và `b8_lr` trên val: −0,0045 [−0,0191; +0,0100]. Bản trộn có thể thấp hơn tới khoảng 0,02 hoặc cao hơn 0,01. Muốn nói "tương đương" thì phải đặt trước một mức chênh chấp nhận được, nhóm không làm việc đó.

3. **RQ2 trả lời thế nào?** Chưa có bằng chứng đặc trưng rủi ro bổ sung giá trị cho PhoBERT. Luật đặt trước cần hai điều kiện, cả hai đều không đạt: hiệu CV dương ở 0/5 fold (0,6869 so với 0,6921, cần ít nhất 4/5), và KTC của hiệu ensemble trên val chứa 0 (+0,0006 [−0,0134; +0,0149]). Mình không nói đặc trưng vô ích hay hai mô hình bằng nhau, vì KTC vẫn cho phép chênh khoảng 0,01 theo cả hai chiều. Có đối chứng cùng kiến trúc với mọi đặc trưng bằng 0: hiệu trung bình −0,0000, dao động từ −0,0155 đến +0,0207 theo fold. Nguồn: [bảng kết quả RQ2](../../reports/progress2/figures/B20_hybrid.md).

4. **Sao RQ2 chạy muộn và không có số test?** Mô hình không kịp trước hạn chốt danh sách đóng băng, nên BC2 không có số. Nhóm chạy từ tối 20/12, theo luật kết luận đã đăng ký từ trước. Lúc đó test đã mở (11/12), nên chỉ đọc CV và val, val đọc một lần. Kết quả không đổi mô hình đã chọn: seed 42 của mô hình kết hợp đạt 0,6844 trên val, PhoBERT đạt 0,6892.

5. **Làm sao biết nhóm không chọn theo test?** Danh sách mô hình và mã băm trọng số được chốt trước. Code khóa test chỉ cho mở một lần, ngày 11/12. Các phép đo sau đó đọc lại xác suất đã lưu. Khóa này chặn lỡ tay, không chặn được người cố ý sửa code; phần còn lại dựa vào lịch sử commit.

6. **Seed 42 có điểm val cao nhất trong ba seed. Có phải chọn seed đẹp nhất không?** Không. Seed 42 được ghi làm đại diện trước khi chạy val, và là seed duy nhất có OOF để học $T$, $\tau$. Mô hình gộp không có OOF nên không phải ứng viên. Nhưng điểm yếu là thật: seed 43 chỉ đạt 0,6634, hiệu số với LR là +0,0086 [−0,0210; +0,0412], chứa 0.

7. **Macro F1 0,69 có dùng được không?** Dùng để gợi ý thì được, để kết luận thì không. PhoBERT bỏ sót gần một nửa tin WARNING trên test, nên nhãn CLEAN không có nghĩa là tin an toàn. App ghi rõ kết quả chỉ để tham khảo.

### Hiệu chuẩn và ngưỡng

8. **Vì sao dùng temperature scaling?** Nó chỉ có một tham số nên khó quá khớp, áp thẳng được cho ba lớp, và không đổi nhãn dự đoán nên Macro F1 giữ nguyên. Isotonic nhiều bậc tự do hơn, dễ quá khớp hơn khi ít dữ liệu.

9. **Vì sao LR có $T$ < 1 còn PhoBERT có $T$ > 1?** PhoBERT là mạng sâu, thường quá tự tin (Guo 2017), nên cần làm phẳng xác suất. Với LR, mình đoán do điều chuẩn L2 và trọng số lớp cân bằng. Phần LR chưa được kiểm bằng thí nghiệm.

10. **Bỏ 20% tin thì điểm tăng là đương nhiên?** Không. Bỏ ngẫu nhiên cùng số tin thì PhoBERT trên test vẫn ở 0,6921. Bỏ theo độ chắc thì lên 0,7561. Nhưng 0,7561 chỉ đúng cho phần giữ lại, không phải chất lượng trên mọi tin.

11. **Vì sao chọn $\tau$ trên OOF, không chọn trên val?** Chọn trên val rồi báo số trên val thì số bị lạc quan. Điểm yếu là OOF đến từ năm mô hình fold, còn khi dùng là mô hình học toàn bộ train. Tỉ lệ rà của PhoBERT trên val là 22,9%, lệch khỏi 20%, nên giả định hai bên giống nhau chỉ gần đúng.

12. **App đang dùng ngưỡng nào, có hợp với văn bản người dùng không?** Ngưỡng của `b8_lr`, chọn trên dạng có cấu trúc với ngân sách rà 20%. Nó chưa hợp với tin ngắn: ở dạng `post`, tỉ lệ rà lên 33,8% trên OOF và 34,8% trên test. Người dán tin ngắn sẽ gặp lời nhắc xem lại nhiều hơn dự tính. Ngưỡng của `b8_lr_mix` chọn trên `page` và `post` nên gần 20% hơn, nhưng không mượn được: hai mô hình cho xác suất khác nhau, $T$ là 0,761 và 0,98754. Điểm yếu: chưa ngưỡng nào được thử trên văn bản người dùng thật hay văn bản OCR.

### Nhãn

13. **62% tin đọc tay khác nhãn gốc, vậy 62% nhãn sai?** Không. 50 tin này lấy từ tập bị gắn cờ, không phải mẫu ngẫu nhiên. Chỉ một người đọc, biết trước mẫu đến từ tập cờ, và không có mẫu đối chứng. Người đọc còn gán SEEDING 46,0%, trong khi train có 23,9%. Chỉ nói được: trong tin bị cờ, nhãn gốc thường đáng ngờ.

14. **Sao không bỏ tin bị cờ rồi huấn luyện lại?** Vì chưa có nhãn độc lập xác nhận cờ đúng. Cờ có thể là lỗi của mô hình, nhất là hướng WARNING → CLEAN, khi CLEAN là lớp đông nhất. Bỏ các tin đó có thể chỉ làm dữ liệu dễ hơn theo ý mô hình.

### App

15. **PhoBERT điểm cao nhất, sao app dùng TF-IDF?** Đây là đánh đổi lấy chi phí chạy, không phải vì PhoBERT không chạy được trên CPU. Cái giá là có thật: trên CV ở dạng `post`, PhoBERT đạt 0,6130, còn `b8_lr` mà app phục vụ đạt 0,5665 (so sánh mô tả, chưa kiểm định). Thêm một lý do: trên 300 ảnh thật, OCR làm PhoBERT đổi nhãn 21,0% số ảnh, `b8_lr` 10,0% (cũng là so sánh mô tả). Về chi phí trên CPU: PhoBERT cần khoảng 2,5 GB bộ nhớ và 156 ms mỗi văn bản, LR cần 165 MB và 2,1 ms. Điểm yếu: nhóm chưa đo PhoBERT chạy cùng OCR trong mức 4 GiB, và chưa thử PhoBERT học trộn ba dạng.

16. **Luật chọn `b8_lr_mix`, sao app lại dùng `b8_lr`? Có phải vì thấy điểm test không?** Không. Bản trộn chưa có ngưỡng OCR riêng khi tới hạn triển khai, nên đưa lên thì mất chức năng đọc ảnh, một yêu cầu của đề tài. Lúc quyết định, nhóm đã biết điểm test của `b8_lr` nhưng không dựa vào điểm đó; bản trộn cũng không có điểm test để so. Cái giá trên CV là thấp hơn trung bình 0,0135 ở `page` và 0,0271 ở `post`. Báo cáo ghi rõ chỗ lệch này. Bước tiếp theo là chọn ngưỡng OCR cho bản trộn rồi mới đổi.

17. **Mức tăng của bản trộn do đâu?** Chưa tách được. Có thể do mô hình đã thấy dạng `page` và `post`. Cũng có thể do mỗi tin lặp ba lần: điều chuẩn yếu đi tương đối, và bộ lọc "từ có trong ít nhất hai văn bản" gần như mất tác dụng.

18. **App đang chạy mô hình nào?** `b8_lr`, xuất từ đúng file đóng băng đã chấm test, không huấn luyện lại. Mã băm ở `/health` là của file xuất nên khác mã trong `freeze_manifest.yaml`; `meta.json` ghi cả hai, và khi xuất, script kiểm xác suất trùng với file gốc. Kiểm ngày 28/12: `/health` trên Azure trả `a8de08dc…bab0`, còn mã trong `freeze_manifest.yaml` là `4d7d868f…1ff9`. Mở lại `/health` trước buổi thi.

19. **Vì sao lần đầu mở app chậm?** App tự tắt khi không ai dùng để tiết kiệm. Lần gọi đầu phải khởi động và nạp mô hình, đo được khoảng 12–18 giây. Trước khi demo, mở `/health` trước. Số đo ít và tuần tự, nhóm chưa đo nhiều người dùng cùng lúc.

20. **Ảnh người dùng có bị lưu không?** Không lưu lâu dài. Ảnh có đi qua máy chủ và nằm tạm trên đĩa trước khi được xóa, nên mình không nói "ảnh không rời máy người dùng". Log chỉ có địa chỉ kết nối, đường dẫn và mã trạng thái.

21. **Lớp giải thích có cho biết vì sao mô hình đoán WARNING không?** Không. Nó là luật riêng, mô hình không dùng. Có thể mô hình đoán CLEAN mà lớp này vẫn nêu dấu hiệu: trên train, 36,3% tin có nhãn CLEAN ở dạng trang và 70,9% ở dạng bài đăng có ít nhất một dấu hiệu (tính theo nhãn gốc, không phải nhãn mô hình đoán). Vì vậy app gọi đó là "Điểm nên tự kiểm tra". Điểm yếu: luật vẫn có thể bắt nhầm, và chưa thử với người dùng thật.

22. **Lời khuyên lấy từ đâu?** Mỗi mục dẫn một nguồn, như Bộ luật Lao động 2019 hoặc cảnh báo của công an tỉnh. Giới hạn được ghi ngay trong bảng: ngưỡng lương 30 triệu đồng là phân vị 95 trên train do nhóm chọn, không phải của cơ quan nào. Các điều luật đã đối chiếu với bản Công báo ngày 21/12. Nguồn chống đỡ không đều: ví dụ khuyến cáo về nhóm kín nói về Telegram, không nói riêng về Zalo, và luật không bắt buộc tin đăng phải ghi lương.

### Cắt văn bản

23. **PhoBERT cắt mất phần cuối, sao không sửa?** Nhóm đã thử hai cách khác trên TF-IDF + LR và không cách nào cho lý do để đổi: giữ đầu và cuối thấp hơn ở 5/5 fold, đổi thứ tự trường chỉ cao hơn ở 2/5 fold. Điểm yếu: đây là chỉ báo trên TF-IDF, chưa chạy lại PhoBERT, nên không kết luận được cho PhoBERT.

24. **Dự đoán đăng ký trước mà sai thì có sao không?** Không, đó là lý do phải đăng ký. Nhóm đoán giữ phần cuối sẽ có lợi; kết quả ngược lại, chủ yếu do F1 của SEEDING giảm từ 0,5157 xuống 0,4769. Nhóm ghi là sai và không đổi cấu hình theo kết quả.

Ghi chú: bản này do Claude soạn nháp. Phước đọc lại và tự nói được từng câu trả lời trước buổi vấn đáp.
