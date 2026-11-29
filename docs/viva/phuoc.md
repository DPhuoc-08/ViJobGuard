# Hiệu chuẩn, ngưỡng rà soát, độ tin cậy nhãn, dạng đầu vào, chọn mô hình, app: ghi chú vấn đáp (Phước)

Số liệu lấy từ mục 2.1, 2.5, 5.5, 5.6, 5.7, 7 của BC2 và `reports/progress2/registry.csv` (P1, P1b, P1c, P2). Bản v2 (CN 29/11) thêm SVM, lý thuyết 2.1 và 2.5, và mục chọn mô hình.

## Giải thích phần phụ trách

**Dữ liệu (BC1).** Bộ v2: 11.425 tin, chia 8.437 train / 1.000 val / 1.988 test. Bộ chia gốc rò rỉ: 17,0% tin val và 17,6% tin test có tin gần trùng (cosine ≥ 0,7) trong train. Bộ v2 bỏ các tin này khỏi val/test, gom tin gần trùng thành cụm (`cluster_id`) rồi chia 5-fold theo cụm. Nếu không làm vậy, CV đo cả khả năng "nhớ" tin đăng lại. 35,1% cặp gần trùng mang nhãn khác nhau. Đây là điểm xuất phát của P2.

**P1: hiệu chuẩn và ngưỡng rà soát** (cam kết ở mục 5 của proposal: dự đoán chưa đủ chắc thì khuyến nghị rà soát thủ công).
- *Hiệu chuẩn:* temperature scaling, $p = \mathrm{softmax}(z/T)$. Mỗi mô hình có một tham số $T$, fit bằng NLL trên OOF của train. Với LR, $z$ là log-xác suất. Đo bằng ECE top-label 15 bin, $\mathrm{ECE} = \sum_b \frac{|B_b|}{n}\,|\mathrm{acc}(B_b) - \mathrm{conf}(B_b)|$, kèm NLL và Brier. Khi đo ECE "sau" thì dùng cross-fitting: fit $T$ trên 4 fold, đo trên fold còn lại, để không đo trên chính dữ liệu đã fit.
- *Kết quả:* LR có $T$ = 0,761 (thiếu tự tin), PhoBERT có $T$ = 1,429 (tự tin quá mức, khớp Guo 2017). ECE của LR từ 0,0633 xuống 0,0174, của PhoBERT từ 0,1050 xuống 0,0312. SVM có ECE trước hiệu chuẩn thấp nhất (0,0417), có thể vì xác suất của nó đã qua sigmoid (Platt) trong lúc huấn luyện; $T$ = 0,861, ECE sau 0,0135.
- *Ngưỡng:* điểm độ chắc là MSP (xác suất lớn nhất) sau hiệu chuẩn. Ngân sách rà soát là 20%, nên $\tau$ là phân vị 20% của MSP trên OOF (LR 0,4928, PhoBERT 0,5869, SVM 0,5050). Tin có MSP < $\tau$ được khuyến nghị rà soát.
- *Trên val (một lần, đọc file dự đoán đã có):*
  - LR chuyển rà 17,9%; Macro F1 phần giữ lại 0,6548 → 0,6965, hiệu số +0,0417 [+0,0271; +0,0578].
  - PhoBERT chuyển rà 22,9%; 0,6892 → 0,7536, hiệu số +0,0644 [+0,0445; +0,0846].
  - SVM chuyển rà 20,6%; 0,6364 → 0,6927, hiệu số +0,0564 [+0,0364; +0,0758].
  - Mốc bỏ ngẫu nhiên cùng số tin giữ Macro F1 gần như nguyên (0,6546 và 0,6892). Vậy phần tăng đến từ thứ tự độ chắc, không phải từ việc giữ ít tin hơn.
- *Đường rủi ro–độ phủ:* AURC của PhoBERT 0,1578, của LR 0,2199, của SVM 0,2116. Chưa kiểm định có cặp, và chênh lệch này gồm cả phần do PhoBERT đoán đúng nhiều hơn.

**P2: độ tin cậy nhãn** (confident learning, Northcutt 2021).
- *Cách gắn cờ:* ngưỡng mỗi lớp $t_j$ là xác suất trung bình của lớp $j$ trên các tin mang nhãn $j$. Tin được gợi ý lớp $k$ khi $p_k \ge t_k$; bị gắn cờ khi lớp gợi ý khác nhãn gốc. Dùng xác suất OOF **chưa hiệu chuẩn**.
- *Số cờ:* LR 1.672 tin (19,8%), PhoBERT 1.732 tin (20,5%). Nhiễu ước lượng từ $Q$: 28,1% và 24,7%. Cặp WARNING↔SEEDING chỉ chiếm khoảng 31% số cờ, nên dự đoán "≥ một nửa" sai. Hướng đông nhất là WARNING → CLEAN.
- *Đối chiếu với tin đăng lại khác nhãn* (nhóm A, 719 tin): tỉ lệ cờ khoảng 33%, so với khoảng 19% ở nhóm B; KTC theo cụm không chứa 0. Đây là kiểm tra yếu (xem câu 7).
- *Đọc tay mù 50 tin bị cờ:* 31/50 (62,0%, Wilson [48,2%; 74,1%]) khác nhãn gốc; 24 tin trùng nhãn gợi ý. Phước tự đọc và tự gán, không dùng AI. Bằng chứng: [Phước điền nơi lưu, ví dụ file gán tay có lịch sử sửa].
- *Phạm vi:* chỉ gắn cờ, không xóa, không huấn luyện lại.

**I0 và B24: dạng đầu vào.**
- *Vì sao cần:* mô hình học trên tin có cấu trúc (19 trường, trường trống ghi "(trống)"), còn app nhận văn bản tự do. Đưa cả tin vào trường Mô tả qua `build_text()` làm LR đoán 89% WARNING (Macro F1 0,31). Vì vậy văn bản tự do đi qua `preprocess_free_text()`.
- *Ba dạng:* có cấu trúc, trang tuyển dụng, bài đăng; định nghĩa một chỗ ở `INPUT_FORMATS`. Mô hình fold học trên dạng có cấu trúc rồi dự đoán fold giữ lại ở cả ba dạng. Dạng phụ không đo trên val.
- *Kết quả:* Macro F1 giảm ở 5/5 fold. PhoBERT ở dạng bài đăng giảm −0,0790 ± 0,0066. Tỉ lệ chuyển rà ở dạng bài đăng tăng lên khoảng 34%.

**Lý thuyết 2.1 và 2.5** (Phước viết thay Hiệp từ v8).
- *TF-IDF:* idf làm mượt $\ln\frac{1+N}{1+\mathrm{df}}+1$, tf tuyến tính dưới $1+\ln c$, chuẩn hóa $L_2$; từ vựng học lại trong từng fold.
- *LR và SVM:* cùng TF-IDF và chính quy hóa $L_2$, khác ở hàm mất mát (log so với hinge bình phương), cách xử lý ba lớp (softmax chung so với một-chống-phần-còn-lại) và cách có xác suất (trực tiếp so với Platt qua `CalibratedClassifierCV` 3 phần). Ba phần này chia theo tin, không theo cụm, nên sigmoid có thể học trên bản gần trùng.
- *Bootstrap:* KTC phân vị 95%, $R$ = 1.000, hạt giống cố định. So hai mô hình bằng paired bootstrap trên hiệu số; KTC không chứa 0 mới viết "cao hơn". Bootstrap theo cụm khi dữ liệu có tin gần trùng. Trên CV chỉ báo trung bình ± độ lệch chuẩn và số fold cùng dấu, đó là so sánh mô tả.

**Mục 7: chọn mô hình** (luật chốt trước khi chạy val).
- Mỗi họ một ứng viên. Chọn ứng viên có Macro F1 val cao nhất; nếu KTC của hiệu số với ứng viên rẻ hơn kế tiếp chứa 0 thì chọn theo độ trễ CPU và bộ nhớ. Thứ tự chi phí: LR < SVM < PhoBERT < kết hợp. Mô hình được chọn phải chạy được trên văn bản tự do.
- Val: LR 0,6548, SVM 0,6364, PhoBERT seed 42 0,6892. PhoBERT − SVM +0,0528 [+0,0218; +0,0834] không chứa 0, nên chọn PhoBERT. So với LR cũng không chứa 0 (+0,0344 [+0,0047; +0,0646]), nên kết luận không đổi dù so với mô hình nào. Mô hình kết hợp: [cập nhật khi có số].
- Kết luận phụ thuộc seed: ensemble và hai seed còn lại so với LR có KTC chứa 0.

**A1: app.**
- FastAPI (`/health`, `/predict`, `/docs`) cùng giao diện Gradio, chạy Docker trên Render free; mô hình là TF-IDF + LR.
- Trọng số ở repo private trên Hugging Face Hub, đúng điều kiện của User Agreement. App không lưu văn bản người dùng.
- `/health` trả `model_sha256` để đối chiếu với manifest khi đóng băng.
- Free tier có 512 MB RAM (app dùng khoảng 220 MB) và ngủ sau 15 phút. Mở `/health` vài phút trước demo.

**QA.**
- Script kiểm cơ học (`mech_check`): số phải có nguồn trong `facts.yaml`, val chạy tối đa một lần, registry commit trước kết quả, không có SĐT.
- Người chấm là subagent mới, chỉ nhận đường dẫn. Người viết không tự chấm. UNVERIFIED không tính là PASS.
- Giới hạn của M3: bắt được số không có nguồn, không bắt được số bị thay bằng một số hợp lệ khác.

## Câu hỏi dự kiến (10 câu gốc và 2 câu thêm ở v2)

1. **Vì sao temperature scaling mà không dùng Platt hay isotonic?** Temperature scaling chỉ có một tham số, nên khó overfit trên khoảng 8.400 tin. Nó không đổi argmax, nên Macro F1 giữ nguyên và chỉ xác suất thay đổi. Nó cũng áp thẳng được cho ba lớp. Isotonic nhiều bậc tự do hơn và cần nhiều dữ liệu hơn cho mỗi lớp.

2. **Vì sao LR có $T$ < 1 còn PhoBERT có $T$ > 1?** PhoBERT là mạng sâu fine-tune bằng cross-entropy, nên thường tự tin quá mức (Guo 2017); $T$ > 1 làm phẳng xác suất. Với LR, mình đoán do regularization L2 và `class_weight=balanced` kéo xác suất về giữa. Giải thích này chưa được kiểm bằng thí nghiệm riêng.

3. **Vì sao chọn $T$, $\tau$ trên OOF mà không chọn trên val? Và vì sao đóng băng seed 42 mà không đóng băng ensemble?** Val chỉ chạy một lần, cho cấu hình đã chọn. Chọn trên val thì số báo cáo trên val bị lạc quan. $T$ và $\tau$ học trên OOF của seed 42 rồi áp lên mô hình seed 42 huấn luyện trên toàn train. Ensemble 3 seed không có OOF, nên không có $T$, $\tau$ hợp lệ; ensemble chỉ dùng để báo val cho RQ1. Giả định ở đây là mô hình fold và mô hình toàn train có mức hiệu chuẩn gần nhau. Tỉ lệ rà trên val (22,9% so với ngân sách 20%) cho thấy giả định này chỉ gần đúng.

4. **Bỏ 20% tin thì F1 tăng là đương nhiên, có gì đáng nói?** Không đương nhiên. Bỏ ngẫu nhiên cùng số tin (1.000 lần) thì Macro F1 phần giữ lại gần như không đổi (PhoBERT 0,6892 [0,6735; 0,7045]). Phần tăng +0,0644 chỉ đến khi bỏ theo thứ tự MSP. Ngân sách 20% được chốt trong registry trước khi chạy, không dò trên dữ liệu. App muốn ngân sách khác thì đọc trên đường rủi ro–độ phủ.

5. **Confident learning làm gì, và vì sao không bỏ tin bị cờ rồi huấn luyện lại?** Nó so xác suất OOF của từng tin với ngưỡng trung bình của từng lớp để tìm tin mà mô hình tự tin thuộc lớp khác nhãn gốc. Không bỏ tin vì chưa có nhãn độc lập xác nhận cờ đúng. Huấn luyện lại thì phải chọn lại cấu hình và chạy val lần nữa, trái giao thức. P2 chỉ dùng để giải thích trần hiệu năng.

6. **62% tin đọc tay khác nhãn gốc, vậy 62% nhãn sai?** Không. Mẫu lấy từ tin bị cờ, không phải mẫu ngẫu nhiên. Chỉ có một người đọc, người này biết mẫu đến từ tập cờ và cũng là người phụ trách phân tích. Không có mẫu đối chứng gồm tin không bị cờ. Người đọc còn gán SEEDING cho 46,0% số tin, trong khi train chỉ có 23,9%. Kết luận đúng là: trong tin bị cờ, nhãn gốc thường đáng ngờ. Không suy ra được tỉ lệ sai trên toàn train.

7. **Tỉ lệ nhiễu 24,7–28,1% so với κ = 0,60 của ViReCAX thế nào?** Không so trực tiếp được. $Q$ ước lượng tỉ lệ nhãn sai so với nhãn "thật". κ = 0,60 tương ứng mức bất đồng khoảng 26,0% giữa hai người gán. Nếu hai người gán sai độc lập, mức bất đồng xấp xỉ gấp đôi tỉ lệ sai của mỗi người. Phép đối chiếu với tin đăng lại khác nhãn cũng chỉ là kiểm tra yếu: hai tin gần trùng cùng cụm nên rơi vào cùng fold, và mô hình cho chúng xác suất gần như nhau. Vì vậy tin có nhãn lệch với dự đoán dễ bị cờ, dù cờ có trúng nhãn sai hay không.

8. **Vì sao làm ba dạng đầu vào, và vì sao không đo trên val?** App và OCR nhận văn bản tự do, khác hẳn dạng có cấu trúc dùng để huấn luyện. Hai dạng phụ là mô phỏng trên dữ liệu có nhãn để đo mô hình giảm bao nhiêu. Đo trên val sẽ thành thêm một lần chạy val. Mức giảm gồm hai phần chưa tách được: mất thông tin, và lệch khuôn văn bản (dạng trang tuyển dụng gần như không mất thông tin mà vẫn giảm). Ảnh hưởng của lỗi OCR thật do Đạt đo riêng ở RQ3.

9. **App bảo mật dữ liệu ViReCAX thế nào, sao chạy Render mà không chạy Hugging Face Spaces?** Trọng số ở repo private trên Hugging Face Hub, ảnh Docker chỉ chứa code, token chỉ đọc nằm trong biến môi trường của Render. App không trả lại văn bản ViReCAX và không lưu văn bản người dùng. Spaces chạy Docker trên CPU miễn phí nay cần gói PRO (lỗi 402 ngày 18/11), nên nhóm chọn Render free. Gói này không đủ RAM cho PhoBERT và OCR, nên nơi chạy app cuối sẽ chọn lại theo mô hình được chọn.

10. **Làm sao biết số trong báo cáo không bị bịa hay chọn trên test?** Test khóa bằng `lock.py`: cần manifest, và chỉ chạy được một lần. M2 kiểm mỗi cấu hình chạy val tối đa một lần, và dòng registry được commit trước dòng kết quả. Kiểm tra này chỉ so thứ tự commit, không so thời điểm chạy thật; các trường hợp lệch được ghi trong mục 1 của BC2. M3 bắt số không có nguồn trong `facts.yaml`. Còn số bị thay bằng một số hợp lệ khác thì do người chấm đối chiếu.

11. **Vì sao so PhoBERT với SVM mà không so với LR, khi LR cao hơn SVM?** Luật chốt trước là so với ứng viên rẻ hơn kế tiếp, và SVM đứng ngay dưới PhoBERT theo chi phí. Nhóm không đổi luật sau khi thấy số. Mục 7 ghi thêm hiệu số so với LR để người đọc thấy kết luận không phụ thuộc vào chỗ này: cả hai KTC đều không chứa 0. Giữa LR và SVM thì KTC chứa 0, nên chưa có bằng chứng khác biệt.

12. **Vì sao seed 42 thắng mà ensemble lại không phải ứng viên? Có phải chọn seed tốt nhất không?** Seed 42 là seed duy nhất chạy CV theo cấu hình đăng ký trước, nên chỉ nó có OOF để học $T$, $\tau$. Việc chọn seed 42 có trước khi có số val. Điểm val của nó cao nhất trong ba seed là trùng hợp, và báo cáo nói rõ kết luận RQ1 phụ thuộc seed.

Ghi chú: bản này do Claude soạn nháp. Phước đọc lại và tự nói được từng câu trả lời trước buổi vấn đáp.
