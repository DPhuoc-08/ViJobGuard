# Hạ tầng đánh giá, SVM, B18, B22: ghi chú vấn đáp (Hiệp)

Số liệu lấy từ mục 4 (lựa chọn mô hình), 5.2 (cấu hình), 6.2 (so sánh) và 7.2 (phân tích lỗi) của BC2 (`reports/progress2/sections/`), `reports/progress2/figures/{M1_svm,B18_compare,B22_error_analysis,B27_train_insample}.md` và `reports/progress2/registry.csv` (M1, B22). Số test lấy từ lượt G4 ngày 11/12/2026: mục 6.4 (`6_4_test_eval.md`), 7.1 (`7_1_fit_analysis.md`), 7.6 và `reports/progress2/test_lock.yaml`. Số của app lấy từ mục 9.2 (`reports/final/sections/latex/9_2_kiem_thu_do_tre.tex`) và `reports/final/figures/A4_app_bench.md` (#219, #290, đã merge vào `main`).

## Giải thích phần phụ trách

**File dự đoán chung và `compare.py` (#112).**
- Mỗi mô hình ghi `preds/<model_id>/{oof,val}.csv`: `recruitment_id`, ba xác suất `p_clean, p_warning, p_seeding` (OOF thêm `fold`). Không có văn bản, không có nhãn thật, nên commit được. Quy định ở `docs/pred_format.md`; `src/eval/preds.py` kiểm đủ tin, đúng fold, tổng xác suất bằng 1.
- Nhãn dự đoán là argmax; hòa thì lấy nhãn đứng trước trong clean, warning, seeding.
- `src/eval/compare.py` đọc file dự đoán và nhãn rồi sinh bảng. Trên val: Macro F1, KTC 95% bootstrap (1.000 lần theo tin, seed 42), P/R/F1 từng lớp, paired bootstrap so với mô hình gốc, ma trận nhầm lẫn. Trên OOF: trung bình ± độ lệch chuẩn qua 5 fold, không có KTC theo tin vì train có cụm tin gần trùng.
- Lợi ích: người làm mô hình không tự viết phần đánh giá, nên số giữa các mô hình so được với nhau.

**CI (#113).** `.github/workflows/ci.yml` chạy trên mọi PR vào `main`: `pytest`, rồi `mech_check --only protocol,registry,privacy`. CI không có dữ liệu ViReCAX, nên test cần `data/` tự bỏ qua. `fetch-depth: 0` vì kiểm tra registry dùng `git blame` để so thời điểm commit.

**Khóa test (#114).** `src/eval/lock.py` là nơi duy nhất đọc nhãn test.
- Từ chối nếu thiếu `freeze_manifest.yaml`, test đã mở (có `test_lock.yaml` hoặc dòng `che_do=test`), hash trọng số lệch, hoặc commit của mô hình không nằm trong lịch sử HEAD.
- Thứ tự: dự đoán mọi mô hình trên cả ba dạng đầu vào, ghi xác suất, ghi file đánh dấu, rồi mới dùng nhãn. Predictor lỗi thì khóa vẫn mở và chưa ghi gì.
- `--check` kiểm manifest và hash mà không đọc test.
- Đóng băng (#136, PR #214): `src/models/frozen.py` fit lại LR/SVM trên train (xác suất val khớp file dự đoán đã commit, sai lệch 5e-09) và `reports/progress2/freeze_manifest.yaml` ghi hash trọng số. Phước chạy khóa ngày 11/12/2026 (#235): `test_lock.yaml` ghi 1.988 tin, ba dạng đầu vào (structured, page, post), ba mô hình `b8_lr`, `svm`, `phobert`. Mọi lần chạy sau đều bị từ chối.

## Kết quả cuối (G4, mô hình chọn, app)

**Test có cấu trúc, 1.988 tin (mục 6.4).**

| Mô hình | Macro F1 val [KTC 95%] | Macro F1 test [KTC 95%] | Accuracy test | Page / post test |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 0,6548 [0,6246; 0,6846] | 0,6316 [0,6084; 0,6532] | 0,6489 | 0,6111 / 0,5488 |
| TF-IDF + SVM | 0,6364 [0,6050; 0,6674] | 0,6121 [0,5896; 0,6328] | 0,6424 | 0,5859 / 0,5691 |
| PhoBERT seed 42 | 0,6892 [0,6586; 0,7193] | 0,6921 [0,6706; 0,7132] | 0,7103 | 0,6361 / 0,5946 |

- **Giả thuyết G4 đúng ở cả ba mô hình:** Macro F1 test nằm trong KTC val tương ứng, thứ tự PhoBERT > LR > SVM giữ nguyên, page và post đều thấp hơn dạng có cấu trúc. Nằm trong KTC val không chứng minh val và test tương đương.
- **Mô hình được chọn là PhoBERT seed 42**, chọn trên CV và val (mục 7) trước khi mở test; không đổi sau G4.
- Hiệu số so với LR trên test (paired bootstrap 1.000 lần, seed 42): PhoBERT +0,0606 [+0,0398; +0,0822], SVM −0,0194 [−0,0338; −0,0040]. Cả hai KTC không chứa 0; kết luận giới hạn ở test có cấu trúc.
- Lỗi nhiều nhất ở cả ba mô hình vẫn là WARNING → CLEAN: 174 (LR), 221 (SVM), 176 (PhoBERT) tin, giống B22 trên OOF.
- Recall SEEDING trên test: SVM 0,4864, LR 0,6310, PhoBERT 0,7631 (cùng chiều với val).
- **B21-synth** (ảnh dựng từ 100 tin test, phần của Đạt): cả sáu KTC 95% của ΔMacro F1 (ba mô hình × sạch/nhiễu) đều chứa 0, nên chưa có bằng chứng OCR làm giảm điểm.

**App (A4, #219; mục 9.2), bản triển khai cuối ngày 28–29/12/2026 trên Azure Container Apps (2 vCPU, 4 GiB, 0–1 bản chạy), phục vụ `b8_lr` xuất từ file đóng băng (`a8de08dc…`).**
- *Ca biên (28/12):* Azure đạt 18/18 ca (1 sức khỏe, 5 văn bản hợp lệ, 8 văn bản lỗi/quá dài, 4 ca ảnh `/ocr`). Bản dự phòng Render (cùng `a8de08dc…`, không cài OCR) đạt 14/14 ca trạng thái và văn bản (`/ocr` trả mã không khả dụng theo thiết kế).
- *Độ trễ khi đã thức (28/12, giữ sống HTTP/1.1, phía máy gọi gồm mạng, 0 lỗi HTTP):* Azure văn bản (`n = 30` mỗi mức) p50 55–84 ms, p95 80–172 ms; Render dự phòng gần như nhau (p50 63–82 ms, p95 76–100 ms). Luồng ảnh trên Azure (`n = 5`, OCR đã nạp sẵn): ảnh trắng chỉ phát hiện vùng chữ p50 483 ms (p95 508 ms), ảnh mẫu ba dòng tiếng Việt p50 2.493 ms (khoảng 2,5 giây; p95 2.619 ms).
- *Thời gian thức dậy từ 0 bản chạy trên Azure:* khoảng 12–18 giây qua hai lượt đo đơn lẻ từ hai máy và hai đường mạng khác nhau — bản cuối 29/12 mất 17,64 s (lần hai 0,22 s; `/ocr` đầu gồm nạp OCR 9,41 s) và bản trước 20/12 mất 11,65 s (lần hai 0,14 s; `/ocr` đầu 7,65 s), nên không kết luận bản cuối chậm hơn.
- *Đối chứng cục bộ (08/12/2026, bản chỉ văn bản cùng cấu hình nhưng file xuất cũ `a1a2bed0…`, mở kết nối mới mỗi lượt):* p50 4–14 ms, p95 19–25 ms, khởi động 10,0 s, RAM 225 MiB lúc rảnh / 227 MiB đỉnh — gợi ý phần lớn độ trễ văn bản trên URL công khai nằm ở đường truyền mạng (lưu ý khác CPU với Azure).
- *Bộ nhớ trên Azure Monitor (`WorkingSetBytes`, 28/12):* đỉnh 1,50 GB (1.431 MiB) khi gửi 3 ảnh tự soạn đồng thời (2 ảnh được xử lý) và 1,40 GB (1.333 MiB) trong lượt kiểm 18 ca và đo độ trễ tuần tự; nằm gọn trong mức cấp 4 GiB. Giới hạn: ảnh thử chỉ có vài dòng chữ nên chưa phải mức tối đa, và lượt đo 28/12 chạy trước khi bổ sung bộ đếm số lần tự nối lại trong `app_bench.py`.

**SVM (M1, #123).**
- TF-IDF n-gram âm tiết (`min_df=2`, tf sublinear) và `LinearSVC` bọc `CalibratedClassifierCV` (sigmoid, `cv=3`) để có xác suất.
- Lưới 12 cấu hình giống LR: n-gram (1,1)/(1,2), $C \in \{0{,}1; 1; 10\}$, `class_weight` không đặt/`balanced`. Chọn bằng 5-fold CV theo cột `fold`; TF-IDF và bộ hiệu chuẩn fit lại trong từng fold.
- Chọn (1,2), $C=1$, không đặt trọng số lớp: CV 0,6303 ± 0,0160. 5/12 cấu hình nằm trong một độ lệch chuẩn của cấu hình tốt nhất.
- Val (một lần): 0,6364 [0,6050; 0,6674]; SVM − LR = −0,0184 [−0,0374; +0,0018], chứa 0, nên chưa có bằng chứng khác biệt. Giả thuyết đăng ký trước đúng.

**B18: bảng so sánh chính trên val.**
- LR 0,6548 [0,6246; 0,6846]; SVM 0,6364 [0,6050; 0,6674]; PhoBERT seed 42 0,6892 [0,6586; 0,7193]; ensemble 3 seed 0,6828 [0,6536; 0,7122].
- So với SVM (mô hình gốc): PhoBERT +0,0528 [+0,0218; +0,0834], ensemble +0,0464 [+0,0149; +0,0770], LR +0,0184 [−0,0018; +0,0374].

**B22: phân tích lỗi trên OOF.**
- WARNING → CLEAN: LR 25,9%, SVM 32,2%, PhoBERT 26,4%. SEEDING → CLEAN: LR 23,0%, SVM 34,7%, PhoBERT 15,2%.
- Dự đoán đăng ký "WARNING → CLEAN cao hơn SEEDING → CLEAN ở cả ba" sai vì SVM ngược lại.
- Tin thuộc cặp gần trùng khác nhãn **không** bị đoán CLEAN nhiều hơn (đa số 2/3 mô hình: 23,0% so với 27,4%, −0,0447 [−0,1164; +0,0501]). Dự đoán này cũng sai.
- Phân tích thêm (không đăng ký trước): với PhoBERT, tin WARNING có từ 6 trường trống chỉ bị đoán CLEAN 9,2%, nhóm 1–5 trường trống 38,4–40,6%.
- Phần đọc tay 50 tin **không có số**: bảng mã đặt trước và mẫu đã rút, nhưng mã do Claude gán nháp bị bỏ vì luật cấm dùng AI làm đáp án, và nhóm chưa gán tay.

## Câu hỏi dự kiến

1. **Vì sao cần định dạng dự đoán chung, sao không để mỗi người tự tính Macro F1?** Tự tính thì dễ lệch nhau ở thứ tự nhãn, tập tin, cách phá hòa và cách bootstrap. Định dạng chung cho mọi mô hình chấm trên cùng tin bằng cùng một hàm, và paired bootstrap cần đúng điều đó. File chỉ có id và xác suất nên không đưa văn bản ViReCAX lên repo. Một bẫy cụ thể: `predict_proba` của scikit-learn xếp cột theo `classes_` (clean, seeding, warning), phải sắp lại theo `LABELS`.

2. **Paired bootstrap làm thế nào, và khác gì so hai KTC riêng?** Lấy mẫu lại tin có hoàn lại 1.000 lần, mỗi lần tính cả hai mô hình trên cùng mẫu rồi lấy hiệu số; KTC là phân vị 2,5% và 97,5% của hiệu số. Hai mô hình thường đúng sai trên cùng những tin dễ và khó, nên hiệu số dao động ít hơn. Ví dụ KTC riêng của SVM và PhoBERT chồng nhau, nhưng KTC của hiệu số không chứa 0.

3. **Vì sao trên OOF không báo KTC bootstrap?** Train có các cụm tin gần trùng. Bootstrap theo tin giả định các tin độc lập, nên KTC sẽ hẹp hơn thực tế. Với CV mình báo trung bình ± độ lệch chuẩn qua 5 fold và nói rõ là so sánh mô tả. Muốn có KTC thì lấy mẫu lại theo cụm, như phép so nhóm gần trùng ở B22. Val bootstrap theo tin; tin val gần trùng với train đã bị bỏ, nhưng nhóm chưa kiểm các tin val gần trùng với nhau.

4. **Khóa test bằng code có thật sự chặn được không?** Nó chặn lỡ tay, không chặn người cố ý. Ai có file dữ liệu vẫn đọc được nhãn bằng pandas, và ai sửa code thì bỏ được khóa. File đánh dấu nằm ở máy chạy, nên phải commit và push ngay sau lần chạy, nếu không máy khác vẫn mở được; script in lời nhắc đó. Phần bảo đảm còn lại là review PR, registry commit trước, và người chứng kiến lượt chạy.

5. **Vì sao ghi xác suất test trước rồi mới tính chỉ số?** Nếu một predictor lỗi thì chưa dùng nhãn, chưa ghi gì và khóa vẫn mở, nên sửa và chạy lại được mà không thành mở test hai lần. Từ lúc ghi file đánh dấu, mọi lần chạy sau bị từ chối. Xác suất đã lưu cho phép sinh B18, H12 và phần OCR mà không phải dự đoán lại.

6. **SVM không có xác suất, nhóm lấy ở đâu và rủi ro gì?** Platt scaling qua `CalibratedClassifierCV` 3 phần trong phần train của mỗi fold: SVM học trên hai phần, sigmoid học trên phần còn lại, xác suất cuối là trung bình ba cặp. Fold giữ lại không tham gia. Rủi ro: ba phần chia theo tin, không theo cụm, nên sigmoid có thể học trên bản gần trùng và tự tin quá mức. Bước này cũng có thể đổi nhãn dự đoán so với điểm gốc của SVM.

7. **Vì sao LR và SVM cho kết quả gần nhau? SVM có kém hơn không?** Hai mô hình cùng đặc trưng TF-IDF và cùng chính quy hóa $L_2$, đều tuyến tính; khác ở hàm mất mát, cách xử lý ba lớp và cách có xác suất. Trên val hiệu số có KTC chứa 0 nên mình không viết SVM kém hơn, chỉ viết chưa có bằng chứng khác biệt. Có khác ở từng lớp (recall SEEDING: SVM 0,5163, LR 0,6504), nhưng mình không kiểm định riêng từng lớp. Giải thích do trọng số lớp (LR `balanced`, SVM không) là giả thuyết, chưa kiểm.

8. **Điểm CV dùng để chọn rồi lại báo, có lạc quan không?** Có thể hơi lạc quan vì cùng năm fold vừa chọn vừa báo. Số để so mô hình là val, chỉ chạy một lần cho cấu hình đã chọn. `svm.py` dừng trước khi đọc val nếu `results.csv` đã có dòng val mã M1.

9. **B22 cho biết mô hình sai vì đâu?** Chưa kết luận được nguyên nhân. Có số đếm: tỉ lệ bị đoán CLEAN theo mô hình và theo số trường trống. Mối liên hệ với trường trống phù hợp với cách giải thích rằng tin WARNING thiếu nhiều trường thì dễ nhận ra, còn tin đủ trường nhưng bị gán vì mâu thuẫn hay không xác thực được thì giống CLEAN. Đó là phân tích thêm sau khi đã thấy số và là tương quan, không phải thí nghiệm nhân quả. Với SEEDING, số trường trống không giải thích rõ.

10. **Vì sao bỏ phần đọc tay đã đăng ký?** Lượt gán mã nháp do Claude làm, mà luật nhóm cấm dùng AI tạo đáp án. Nhóm không kịp gán tay nên bỏ cả phần đó, không báo số N1–N9, và ghi sai lệch so với đăng ký vào cột kết quả của registry; các cột đăng ký trước giữ nguyên. Hệ quả: chưa trả lời được lỗi do nhãn đáng ngờ hay do mô hình bỏ lỡ dấu hiệu.

11. **Accuracy CV xếp SVM trên LR, còn Macro F1 xếp LR trên SVM. Vì sao?** Accuracy CV: SVM 0,6562, LR 0,6480; Macro F1 CV: LR 0,6336, SVM 0,6303 (cả hai hiệu số nhỏ so với độ lệch chuẩn khoảng 0,016). Accuracy đếm mọi tin như nhau nên thưởng cho việc đoán đúng lớp đông CLEAN (44,7% ở validation), còn Macro F1 cho ba lớp trọng số bằng nhau. Cấu hình đã chọn của SVM không đặt trọng số lớp, còn LR dùng `balanced`, và trên validation recall SEEDING của SVM thấp hơn (0,5163 so với 0,6504). Nên một cách giải thích khả dĩ là SVM nghiêng về lớp đông. Nhóm chưa có phép kiểm riêng cho giải thích này, và hai hiệu số CV đều nhỏ nên không nên diễn giải mạnh.

12. **Điểm train cao hơn CV nhiều như vậy thì mô hình overfit hay underfit? Một phần có phải do nhãn nhiễu không?** B27 (mô hình fit trên toàn train rồi dự đoán lại train): LR Macro F1 train 0,8542 so với CV 0,6336; SVM 0,9572 so với 0,6303. Train cao thì không phải underfit; khoảng cách lớn (0,2206 với LR, 0,3269 với SVM) là dấu hiệu overfit, rõ hơn ở SVM. Biện pháp đã dùng là chọn $C$ bằng CV (và lưới có $C$ nhỏ). Khoảng cách không hoàn toàn do mô hình học thuộc: nhãn có nhiễu (mục độ tin cậy nhãn) nên CV và val có một trần, nhưng nhóm chưa đo được bao nhiêu khoảng cách là do trần đó. Trên test (mục 7.1): khoảng cách train − test là 0,2226 với LR (0,8542 → 0,6316), 0,3451 với SVM (0,9572 → 0,6121) và 0,1143 với PhoBERT (0,8064 → 0,6921). Test gần CV, nên CV không quá lạc quan so với test. PhoBERT có khoảng cách nhỏ nhất nhưng điểm train của nó là checkpoint cuối, lần chạy CV không ghi Macro F1 train theo epoch.

13. **Trên val SVM − LR "chưa có bằng chứng khác biệt", trên test KTC lại không chứa 0. Mâu thuẫn không?** Không mâu thuẫn. Val có 1.000 tin, test 1.988 tin nên KTC hẹp hơn; ước lượng điểm cùng chiều (val −0,0184, test −0,0194). KTC val chứa 0 chỉ nói val không đủ bằng chứng, không nói hai mô hình bằng nhau. Kết luận "SVM thấp hơn LR" chỉ viết cho test có cấu trúc. Test không dùng để chọn gì, nên nhóm không đổi lựa chọn hay viết lại kết quả val.

14. **Test đã mở, nếu bây giờ phát hiện lỗi trong code đánh giá thì sao?** `lock.py` từ chối chạy lại vì đã có `test_lock.yaml`. Xác suất test đã lưu trong `preds/`, nên lỗi ở bước tính chỉ số sửa được bằng cách tính lại từ file đó, không cần dự đoán lại. Nếu lỗi ở mô hình hay dự đoán thì mọi số mới là phân tích sau khi đã thấy test, phải ghi rõ như vậy và giữ số G4 gốc.

15. **Vì sao lần gọi đầu mất hơn 10 giây còn phần lớn các lần sau dưới 0,2 giây?** Azure Container Apps cấu hình 0–1 bản chạy nên tự tắt khi không có người dùng; yêu cầu đầu phải chờ dịch vụ khởi động và nạp mô hình phân loại (khoảng 12–18 giây qua hai lượt đo đơn lẻ ngày 20/12 và 29/12: 11,65 s và 17,64 s), và ảnh đầu tiên mất thêm 7,65–9,41 giây để nạp hai mô hình OCR. Khi dịch vụ đã thức và dùng kết nối HTTP/1.1 giữ sống, luồng văn bản trên Azure có p50 55–84 ms, p95 80–172 ms (0 lỗi HTTP; Render dự phòng gần như nhau: p50 63–82 ms, p95 76–100 ms). Lượt đối chứng cục bộ ngày 08/12 với cùng cấu hình nhưng file xuất cũ `a1a2bed0…` (mở kết nối mới mỗi lượt) có p50 4–14 ms, p95 ≤ 25 ms, gợi ý phần lớn độ trễ văn bản còn lại nằm ở đường truyền mạng chứ không phải suy luận mô hình. Riêng luồng ảnh dù OCR đã nạp sẵn vẫn chậm hơn văn bản (ảnh mẫu ba dòng tiếng Việt p50 khoảng 2,5 giây; ảnh chụp nhiều dòng thật sẽ lâu hơn).

## Ôn cho buổi hỏi chéo (#226: Khang hỏi Hiệp câu 10, 15, 19)

Câu và đáp án ở `docs/viva/README.md` (#243). Ý chính cần nói:
- **10:** trung vị lương theo `job_type` học trên phần train của từng fold, rồi áp cho fold giữ lại; học trên cả tập là rò rỉ. Với văn bản tự do thì bỏ cờ thiếu trường.
- **15:** CER đếm phép sửa ký tự, nên đọc đảo cột làm CER tăng dù từ khóa còn nguyên. Ảnh thật: CER 37,40%, sai số bỏ thứ tự 4,57%.
- **19:** O4 xét độ tin cậy dòng OCR, P1 xét độ chắc của bộ phân loại sau hiệu chuẩn. Hai cái khác nhau: bản chép thiếu một dòng vẫn có thể được phân loại rất chắc, nên vẫn nhắc người dùng kiểm tra bản chép.

Ghi chú: bản này do Claude soạn nháp từ code và báo cáo trong repo. Hiệp đọc lại và tự nói được từng câu trả lời trước buổi vấn đáp.
