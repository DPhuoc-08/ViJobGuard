# B22: tin WARNING/SEEDING bị đoán thành CLEAN (OOF của train)

Nguồn: `src/eval/error_analysis.py`, chỉ đọc train và `preds/<id>/oof.csv`. Không dùng val và test. Đăng ký trước: dòng B22 trong `registry.csv`, bảng mã `docs/b22_codebook.md`.

## 1. Số lượng và tỉ lệ

Mẫu số của mỗi tỉ lệ là số tin train mang nhãn gốc đó. Nhãn dự đoán là argmax của xác suất OOF.

| Mô hình | Nhãn gốc | Số tin | Bị đoán CLEAN | Tỉ lệ [KTC Wilson 95%] | Bị đoán nhãn còn lại |
|---|---|---|---|---|---|
| TF-IDF + LR (B8) | WARNING | 2.767 | 718 | 25,9% [24,3%; 27,6%] | 529 |
| TF-IDF + LR (B8) | SEEDING | 2.016 | 464 | 23,0% [21,2%; 24,9%] | 294 |
| TF-IDF + SVM | WARNING | 2.767 | 891 | 32,2% [30,5%; 34,0%] | 323 |
| TF-IDF + SVM | SEEDING | 2.016 | 699 | 34,7% [32,6%; 36,8%] | 332 |
| PhoBERT (seed 42) | WARNING | 2.767 | 730 | 26,4% [24,8%; 28,1%] | 531 |
| PhoBERT (seed 42) | SEEDING | 2.016 | 306 | 15,2% [13,7%; 16,8%] | 224 |

Hướng đã đăng ký (1): tỉ lệ WARNING → CLEAN cao hơn SEEDING → CLEAN ở cả ba mô hình: TF-IDF + LR (B8) đúng; TF-IDF + SVM sai; PhoBERT (seed 42) đúng.

## 2. Nhóm tin thuộc cặp gần trùng khác nhãn (P6)

Nhóm A: tin train thuộc ít nhất một cặp gần trùng (cosine ≥ 0,7, cả hai tin ở train) mang hai nhãn khác nhau (719 tin trong toàn train). Bảng dưới chỉ xét tin WARNING/SEEDING; KTC bootstrap lấy lại theo cụm (`cluster_id`).

| Phép đo | Số tin A | Tỉ lệ A | Số tin B | Tỉ lệ B | A − B [KTC 95%] |
|---|---|---|---|---|---|
| TF-IDF + LR (B8) | 514 | 20,6% | 4.269 | 25,2% | −0,0458 [−0,1131; +0,0448] |
| TF-IDF + SVM | 514 | 28,2% | 4.269 | 33,8% | −0,0564 [−0,1447; +0,0505] |
| PhoBERT (seed 42) | 514 | 18,7% | 4.269 | 22,0% | −0,0334 [−0,0922; +0,0443] |
| đa số (≥ 2/3 mô hình đoán CLEAN) | 514 | 23,0% | 4.269 | 27,4% | −0,0447 [−0,1164; +0,0501] |

Hướng đã đăng ký (3): KTC của hiệu số theo phép đo đa số chứa 0 hoặc âm, sai.
Hạn chế: nhóm A gồm các tin thuộc ít nhất một cặp gần trùng mang hai nhãn khác nhau (không đòi hỏi tin kia là CLEAN); mô hình thấy hai văn bản gần như giống nhau nên cho xác suất gần nhau, vì vậy chênh lệch này phần nào có sẵn từ cách định nghĩa nhóm, chưa phải bằng chứng về nguyên nhân.

## 3. Đối chiếu với tin bị cờ nhãn đáng ngờ (#127)

**Phân tích thêm, không đăng ký trước** (không có trong dòng B22 đã đăng ký). Cách làm do người viết chọn:

- Cờ lấy từ `data/interim/p2_flags_<mô hình>.csv` do `src/eval/label_quality.py` sinh (cùng OOF, cùng ngưỡng theo lớp); file không đưa lên repo, bảng này chỉ ghi số đếm.
- Nhóm M: tin WARNING/SEEDING bị mô hình đoán thành CLEAN. Nhóm R: tin WARNING/SEEDING được đoán đúng nhãn gốc. Nhóm O: tin bị đoán sang nhãn ẩn còn lại (WARNING ↔ SEEDING), chỉ để tham khảo, không vào phép so M − R.
- Tỉ lệ bị cờ = số tin bị cờ / số tin của nhóm (mẫu số ghi trong bảng), KTC Wilson 95%. Hiệu M − R lấy KTC 95% bằng bootstrap theo cụm (`cluster_id`), cùng hàm với mục 2. Chỉ xét hai mô hình có file cờ (B8 và PhoBERT); SVM chưa có.

| Mô hình | Số tin M | Bị cờ ở M [Wilson] | Số tin R | Bị cờ ở R [Wilson] | M − R [KTC 95%] | Số tin O | Bị cờ ở O [Wilson] |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR (B8) | 1.182 | 629 (53,2%) [50,4%; 56,0%] | 2.778 | 0 (0,0%) [0,0%; 0,1%] | +0,5321 [+0,5050; +0,5638] | 823 | 515 (62,6%) [59,2%; 65,8%] |
| PhoBERT (seed 42) | 1.036 | 725 (70,0%) [67,1%; 72,7%] | 2.992 | 0 (0,0%) [0,0%; 0,1%] | +0,6998 [+0,6710; +0,7288] | 755 | 544 (72,1%) [68,7%; 75,1%] |

Hạn chế: cờ của #127 và dự đoán CLEAN cùng đến từ xác suất OOF của một mô hình. Tin bị cờ khi xác suất của nhãn gốc thấp hơn ngưỡng của lớp đó; tin bị đoán CLEAN thì xác suất nhãn gốc thấp hơn xác suất CLEAN. Hai điều này chồng nhau một phần theo cách tính. Ở nhóm R không có tin nào bị cờ: tin được đoán đúng nhãn gốc thì không bao giờ bị cờ, nên M − R chủ yếu phản ánh tỉ lệ bị cờ ở M, và M − R dương chưa chứng tỏ nhãn gốc sai; bảng chỉ cho biết mức chồng nhau.

## 4. Mẫu đọc tay

Mẫu = tin WARNING/SEEDING mà ít nhất 2 trong 3 mô hình đoán CLEAN: 1.289 tin (1.241 cụm); WARNING 783 tin (765 cụm), SEEDING 506 tin (487 cụm). Lấy mỗi cụm một tin, chọn ngẫu nhiên (seed 42) 25 tin mỗi nhãn: 50 tin.

Chưa có kết quả gán mã. Nhóm chưa gán mã 50 tin bằng tay và không dùng mã do AI gán thay (luật 5), nên báo cáo chỉ giữ mục 1 và 2; phân tích đọc tay để sau.

