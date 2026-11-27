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
Hạn chế: một tin thuộc nhóm A có tin gần trùng mang nhãn CLEAN; mô hình thấy hai văn bản gần như giống nhau nên cho xác suất gần nhau, vì vậy chênh lệch này phần nào có sẵn từ cách định nghĩa nhóm, chưa phải bằng chứng về nguyên nhân.

## 3. Mẫu đọc tay

Mẫu = tin WARNING/SEEDING mà ít nhất 2 trong 3 mô hình đoán CLEAN: 1.289 tin (1.241 cụm); WARNING 783 tin (765 cụm), SEEDING 506 tin (487 cụm). Lấy mỗi cụm một tin, chọn ngẫu nhiên (seed 42) 25 tin mỗi nhãn: 50 tin.

### Kết quả gán mã

| Mã | Tên | Số tin | Tỉ lệ | WARNING | SEEDING |
|---|---|---|---|---|---|
| N1 | nhan_dang_ngo | 13 | 26,0% | 6 | 7 |
| N2 | ngoai_van_ban | 0 | 0,0% | 0 | 0 |
| N3 | thieu_thong_tin | 2 | 4,0% | 2 | 0 |
| N4 | dau_hieu_ro_bi_bo | 21 | 42,0% | 14 | 7 |
| N5 | dau_hieu_tinh_vi | 14 | 28,0% | 3 | 11 |
| N9 | khac | 0 | 0,0% | 0 | 0 |

Mẫu số: 50 tin đọc. N1 + N2: 13/50 (26,0%, Wilson [15,9%; 39,6%]); N4: 21/50 (42,0%, Wilson [29,4%; 55,8%]).
Hướng đã đăng ký (2): N1 + N2 ≥ 40% sai; N4 ≤ 30% sai.
Trong 50 tin đọc có 3 tin thuộc nhóm A.

### Ví dụ đã che

Diễn đạt lại, không trích nguyên văn; đã bỏ mã tin, tên, số điện thoại và địa chỉ.

- WARNING, mã N4: Tin tuyển cộng tác viên bán hàng online, ghi "không bỏ vốn, không cọc", yêu cầu nhắn tin chứ không gọi điện, loại lương "theo ngày" với mức 6–8 triệu.
- WARNING, mã N4: Tin tuyển bảo vệ chỉ có ba dòng hỗ trợ nhà ở và cơm, không có mô tả công việc, loại lương "theo ngày" với mức 6,5–8,5 triệu.
- SEEDING, mã N4: Tin tuyển nhân viên bất động sản có lương trong mô tả 6–8 triệu nhưng trường lương ghi 8–40 triệu, kèm "hoa hồng cao thuộc top".
- SEEDING, mã N1: Tin tuyển nhân viên kinh doanh khu vực tỉnh: mô tả công việc, yêu cầu và địa chỉ chi nhánh đầy đủ, lương 10–20 triệu hợp lý; người đọc không tìm được dấu hiệu nào của nhãn gốc.

### Cách gán mã và hạn chế

- Lượt đọc và gán mã do Claude (AI) thực hiện theo bảng mã đã commit trước; người phụ trách cần đọc lại và sửa trước khi dùng số trong báo cáo (tiêu chí MTH-06: có ghi chỗ dùng AI).
- Chỉ một người gán, không có lượt gán thứ hai nên không đo được độ đồng thuận. Ranh giới N4/N5 chủ quan: N4 khi chỉ ra được một câu hoặc một trường cụ thể (lương lệch giữa mô tả và trường, loại lương không hợp lý, đòi hỏi ngoại hình), N5 khi chỉ là văn phong quảng bá.
- N2 không có tin nào vì người đọc chỉ có văn bản; mã này cần thông tin ngoài tin nên không gán được từ lượt đọc này.
- Mẫu chỉ gồm tin cả ba mô hình hoặc hai trong ba mô hình đoán CLEAN, nên không đại diện cho mọi tin bị đoán sai.

