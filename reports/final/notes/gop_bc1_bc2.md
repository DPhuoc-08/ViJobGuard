# Ghi chú gộp BC1 và BC2 vào báo cáo cuối kỳ (#223)

Soạn ngày 19/12/2026. Đã đọc toàn bộ mục `.tex` của hai báo cáo và đối chiếu với bảng trong repo. Chưa sửa mục nào.

**Cách đọc**
- `BC1/` = `reports/progress1/sections/latex/`; `BC2/` = `reports/progress2/sections/latex/`; `CK/` = `reports/final/sections/latex/` (bản nháp cuối kỳ, chưa commit). Số sau dấu `:` là số dòng.
- Mỗi nhóm xếp theo mức quan trọng. **[Sai]**: phải sửa. **[Khác hợp lệ]**: hai số đều đúng nhưng câu chữ phải nói rõ phạm vi. **[Cần người xác nhận]**: file trong repo chưa đủ để kết luận.

## Cần chốt trước khi gộp

1. **Đạt:** ai đọc 20 tin kiểm tra bộ phát hiện chữ che giấu (A2).
2. **Phước:** RQ2 chạy tiếp (chỉ CV và validation) hay ghi là hạn chế (C1). #125 còn mở.
3. **Phước, Khang:** lấy lại nguồn các mục BC1 không có trong repo (D1).
4. **Phúc, Hiệp:** bảng xử lý lỗi dữ liệu của BC1 viết theo việc đã làm, không theo kế hoạch (A3).

---

## A. Mâu thuẫn

### A1. [Sai] 7.960 cặp gần trùng không phải của riêng tập huấn luyện
- `BC2/1_summary_changes.tex:23`: "tập huấn luyện chứa 7.960 cặp tin gần trùng".
- `CK/1_gioi_thieu.tex:44`: "Trong tập huấn luyện, 35,1% cặp tin gần trùng mang nhãn khác nhau".
- `BC1/3_4_kiem_tra_chat_luong.tex:74–75`: hai số này nằm dưới cột "Quy mô (train)" (dòng 70). Dòng 30, 32 không nêu phạm vi, còn `BC1/3_1_thong_ke_mo_ta.tex:7` nói mọi thống kê mục 3 tính trên train.
- **Nguồn:** `reports/progress1/figures/B9_thresholds.md` và `docs/data_card.md` (tính trên 12.054 tin gốc). Đếm lại từ `data/interim/near_pairs.csv` (cosine ≥ 0,7):

| Phạm vi | Số cặp | Khác nhãn |
|---|---:|---:|
| Cả ba tập gốc | 7.960 | 2.796 (35,1%) |
| Hai tin cùng ở train | 3.814 | 1.334 (35,0%) |

- **Câu thống nhất:** "Trên 12.054 tin gốc có 7.960 cặp có cosine từ 0,7 trở lên, trong đó 35,1% khác nhãn. Riêng train có 3.814 cặp, 35,0% khác nhãn."

### A2. [Cần người xác nhận] Ai đọc 20 tin bị gắn cờ chữ che giấu
- `BC2/A_ai_use.tex:10`: "do người tự đọc và xác nhận". `BC1/4_7_novelty_signals.tex:6`: "đọc tay 20 tin". `BC2/4_3_risk_features.tex:37`: "người rà kiểm tra thủ công 20 tin".
- **Nguồn:** `reports/progress1/figures/B10a_obfuscation.md:42`: "Reader: assistant proposed; Đạt reviewed and confirmed 2026-11-12".
- `A_ai_use.tex:4` nói chỉ có hai trường hợp AI tham gia tạo đáp án; theo B10a thì đây là trường hợp thứ ba.
- **Câu đề xuất, sau khi Đạt xác nhận:** "Trợ lý AI đề xuất kết quả cho 20 tin; một thành viên rà và xác nhận." Sửa cả ba chỗ và dòng 4.

### A3. [Sai] Cách xử lý giá trị lỗi trong BC1 khác mã đặc trưng đã dùng
- `BC1/3_4:54, 62, 76–84, 87` và `BC1/3_1:24, 68`: `vacancy` và tuổi được cắt ngưỡng hoặc đổi thành thiếu, `job_type` tách 27 nhóm, `location` được chuẩn hóa; "mọi cách xử lý nằm trong code làm đặc trưng".
- `BC2/4_3:12`: ma trận có 35 cột gồm cờ thiếu, lương, từ khóa, chữ che giấu. Không có cột giá trị tuổi, `vacancy`, `location` hay 27 nhóm ngành.
- **Nguồn:** `src/features/build_matrix.py` (`SALARY_FIELDS`, `GROUP_COLS`); `src/features/salary_deviation.py:4` gom `job_type` theo **chuỗi nguyên văn**. Vì vậy "22 ngành" ở `BC2/4_3:16` là 22 chuỗi `job_type`, không phải 22 trong 27 nhóm.
- `BC1/3_4:79` dự định bỏ số trần khi lương tối thiểu lớn hơn tối đa; `src/features/salary.py:213–214` vẫn đổi chỗ hai mức.
- **Đề xuất:** đổi cột "Cách xử lý / kế hoạch" thành "Đã áp dụng". Dòng không dùng thì ghi "chỉ kiểm tra, không dùng làm đặc trưng". Ở 4_3 viết "22 giá trị `job_type`".

### A4. [Sai] "Không sửa tin trong v2"
- `BC1/3_4:5`: "không xóa hay sửa tin trong bộ v2: v2 giữ khớp nội dung bản gốc".
- `BC2/2_2_preprocessing.tex:7`: từng trường được bỏ thẻ HTML, giải mã thực thể, chuẩn hóa NFC, gộp khoảng trắng, sửa lỗi mã che.
- **Nguồn:** `docs/data_card.md`.
- **Câu thống nhất:** "v2 chỉ làm sạch định dạng; giá trị bất thường và nhãn được giữ nguyên."

### A5. [Sai: đã kiểm được] "Chưa kiểm tra validation còn tin gần trùng với nhau hay không"
- `BC2/2_5_metrics_bootstrap.tex:30`.
- **Nguồn:** cột `cluster_id` của val v2, đọc qua `load_data('val')`: 1.000 tin thuộc 995 cụm; có 5 cụm gồm 2 tin.
- **Câu thống nhất:** "Validation còn 5 cặp tin cùng cụm (10 trên 1.000 tin), nên khoảng tin cậy theo tin có thể hẹp hơn thực tế một chút."
- Test chưa đếm, vì lần soát này không mở tập test. Hiệp đếm nếu câu chữ cần nói về test.

### A6. [Sai] "Cả 28 cặp được đọc tay"
- `BC2/1_summary_changes.tex:23`: "cả 28 cặp được đọc tay đều là cùng một tin đăng lại".
- `BC1/2_4_chat_luong_du_lieu.tex:25–42`: đọc 35 cặp; 28/28 cặp từ 0,7 trở lên là cùng tin, dưới 0,7 chỉ 2/7.
- **Câu thống nhất:** "Trong 35 cặp đọc tay, cả 28 cặp có cosine từ 0,7 trở lên đều là cùng một tin."

### A7. [Sai] Cramér's V trộn hai công thức
- `BC1/3_3_quan_he_thuoc_tinh.tex:49–52`: 0,346 / 0,316 / 0,315 (bản hiệu chỉnh).
- `BC2/4_3:69`: 0,347 / 0,317 / 0,316 (không hiệu chỉnh), đặt cạnh số theo cụm 0,355 và 0,312 là bản hiệu chỉnh.
- **Nguồn:** `reports/progress1/figures/B12_correlation.md` (B12c).
- **Đề xuất:** dùng bản hiệu chỉnh 0,346 / 0,326 / 0,316 / 0,315 và ghi rõ "V hiệu chỉnh". Bảng từ khóa lấy từ H5 (`H5_risk_by_label.md`) là V không hiệu chỉnh, cần ghi chú hoặc tính lại.

### A8. [Sai] Định nghĩa WARNING bị rút ngắn
- `BC1/3_3:61`: "WARNING được định nghĩa là tin thiếu thông tin".
- `BC1/collection_methods.tex:5`, `BC2/1_summary_changes.tex:21`: thiếu, mơ hồ, mâu thuẫn **hoặc** không xác minh được.
- **Câu thống nhất:** "Thiếu thông tin là một trong các tiêu chí của WARNING."

### A9. [Sai] "Mô hình văn bản đọc cả 19 trường"
- `BC1/3_1:24`. Với PhoBERT, 41,8% tin train bị cắt ở 256 token (`BC2/4_2_phobert_method.tex:19`).
- **Câu thống nhất:** "Văn bản ghép chứa cả 19 trường; TF-IDF đọc hết, PhoBERT chỉ đọc 256 token đầu."

### A10. [Sai] So +0,0042 với độ lệch chuẩn nào
- `BC2/6_6_rq2.tex:18`: "nhỏ hơn độ lệch chuẩn giữa các fold (0,0167)".
- **Nguồn:** `reports/progress1/results.csv`, dòng `RQ2b`: 0,0167 là độ lệch chuẩn điểm của mô hình **có ghép đặc trưng**, không phải của hiệu số. Mô hình gốc 0,6212 có độ lệch chuẩn 0,0188 (`B8_baseline.md`). Hiệu số từng fold là +0,0024, +0,0051, −0,0003, +0,0064, +0,0074.
- **Câu thống nhất:** "Hiệu số trung bình +0,0042, dương ở 4/5 fold." Nếu cần độ phân tán thì dùng độ lệch chuẩn của hiệu số.

### A11. [Khác hợp lệ] Ảnh dựng "không dùng nhãn" nhưng lại có ΔMacro F1
- `BC1/data_sources.tex:5` và `collection_methods.tex:9`: ảnh dựng phục vụ đánh giá OCR, không dùng cột nhãn. `BC2/5_4_rq3_protocol.tex:165–167`: có nhãn chuẩn, tính ΔMacro F1.
- **Thêm câu:** "Nhãn không được dùng khi chọn tin và dựng ảnh; nhãn chỉ dùng ở lần mở test để tính ΔMacro F1."

### A12. [Khác hợp lệ] CER trên 30 ảnh và 300 ảnh
- `reports/progress1/figures/B7_cer.md`: 30 ảnh, 24,81%. `reports/progress2/figures/B7_cer.md`: 300 ảnh, 37,40%, cao hơn ảnh dựng sạch 29,92 điểm [27,42; 32,25].
- **Đề xuất:** báo cáo cuối chỉ dùng số 300 ảnh. Nếu nhắc 30 ảnh thì gọi là "kết quả thăm dò".

### A13. [Khác hợp lệ] Số PhoBERT theo từng lần chạy
- WARNING → CLEAN: 80 tin (seed 42, validation), 85 (ensemble, validation), 730/2.767 = 26,4% (ngoài fold), 176 (test).
- Macro F1: CV 0,6921 và test 0,6921 trùng nhau do tình cờ; đường học dùng lần chạy lại, 0,6894.
- **Quy ước:** mỗi số ghi đủ mô hình, seed và tập.

### A14. [Khác hợp lệ] Hồi quy logistic chỉ dùng đặc trưng
- 0,478 với 19 cờ thiếu (`BC1/3_1:26`, `3_3:61`); 0,4944 ± 0,0123 với 26 đặc trưng (`BC2/4_3:112`, `6_6:18`). Luôn ghi số đặc trưng.
- Mốc lớp đông nhất: BC1 ghi 0,201, BC2 ghi 0,2015. Dùng **0,2015** (`B8_baseline.md`).

### A15. [Khác hợp lệ] Số cụm tin gần trùng
- `BC1/3_4:30`: 794 cụm nhiều hơn một tin, trên 12.054 tin. `BC2/4_3:8`: 7.410 cụm trong train, tính cả cụm một tin (494 cụm nhiều hơn một tin, lớn nhất 107). Ghi rõ phạm vi.

### A16. [Khác hợp lệ] Ngưỡng Bonferroni
- BC1 chia cho 54 phép kiểm, `BC2/4_3:69` chia cho 22. Hai bộ phép kiểm khác nhau; mỗi chỗ ghi số phép kiểm.

### A17. Thiếu cỡ mẫu của kappa 0,60
- `BC1/2_4:15` và `CK/1_gioi_thieu.tex:44` không nêu cỡ mẫu; `BC2/5_6_label_quality.tex:4` ghi 250 mẫu. Dùng: "kappa trung bình 0,60 trên 250 mẫu (theo bài báo ViReCAX)".

### A18. Thuật ngữ cần chọn một

| Đang dùng lẫn | Đề xuất |
|---|---|
| train / tập huấn luyện; val / validation | tập huấn luyện; validation (bảng hẹp: train, val) |
| seed / hạt giống | seed |
| ensemble / mô hình gộp | ensemble ba seed |
| baseline / mô hình cơ sở | mô hình cơ sở |
| *page*, *post* / trang tuyển dụng, bài đăng | trang tuyển dụng, bài đăng |
| KTC / khoảng tin cậy | viết đủ lần đầu, sau đó KTC |
| độ tương đồng / cosine TF-IDF ký tự | định nghĩa một lần ở 2.2, sau đó "cosine" |

---

## B. Đoạn trùng: giữ một bản

| # | Nội dung | Giữ | Bỏ hoặc rút gọn |
|---|---|---|---|
| B1 | Bảng điểm CV, val, test | `BC2/7_1` (thêm cột thời gian) | bảng ở `BC2/7_6`; bảng ở `7_model_selection` chỉ giữ phần luật chọn |
| B2 | Tín hiệu mới so với ViReCAX | `BC2/4_3:67–106` | toàn bộ `BC1/4_7`; chuyển sang 4_3 phần nối với phân tích lỗi của paper |
| B3 | Đọc tay gần trùng, rò rỉ | `BC1/2_4:24–42` | `BC1/3_4:26–34`, `BC2/1_summary:23` |
| B4 | Cỡ dữ liệu và chia tập | bảng `BC2/2_1_data_split` và bảng phiên bản `BC1/2_5` | `BC1/data_sources:3`, `BC1/3_1:7`, `BC2/1_summary:21` |
| B5 | Định nghĩa ba nhãn, RQ1–RQ3 | `CK/1_gioi_thieu` | `BC1/collection_methods:5` (phần định nghĩa), `BC2/1_summary:4–21` |
| B6 | Giao thức đánh giá | `BC2/5_1`; định nghĩa bootstrap ở `2_5_metrics_bootstrap` | `BC2/1_summary:27`, `5_2_rq1:10–15`, `5_2_classic_config:33–35` |
| B7 | Cắt ở 256 token | `BC2/4_2:19` | `BC2/4_3:6`, `1_summary:23` chỉ dẫn lại |
| B8 | Lý do không điền "(trống)" cho văn bản tự do | `BC2/2_3:24` | `1_summary:31`, `2_2_preprocessing:18`, `4_2:17` |
| B9 | Cờ thiếu trường và nhãn | `BC1/3_3:39–63` | `BC1/3_1:26` (số 0,478), `BC2/4_3:69` |
| B10 | Làm sạch, ghép trường | `BC2/2_2_preprocessing` | `BC2/4_1:8`, `4_2:8–17` |
| B11 | Quy trình chép 300 ảnh | `BC2/A_ai_use:12` (đủ); bản ngắn ở `5_4:8–12` | phần lặp còn lại |
| B12 | Ma trận nhầm lẫn PhoBERT trên val | hình `fig:main-confusion` ở `BC2/6_2` | hình `fig:rq1-confusion` ở `5_2_rq1` |
| B13 | Lý thuyết và thiết kế mô hình | lý thuyết ở `2_1_tfidf_linear`, `3_3_feature_fusion`; thiết kế ở `4_1`, `6_6:8` | câu nhắc lại lý thuyết ở `4_1:12` |
| B14 | Chọn mô hình cho ứng dụng | `CK/8_1` (bảng `tab:app-model-cv`) | `BC2/8_final_plan:19` |

---

## C. Câu đã cũ

1. **RQ2 "chưa có kết quả".** `BC2/1_summary:29`, `4_3:116`, `6_6:4, 14–22`, `7_model_selection:25, 35`, `8_final_plan:6–10`. Đến 19/12, #125 còn mở. Nếu không chạy: viết một câu hạn chế, bỏ mọi câu "nếu có sau này". Nếu chạy: chỉ báo CV và validation, vì test đã mở.
2. **"Độ trễ và bộ nhớ chưa được đo"** (`BC2/7_model_selection:50`). Đã đo trong `docs/model_card.md:73–79`: LR trung bình 2,1 ms, RAM đỉnh 165 MB; PhoBERT 156 ms, 2.538 MB. Ghi rõ là đo trên máy cá nhân, không phải bản triển khai.
3. **Cả mục `BC2/8_final_plan`** (nơi chạy, phân công, "nếu còn thời gian") thay bằng mục 8 và 9. "Ứng viên mặc định là PhoBERT" (dòng 19) đã cũ: `A2_app_model_cv.md` chọn `b8_lr_mix`.
4. **Cả mục `BC2/1_summary_changes`** bỏ, gồm dòng 35 (kế hoạch) và 37 ("sẽ được sửa trong báo cáo cuối kỳ"). **Giữ lại** danh sách lệch quy trình ở dòng 27, chuyển sang 5.1.
5. **Các câu "Tuần 7 sẽ…" của BC1:**

| Câu | Thực tế trong repo |
|---|---|
| `3_1:34`, `3_4:72`: điền thử trường trống để xem dự đoán đổi | Không tìm thấy mã hay kết quả trong `src/`, `docs/`, `registry.csv`. Bỏ câu hoặc ghi là chưa làm |
| `3_4:34, 75`: gắn cờ tin nhiễu nhãn | Đã làm bằng confident learning (`BC2/5_6`, `B23_label_quality.md`): chỉ gắn cờ, không xóa |
| `4_7:6`: chuẩn hóa chữ kiểu | Không thấy trong `BC2/2_2_preprocessing`; `src/` chỉ có bước phát hiện |
| `4_7:8`: đặc trưng lương cạnh TF-IDF | Thử nghiệm TF-IDF dùng 26 đặc trưng, không có lương. Lương chỉ có trong thiết kế 35 đặc trưng |
| `4_7:10`: từ thúc ép cạnh TF-IDF | Đã thử chung trong 26 đặc trưng: +0,0042, 4/5 fold |
| `4_7:12`: câu rủi ro sau token 256 | Chưa có số (`BC2/4_3:116`), #29 còn mở |
| `3_4:79`: sửa `salary.py` | Chưa sửa (xem A3) |

6. **Ghi chú nội bộ lọt vào bài:** `BC2/5_3_phobert_config:43` "chờ người phụ trách đánh giá (Hiệp) xác nhận". Cách báo đã chốt (`1_summary:27`); xóa câu.
7. **CER chưa tách theo mức rà** (`BC2/5_4:12`): Đạt bổ sung, đã ghi ở #223.
8. **Việc để sau:** `BC2/5_6:78` (hai giả thuyết về nhãn) và `5_5:70` (tỉ lệ rà trong app) chuyển sang mục 10 nếu không làm.
9. **Cụm "Báo cáo tiến độ 1", "báo cáo trước", "báo cáo này chưa có":** ngoài `1_summary` và `8_final_plan`, còn ở `BC2/2_1_data_split:4`, `2_5:30`, `4_3:27, 116`, `6_6:16`, `7_model_selection:6, 35`.
10. **Ngưỡng OCR và T/τ của mô hình app:** `CK/8_1:57, 114` ghi chưa có kết quả, đúng với các bảng đã có trong repo. Cập nhật khi có số. Các dòng `% CẦN CẬP NHẬT` trong `CK/` phải hết trước khi nộp.
11. **Khai báo AI** (`BC2/A_ai_use`) mới nói về BC2; bổ sung phần BC1 và ứng dụng.

---

## D. Rủi ro khi ghép LaTeX

1. **Thiếu nguồn BC1.** Repo không có, và lịch sử git cũng không có: mục 1, **2.3 (làm sạch, khử trùng lặp)**, **3.2 (EDA văn bản)**, 3.5 phần đầu, kết luận. Dàn ý cần 2.3 và 3.2. Lấy từ dự án Prism hoặc bản BC1 đã nộp rồi đưa vào repo trước khi gộp.
2. **Nhãn trùng:** chỉ có `sec:intro` (`BC2/1_summary_changes.tex:2` và `CK/1_gioi_thieu.tex:2`). Hết khi bỏ mục của BC2.
3. **Tham chiếu sẽ gãy:** `sec:bc1-summary` được gọi ở `BC2/2_1_data_split.tex:4, 26`. Trỏ sang mục 2.2 hoặc 2.3 mới. `sec:final-plan` chỉ được gọi trong `1_summary:35`, sẽ mất cùng mục đó.
4. **Số mục gõ tay trong BC1**, do các mục không có `\label`: `2_4:52`, `2_5:44`, `3_1:7, 60`, `3_3:5`, `3_4:5, 8, 27, 54, 59`. Thêm `\label` rồi đổi sang `\ref`.
5. **Mã nội bộ trong câu và chú thích:** (H2), (H7), (B9), (B13)… ở `2_4`, `2_5`, `3_1`, `3_3`, `3_4`, `image_eda`; "#38", "#29" ở `4_7:10, 12`. Thay bằng `\ref` hoặc xóa.
6. **Hình của BC1:** cần chép H2, H4, H7, H10, H11 từ `reports/progress1/figures/` vào thư mục `figures/` chung.
7. **Kiểu bảng:** BC1 và `CK/` dùng booktabs, BC2 trong repo dùng `\hline`. #255 (còn mở) đồng bộ định dạng; nên gộp sau khi #255 vào `main`.
8. **Trùng số đầu tên file trong BC2** (`2_1_*`, `2_2_*`, `5_2_*`, `7_*`): đặt tên mới theo mục cuối kỳ để không `\input` nhầm.
9. **Tài liệu tham khảo:** repo có một file, `reports/progress2/references.bib`; không có khóa trùng, không thiếu khóa. Khi thêm mục 2.3 của BC1, kiểm tra khóa cho cùng một nguồn (ví dụ scikit-learn đang là `pedregosa2011sklearn`).
10. **Cấp tiêu đề:** `BC1/image_eda` bắt đầu bằng `\subsubsection`, cần mục cha.

---

## E. Mục cuối kỳ, nguồn và việc cần sửa

Người viết lấy theo dàn ý bản 1 ở #223.

| Mục | File nguồn | Cần xử lý | Người viết |
|---|---|---|---|
| Tóm tắt | viết mới | A1 | Phước |
| 1 Giới thiệu | `CK/1_gioi_thieu` | A1, A17, B5, C1, D2 | Phước |
| 2.1 Nguồn, thu thập, gán nhãn | `BC1/data_sources`, `collection_methods` | A11, A17, B4, B5 | Đạt |
| 2.2 Làm sạch, khử trùng, tiền xử lý | BC1 2.3 (**thiếu file**), `BC2/2_2_preprocessing` | A1, A4, A18, B8, B10, D1, D3 | Phước, Hiệp |
| 2.3 Chất lượng, lưu trữ | `BC1/2_4`, `2_5` | A1, A6, A17, B3, D4, D5 | Phúc, Hiệp |
| 2.4 Chia tập, dạng đầu vào | `BC2/2_1_data_split`, `2_3` | B4, B8, C9, D3 | Hiệp, Phước |
| 3 EDA: văn bản | BC1 3.2 (**thiếu file**) | D1 | Hiệp, Khang |
| 3 EDA: thuộc tính, chất lượng | `BC1/3_1`, `3_3`, `3_4` | A1, A3, A4, A7, A8, A9, A14–A16, B3, B9, C5, D4–D6 | Theo người đã viết mục (Phúc, Hiệp) |
| 3 EDA: ảnh | `BC1/image_eda` | D5, D6, D10 | Đạt |
| 4 Lý thuyết | `BC2/2_1_tfidf_linear`, `2_2_transformer_phobert`, `2_4_ocr_cer`, `2_5`, `2_6`, `3_3_feature_fusion` | A5, B6, B13, C9, D8 | Phước, Khang, Đạt |
| 5 Mô hình, đặc trưng, cấu hình | `BC2/4_1`, `4_2`, `4_3`, `5_1`, `5_2_classic_config`, `5_3`; ý còn lại của `BC1/4_7` | A2, A3, A7, A14, B2, B6, B7, B10, C4, C6 | Hiệp, Khang, Đạt; `4_3`: Phúc (đề xuất, vì dàn ý chưa ghi) |
| 6 Kết quả | `BC2/6_1`, `6_2`, `7_model_selection`, `6_4`, `5_2_rq1`, `6_6`, `5_4` | A10–A13, B1, B12, C1, C2, C7 | Hiệp, Phước, Khang, Đạt |
| 7 Thảo luận | `BC2/7_1`, `7_6`, `6_error_analysis`, `5_5`, `5_6`, `5_7` | A13, A17, B1, C8 | Hiệp, Khang, Phước |
| 8.1 Kiến trúc, chọn mô hình app | `CK/8_1` | B14, C3, C10 | Phước |
| 8.2 Luồng ảnh, ngưỡng OCR | viết mới | C10 | Đạt |
| 8.3 Giải thích | viết mới (#218) | – | Phúc |
| 9.1 Triển khai | viết mới (#220) | C3 | Khang |
| 9.2 Ca biên, độ trễ, RAM | viết mới (#219) | C2 | Hiệp |
| 10 Kết luận | viết mới | C1, C5, C8 | Phước |
| Tài liệu tham khảo, khai báo AI | `references.bib`, `BC2/A_ai_use` | A2, B11, C11, D9 | Mỗi người phần mình |

**Thứ tự đề xuất:** chốt bốn việc ở đầu file → lấy lại nguồn BC1 (D1) → gộp #255 → gộp mục 2 và 3 → gộp mục 4 đến 7 → viết mục 8 đến 10.
