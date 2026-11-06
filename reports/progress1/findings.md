# Sổ phát hiện: phần dữ liệu (Báo cáo tiến độ 1)

Người ghi: Phước. Mỗi phát hiện ghi số liệu, nguồn (lệnh hoặc file tạo ra số đó), hệ quả cho bước làm mô hình,
và giới hạn. Dùng để viết mục 3 (Tiền xử lý) và mục 6 (Phát hiện chính) của báo cáo.
Dữ liệu hiện hành: **v2** (`docs/data_card.md`). Không chép văn bản tin vào file này; ví dụ trong báo cáo phải che SĐT, tên, địa chỉ cụ thể.

Cập nhật lần cuối: T4 04/11/2026.

---

## P1. Dữ liệu nhận về khớp paper

- 12.054 tin, chia 8.437 / 1.205 / 2.412; nhãn train CLEAN 3.654, WARNING 2.767, SEEDING 2.016. Khớp bảng thống kê của ViReCAX.
- 26 cột, có nhãn khía cạnh (Task 2) và câu giải thích (Task 3); `recruitment_id` không trùng trong và giữa các tập.
- **Nguồn:** `tests/test_load.py` (kiểm tra tự động), `python -m src.data.load`.

## P2. Làm sạch: HTML có ở hầu hết các tin, mã che bị lỗi ở vài tin

| Bước | Số tin | Tỷ lệ theo nhãn clean / warning / seeding |
|---|---|---|
| Có thẻ HTML (đã bỏ) | 11.329 | 0,941 / 0,914 / 0,973 |
| Có mã che bị chèn giữa từng ký tự (đã sửa) | 5 | |
| Chưa ở dạng NFC | 38 | |
| Có emoji (đã bỏ ở P0) | 3.979 | 0,283 / 0,340 / 0,401 |
| Có chữ kiểu toán học 𝐊 (giữ nguyên, chỉ đếm) | 297 | 0,018 / 0,027 / 0,033 |

- Emoji và chữ kiểu tăng dần từ CLEAN → WARNING → SEEDING: tín hiệu "trình bày gây chú ý" (cho B10 và Tuần 7).
- Số từ trung bình của văn bản ghép (P0): 212 / 238 / 253; riêng `body`: 108 / 134 / 148. Paper báo 111 / 130 / 136, nên nhiều khả năng paper chỉ đếm phần mô tả.
- **Nguồn:** `python -m src.data.clean`.

## P3. Không có tin trùng hoàn toàn, nhưng tin gần trùng rất nhiều

- 0 cặp trùng hoàn toàn (md5 phần nội dung), kể cả sau khi bỏ SĐT, URL và chữ số (`loose_hash`).
- Số cặp gần trùng (cosine TF-IDF ký tự 3–5-gram): 7.960 cặp ≥ 0,7; 5.142 cặp ≥ 0,8; 1.487 cặp ≥ 0,9.
- **Rò rỉ trong bộ chia gốc của ViReCAX:** 17,0% tin val và 17,6% tin test có một tin train giống ≥ 0,7.
- **Nguồn:** `python -m src.data.dedup`, bảng `figures/B9_thresholds.md`.
- **Hệ quả:** điểm trên test gốc của paper có thể bị thổi phồng vì mô hình đã gặp các tin đăng lại trong train. → Báo cáo F1 trên cả test gốc và test đã khử trùng (B9, Tuần 7–10).

## P4. Ngưỡng gần trùng chọn bằng đọc tay: 0,7

| Cosine | Chấm "cùng một tin" | KTC 95% (Wilson) |
|---|---|---|
| [0,5; 0,6) | 1/3 | 0,06–0,79 |
| [0,6; 0,7) | 1/4 | 0,05–0,70 |
| [0,7; 0,8) | 8/8 | 0,68–1,00 |
| [0,8; 0,9) | 10/10 | 0,72–1,00 |
| [0,9; 0,95) | 10/10 | 0,72–1,00 |
| **≥ 0,7 (gộp)** | **28/28** | **0,88–1,00** |

- Cách làm: vòng 1 chấm 20 cặp có hiện cosine; vòng mù chấm 15 cặp mới ở [0,5; 0,8) cùng 3 cặp lặp lại, ẩn cosine và mã tin, xáo thứ tự, đảo A/B.
- Tiêu chí: cùng công việc, cùng bên tuyển, và sau khi bỏ phần "nhãn dán" (tỉnh, ngày, liên hệ, con số, thứ tự câu) thì là cùng một bài đăng.
- Người chấm phân biệt được (dưới 0,7 chấm 0 ở 5/7 cặp) và nhất quán (3/3 cặp lặp lại chấm giống lần đầu).
- Ngưỡng 0,9 trong plan ban đầu (v1) bỏ sót: 13,3% tin val/test của v1 vẫn có tin train giống ≥ 0,7.
- **Nguồn:** `python -m src.data.review`, bảng `figures/B9_manual_review.md`.
- **Giới hạn:** một người chấm; mỗi khoảng chỉ 3–10 cặp; nhiều ghi chú dựa trên "chung mẫu tin", có thể rộng hơn "cùng một tin". Đang chờ Đạt chấm mù độc lập 15 cặp để tính kappa.
- **Hệ quả:** ra bộ chia v2 ở ngưỡng 0,7 (P5).

## P5. Bộ chia v2

| | train | val | test | Tổng |
|---|---|---|---|---|
| Gốc (ViReCAX) | 8.437 | 1.205 | 2.412 | 12.054 |
| v1 (≥ 0,9) | 8.437 | 1.147 | 2.298 | 11.882 |
| **v2 (≥ 0,7)** | **8.437** | **1.000** | **1.988** | **11.425** |

- Train giữ nguyên; tin gần trùng trong train gom thành cụm (10.349 cụm, 794 cụm có hơn 1 tin), CV 5-fold chia theo cụm, không cụm nào nằm ở hai fold.
- **Nguồn:** `python -m src.data.split` (in B2, B3, bảng fold), `figures/B2_funnel.md`, `figures/B3_label_dist.md`, `figures/H1_pipeline.png`.

## P6. Nhiễu nhãn: cùng một tin, khác nhãn

- 35,1% cặp ≥ 0,7 (2.796/7.960) mang nhãn khác nhau; ở ≥ 0,9 là 35,5% (529/1.487). Tỷ lệ gần như không đổi theo ngưỡng.
- Theo đọc tay (P4), các cặp này là cùng một tin, nên đây là nhãn không nhất quán, không phải hai tin khác nhau.
- Phần lớn là **WARNING ↔ SEEDING**: 2.101/2.796 (75%) ở ≥ 0,7; 419/529 (79%) ở ≥ 0,9. CLEAN ↔ WARNING 370, CLEAN ↔ SEEDING 325.
- Ví dụ rõ nhất: cụm lớn nhất (157 tin) là một tin tuyển tài xế, lơ xe, bốc xếp đăng lại ở 89 địa điểm; 126 tin mang nhãn WARNING, 31 tin SEEDING.
- Khớp với kappa 0,60 mà paper báo và với nhận xét của paper rằng WARNING và SEEDING khó tách.
- **Nguồn:** `data/interim/near_pairs.csv` (từ `python -m src.data.dedup`), `figures/B9_thresholds.md` (cột `label_mismatch`).
- **Hệ quả:** trần hiệu năng ở ranh giới WARNING/SEEDING bị giới hạn bởi nhãn. → Tuần 7: phân tích độ tin cậy nhãn (confident learning, Northcutt et al. 2021): gắn cờ, không xóa. **Mới so với ViReCAX:** đo nhiễu nhãn trực tiếp qua các tin đăng lại.

## P7. Tin đăng lại nghiêng về WARNING

| Nhãn | Tin val/test bị loại vì trùng với train (629) | Toàn bộ val+test gốc |
|---|---|---|
| clean | 30,7% | 42,4% |
| seeding | 28,1% | 24,9% |
| warning | 41,2% | 32,7% |

- Tin được đăng lại nhiều lần ít khi là CLEAN.
- **Nguồn:** `figures/B9_thresholds.md`.
- **Hệ quả:** (1) val/test của v2 có tỷ lệ CLEAN cao hơn train khoảng 1,5 điểm phần trăm, cần nêu khi so F1 với paper. (2) Gợi ý tính năng app "tin này giống N tin đã đăng ở nơi khác". Theo User Agreement, app chỉ được trả về số đếm hoặc độ giống, **không hiển thị nội dung tin của ViReCAX** (`docs/data_card.md`, mục Điều khoản). Khi dùng làm đặc trưng mô hình thì phải đo trên train và chỉ dưới ngưỡng khử trùng (xem backlog Tuần 7). Không dùng nhãn của tin giống làm kết luận, vì P6.

## P8. WARNING thiếu thông tin nhiều hơn hẳn, và chỉ riêng việc thiếu trường đã dự đoán được một phần nhãn (H2)

| Trường (% ô trống, train) | clean | warning | seeding | warning − clean |
|---|---|---|---|---|
| Lương tối đa (`max_salary`) | 11,8 | 41,9 | 11,2 | +30,1 |
| Tuổi tối thiểu (`min_age`) | 11,7 | 40,2 | 13,9 | +28,5 |
| Tuổi tối đa (`max_age`) | 19,3 | 45,2 | 19,0 | +25,9 |
| Tên công ty (`company_name`) | 4,8 | 29,1 | 6,9 | +24,3 |
| Lương tối thiểu (`min_salary`) | 5,5 | 28,9 | 6,7 | +23,4 |
| Học vấn (`education`) | 20,8 | 38,2 | 15,1 | +17,4 |

- Tiêu đề, mô tả, địa điểm, SĐT, người liên hệ không bao giờ trống. Chứng chỉ (74%), quyền lợi (68%), số lượng tuyển (56%) trống nhiều ở **cả ba nhãn**, nên ít mang thông tin.
- CLEAN và SEEDING có mức thiếu gần như nhau. Khác biệt nằm ở WARNING, đúng với định nghĩa "thông tin thiếu, không rõ ràng".
- Nhãn khía cạnh khớp với dữ liệu: 1.066/1.119 tin trống tên công ty (95%) có `company_aspect = not_mentioned`; 1.066/1.085 tin `not_mentioned` (98%) trống tên công ty. Trống lương tối thiểu: 305/308 tin `other_aspect = not_mentioned`.
- **Chỉ báo đường tắt:** LR chỉ dùng 19 cờ "trường có trống không" đạt Macro F1 **0,478** (CV 5-fold theo cụm, sd 0,010), so với 0,201 của đoán lớp đa số. F1: clean 0,504, warning 0,538, seeding 0,390. Giả thuyết ghi trước khi chạy ("cao hơn đoán lớp đa số rõ rệt, chủ yếu nhờ WARNING"): **đúng một phần**. Cao hơn rõ rệt thì đúng, nhưng F1 của CLEAN và WARNING gần nhau, chỉ SEEDING thấp hơn.
- **Nguồn:** `python -m src.eda.missing` → `figures/H2_missing_heatmap.png`, `figures/H2_missing.md`, dòng `H2-missing-lr` trong `results.csv`.
- **Hệ quả:** `build_text()` ghi "(trống)" cho trường thiếu, nên mô hình "thấy" được tín hiệu này. Đây là tín hiệu đúng về mặt định nghĩa nhãn, nhưng mô hình có thể dựa quá nhiều vào nó. → Tuần 7: kiểm thử phản thực (CheckList): điền một trường đang trống bằng giá trị hợp lệ, hoặc xóa một trường ở tin CLEAN, rồi xem dự đoán đổi ra sao; so PhoBERT có và không có dấu "(trống)". Phúc có thể dùng các cờ này làm nhóm đặc trưng nền cho `risk.py` (#35, #39).
- **Giới hạn:** "Không yêu cầu", "Khác" được tính là có điền; nếu coi là thiếu thì tỷ lệ của kinh nghiệm và học vấn sẽ cao hơn.

---

## Đang chờ

| Số liệu | Ai | Issue |
|---|---|---|
| Macro F1 baseline trên val/test gốc và đã khử trùng (độ thổi phồng do trùng lặp) | Hiệp | #21 → B9 |
| Kappa giữa Phước và Đạt trên 15 cặp mù | Đạt | #8 |
