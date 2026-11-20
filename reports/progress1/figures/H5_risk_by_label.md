# H5 + B10 (b): Tần suất đặc trưng rủi ro theo nhãn (#38)

Train v2, 8.437 tin. Đặc trưng từ `src/features/risk.py` v1 (`docs/feature_spec.md` v1); một tin "có" đặc trưng nếu có ít nhất 1 lần khớp. `pressure_any` = `urgency` hoặc `promise` (nhóm "từ thúc ép" của #35). Mỗi ô: % tin của nhãn có đặc trưng, KTC Wilson 95% trong ngoặc; mẫu số là số tin của nhãn (ghi ở tiêu đề cột).

![H5](H5_risk_by_label.png)

## H5a. Tỉ lệ theo nhãn

| Đặc trưng | clean (n = 3.654) | warning (n = 2.767) | seeding (n = 2.016) | Tất cả |
|---|---|---|---|---|
| `fee_request` | 1,2 [0,9; 1,6] | 1,2 [0,9; 1,7] | 2,1 [1,6; 2,9] | 1,4 [1,2; 1,7] |
| `doc_request` | 8,8 [7,9; 9,8] | 19,7 [18,3; 21,2] | 11,2 [9,9; 12,6] | 12,9 [12,2; 13,7] |
| `doc_original` | 0,7 [0,5; 1,0] | 6,6 [5,7; 7,6] | 1,1 [0,8; 1,7] | 2,7 [2,4; 3,1] |
| `offplatform_contact` | 15,6 [14,5; 16,8] | 14,3 [13,1; 15,7] | 14,7 [13,3; 16,3] | 15,0 [14,2; 15,7] |
| `urgency` | 16,0 [14,9; 17,2] | 32,8 [31,1; 34,6] | 35,8 [33,7; 37,9] | 26,2 [25,3; 27,2] |
| `promise` | 0,8 [0,5; 1,1] | 1,2 [0,9; 1,7] | 2,1 [1,5; 2,8] | 1,2 [1,0; 1,5] |
| `pressure_any` | 16,7 [15,5; 18,0] | 33,7 [31,9; 35,5] | 37,2 [35,1; 39,3] | 27,2 [26,2; 28,1] |

Số trường trống trung bình mỗi tin (`n_missing`): clean 2,98, warning 4,65, seeding 2,69.

## H5b. Kiểm định chi² và Cramér's V

Bảng 2 × 3 (có / không × nhãn), dof = 2, không hiệu chỉnh Yates. Cramér's V = √(chi² / n). 22 đặc trưng được kiểm định (đặc trưng hằng ghi "–"), nên ngưỡng Bonferroni là 0,05 / 22 = 0,0023. Cột "theo cụm": tính lại trên 7.410 tin, mỗi cụm gần trùng (`cluster_id`) một tin (tin đứng đầu cụm theo thứ tự file train). Cờ thiếu trường có tỉ lệ theo nhãn ở H2.

| Đặc trưng | chi² | p | Cramér's V | Kỳ vọng nhỏ nhất | Có ý nghĩa (Bonferroni) | V theo cụm | Có ý nghĩa theo cụm |
|---|---|---|---|---|---|---|---|
| `fee_request` | 9,5 | 0,008 | 0,034 | 28,7 | không | 0,032 | không |
| `doc_request` | 173,0 | < 0,001 | 0,143 | 260,9 | có | 0,116 | có |
| `doc_original` | 230,8 | < 0,001 | 0,165 | 55,4 | có | 0,145 | có |
| `offplatform_contact` | 2,2 | 0,338 | 0,016 | 301,8 | không | 0,005 | không |
| `urgency` | 353,3 | < 0,001 | 0,205 | 528,8 | có | 0,187 | có |
| `promise` | 18,7 | < 0,001 | 0,047 | 24,6 | có | 0,050 | có |
| `pressure_any` | 363,4 | < 0,001 | 0,208 | 547,9 | có | 0,192 | có |
| `missing_title` | – | – | – | – | – | – | – |
| `missing_job_type` | 47,4 | < 0,001 | 0,075 | 11,5 | có | 0,080 | có |
| `missing_body` | – | – | – | – | – | – | – |
| `missing_experience` | 24,8 | < 0,001 | 0,054 | 415,5 | có | 0,038 | không |
| `missing_education` | 394,0 | < 0,001 | 0,216 | 506,8 | có | 0,206 | có |
| `missing_certification` | 12,7 | 0,002 | 0,039 | 519,9 | có | 0,041 | có |
| `missing_benefit` | 151,9 | < 0,001 | 0,134 | 650,4 | có | 0,129 | có |
| `missing_company_name` | 898,0 | < 0,001 | 0,326 | 267,4 | có | 0,312 | có |
| `missing_location` | – | – | – | – | – | – | – |
| `missing_phone` | – | – | – | – | – | – | – |
| `missing_contact_name` | 1,3 | 0,520 | 0,012 | 0,2 | không | 0,013 | không |
| `missing_vacancy` | 65,3 | < 0,001 | 0,088 | 878,1 | có | 0,083 | có |
| `missing_contact_type` | 46,4 | < 0,001 | 0,074 | 12,4 | có | 0,077 | có |
| `missing_salary_type` | 201,6 | < 0,001 | 0,155 | 44,9 | có | 0,122 | có |
| `missing_min_salary` | 841,1 | < 0,001 | 0,316 | 271,9 | có | 0,309 | có |
| `missing_max_salary` | 1013,0 | < 0,001 | 0,347 | 434,2 | có | 0,355 | có |
| `missing_gender` | 52,8 | < 0,001 | 0,079 | 10,5 | có | 0,084 | có |
| `missing_min_age` | 845,2 | < 0,001 | 0,317 | 434,6 | có | 0,299 | có |
| `missing_max_age` | 630,1 | < 0,001 | 0,273 | 559,1 | có | 0,260 | có |

## Nhận xét

- **H5 (2–3 câu cho báo cáo):** Từ thúc ép tách nhãn rõ nhất trong các đặc trưng từ khóa: 33,7% tin WARNING và 37,2%
  tin SEEDING có ít nhất một từ gấp gáp hoặc hứa hẹn, so với 16,7% tin CLEAN (Cramér's V = 0,21, vẫn 0,19 khi tính một
  tin mỗi cụm gần trùng). Giấy tờ tùy thân và giấy tờ gốc chủ yếu nổi ở WARNING (19,7% và 6,6% so với 8,8% và 0,7% ở
  CLEAN), còn liên hệ ngoài nền tảng không khác giữa ba nhãn (15,6 / 14,3 / 14,7%, p = 0,34). Vì vậy khi đưa đặc trưng
  rủi ro vào mô hình (#39), các cờ thúc ép và giấy tờ là ứng viên chính, còn `offplatform_contact` nhiều khả năng không
  giúp phân biệt nhãn.
- **`urgency` không do một cụm:** các cụm phổ biến đều cao hơn ở WARNING và SEEDING, ví dụ "tuyển gấp" 5,7 / 11,7 / 18,6%
  và "đi làm ngay" 5,0 / 11,3 / 11,2% tin của từng nhãn (clean / warning / seeding). Các tin `urgency` thuộc 558 / 721 /
  650 cụm gần trùng khác nhau, nên tỉ lệ không do vài cụm lặp lại.
- **`doc_original` gần như chỉ ở WARNING:** 183 tin WARNING (135 cụm) so với 26 tin CLEAN và 23 tin SEEDING. Phần lớn đến
  từ cụm "CMND gốc" / "CCCD gốc" mới thêm ở v1 (#37): 2,9% và 2,6% tin WARNING, 0,3% ở hai nhãn còn lại. B6d (#37, Claude đọc lần 2, chưa phải người đọc)
  30 tin `doc_original`: 29/30 đúng là yêu cầu có bản gốc, nhưng không tin nào nói công ty giữ lại giấy tờ, nên cờ này
  nghĩa là "đòi mang giấy tờ gốc", không phải "giữ giấy tờ".
- **Đặc trưng hiếm:** `fee_request` (V = 0,034, không đạt ngưỡng Bonferroni) và `promise` (V = 0,047) chỉ khoảng
  1–2% tin mỗi nhãn. B6d (#37, Claude đọc lần 2, chưa phải người đọc) 30 tin mỗi đặc trưng: `promise` precision 28/30, còn `fee_request` chỉ 2/30, vì 17
  tin là câu phủ định không bị bắt ("ko thu phí", "không qua trung gian thu phí") và 11 tin là khoản không phải của người
  xin việc (đặt cọc của khách mua nhà, thu phí bảo hiểm). Vì vậy kết quả của `fee_request` ở trên phần lớn là nhiễu,
  không phải bằng chứng đặc trưng không giúp phân biệt nhãn; cần sửa bộ phủ định (đề xuất v2 trong B6) rồi đo lại.
- **Cờ thiếu trường:** các trường lương, tuổi và tên công ty có V từ 0,27 đến 0,35, lớn hơn mọi đặc trưng từ khóa,
  khớp với H2 (WARNING được định nghĩa là tin thiếu thông tin). `missing_contact_name` có số kỳ vọng nhỏ nhất 0,2 (< 5),
  nên p của nó không đáng tin; `missing_experience` mất ý nghĩa khi tính theo cụm.
- **Giới hạn:** đây là mô tả trên train, không phải bằng chứng đặc trưng làm tăng Macro F1. TF-IDF của P0 đã thấy các từ
  như "tuyển gấp" dưới dạng token, nên phần đóng góp thêm của cờ riêng phải đo bằng CV (#39). Cramér's V dưới 0,3 là
  mức liên hệ yếu đến vừa theo quy ước thường dùng.
