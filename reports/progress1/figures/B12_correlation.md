# B12: Tương quan giữa các thuộc tính, multicollinearity, biến quan trọng (#77)

Train v2, 8437 tin, 7410 cụm gần trùng. Không dùng `risk.py`. Biến số: `min_age`, `max_age`, `vacancy`, `salary_lo`, `salary_hi` (triệu đồng/tháng, qua `salary.py`), `body_words` (số từ của `body`), `n_missing` (số trường trống trong 19 trường đầu vào). Mọi tỉ lệ dưới đây có mẫu số ghi ở cột `n`.

## B12a. Spearman theo từng cặp (H10) và số cặp dùng để tính

Spearman rho (nửa dưới; hình: `H10_correlation_heatmap.png`):

| rho | min_age | max_age | vacancy | salary_lo | salary_hi | body_words | n_missing |
|---|---|---|---|---|---|---|---|
| min_age | 1.0 |  |  |  |  |  |  |
| max_age | 0.14 | 1.0 |  |  |  |  |  |
| vacancy | -0.29 | 0.16 | 1.0 |  |  |  |  |
| salary_lo | 0.18 | 0.26 | 0.0 | 1.0 |  |  |  |
| salary_hi | 0.08 | 0.0 | 0.25 | 0.6 | 1.0 |  |  |
| body_words | 0.01 | 0.18 | 0.35 | 0.15 | 0.21 | 1.0 |  |
| n_missing | -0.07 | -0.19 | -0.08 | 0.09 | 0.0 | -0.09 | 1.0 |

Số tin có đủ cả hai biến (số cặp):

| pairs | min_age | max_age | vacancy | salary_lo | salary_hi | body_words | n_missing |
|---|---|---|---|---|---|---|---|
| min_age | 6618 |  |  |  |  |  |  |
| max_age | 6058 | 6097 |  |  |  |  |  |
| vacancy | 2863 | 2783 | 3672 |  |  |  |  |
| salary_lo | 6210 | 5780 | 3148 | 7236 |  |  |  |
| salary_hi | 5953 | 5645 | 3077 | 6364 | 6589 |  |  |
| body_words | 6618 | 6097 | 3672 | 7236 | 6589 | 8437 |  |
| n_missing | 6618 | 6097 | 3672 | 7236 | 6589 | 8437 | 8437 |

## B12b. Multicollinearity (VIF)

VIF tính trên các tin có đủ 7 giá trị. Ngưỡng cảnh báo VIF > 5 (đánh dấu `*`).

| Variable | Pearson on raw values (n = 2564) | Pearson on ranks (n = 2564) |
|---|---|---|
| min_age | 1.02 | 1.16 |
| max_age | 1.13 | 1.28 |
| vacancy | 1.05 | 1.25 |
| salary_lo | 1.70 | 1.79 |
| salary_hi | 1.67 | 1.70 |
| body_words | 1.11 | 1.22 |
| n_missing | 1.01 | 1.02 |

## B12c. Thuộc tính phân loại và cờ thiếu với nhãn (chi², Cramér's V)

`V adj` = V hiệu chỉnh (Bergsma). `V cluster` = V hiệu chỉnh khi chỉ giữ một tin mỗi cụm gần trùng. `% cells E<5` = tỉ lệ ô có số kỳ vọng dưới 5 (trên 20% thì p không đáng tin).

| Variable | Levels | n | chi2 | dof | p | V | V adj | V cluster | % cells E<5 |
|---|---|---|---|---|---|---|---|---|---|
| missing_max_salary | 2 | 8437 | 1013.0 | 2 | < 0.001 | 0.347 | 0.346 | 0.355 | 0.0 |
| missing_company_name | 2 | 8437 | 898.0 | 2 | < 0.001 | 0.326 | 0.326 | 0.312 | 0.0 |
| missing_min_age | 2 | 8437 | 845.2 | 2 | < 0.001 | 0.317 | 0.316 | 0.299 | 0.0 |
| missing_min_salary | 2 | 8437 | 841.1 | 2 | < 0.001 | 0.316 | 0.315 | 0.308 | 0.0 |
| missing_max_age | 2 | 8437 | 630.1 | 2 | < 0.001 | 0.273 | 0.273 | 0.259 | 0.0 |
| job_type | 25 | 8437 | 845.3 | 48 | < 0.001 | 0.224 | 0.217 | 0.207 | 0.0 |
| missing_education | 2 | 8437 | 394.0 | 2 | < 0.001 | 0.216 | 0.216 | 0.205 | 0.0 |
| experience | 8 | 8437 | 741.3 | 14 | < 0.001 | 0.210 | 0.208 | 0.212 | 0.0 |
| education | 7 | 8437 | 421.4 | 12 | < 0.001 | 0.158 | 0.156 | 0.148 | 14.3 |
| missing_salary_type | 2 | 8437 | 201.6 | 2 | < 0.001 | 0.155 | 0.154 | 0.121 | 0.0 |
| salary_type | 5 | 8437 | 321.9 | 8 | < 0.001 | 0.138 | 0.136 | 0.121 | 0.0 |
| missing_benefit | 2 | 8437 | 151.9 | 2 | < 0.001 | 0.134 | 0.133 | 0.128 | 0.0 |
| contact_type | 9 | 8437 | 235.5 | 16 | < 0.001 | 0.118 | 0.114 | 0.114 | 11.1 |
| gender | 5 | 8437 | 190.1 | 8 | < 0.001 | 0.106 | 0.104 | 0.111 | 0.0 |
| missing_vacancy | 2 | 8437 | 65.3 | 2 | < 0.001 | 0.088 | 0.087 | 0.081 | 0.0 |
| missing_gender | 2 | 8437 | 52.8 | 2 | < 0.001 | 0.079 | 0.078 | 0.083 | 0.0 |
| missing_job_type | 2 | 8437 | 47.4 | 2 | < 0.001 | 0.075 | 0.073 | 0.078 | 0.0 |
| missing_contact_type | 2 | 8437 | 46.4 | 2 | < 0.001 | 0.074 | 0.073 | 0.076 | 0.0 |
| missing_experience | 2 | 8437 | 24.8 | 2 | < 0.001 | 0.054 | 0.052 | 0.034 | 0.0 |
| missing_certification | 2 | 8437 | 12.7 | 2 | 0.002 | 0.039 | 0.036 | 0.038 | 0.0 |
| missing_contact_name | 2 | 8437 | 1.3 | 2 | 0.520 | 0.012 | 0.000 | 0.000 | 50.0 |
| missing_title | 1 | 8437 | – | 0 | – | – | – | – | – |
| missing_body | 1 | 8437 | – | 0 | – | – | – | – | – |
| missing_location | 1 | 8437 | – | 0 | – | – | – | – | – |
| missing_phone | 1 | 8437 | – | 0 | – | – | – | – | – |

## B12d. Biến số với nhãn (Kruskal-Wallis)

`n` = số tin có giá trị. `eta² cluster` = eta² khi chỉ giữ một tin mỗi cụm.

| Variable | n | H | p | eta² | eta² cluster |
|---|---|---|---|---|---|
| n_missing | 8437 | 601.2 | < 0.001 | 0.071 | 0.068 |
| body_words | 8437 | 383.5 | < 0.001 | 0.045 | 0.043 |
| max_age | 6097 | 265.0 | < 0.001 | 0.043 | 0.038 |
| salary_lo | 7236 | 184.7 | < 0.001 | 0.025 | 0.022 |
| vacancy | 3672 | 86.8 | < 0.001 | 0.023 | 0.012 |
| salary_hi | 6589 | 107.6 | < 0.001 | 0.016 | 0.016 |
| min_age | 6618 | 31.7 | < 0.001 | 0.004 | 0.004 |

## B12e. Xếp hạng độ mạnh quan hệ với nhãn

Độ mạnh = V hiệu chỉnh (phân loại, cờ thiếu) hoặc sqrt(eta²) (biến số); so sánh giữa hai loại chỉ là xấp xỉ. Ngưỡng Bonferroni = 0.05/28 = 0.0018.

| Rank | Variable | Kind | Strength | Strength (1 per cluster) | p | Significant (Bonferroni) |
|---|---|---|---|---|---|---|
| 1 | missing_max_salary | missing flag | 0.346 | 0.355 | < 0.001 | yes |
| 2 | missing_company_name | missing flag | 0.326 | 0.312 | < 0.001 | yes |
| 3 | missing_min_age | missing flag | 0.316 | 0.299 | < 0.001 | yes |
| 4 | missing_min_salary | missing flag | 0.315 | 0.308 | < 0.001 | yes |
| 5 | missing_max_age | missing flag | 0.273 | 0.259 | < 0.001 | yes |
| 6 | n_missing | numeric | 0.267 | 0.260 | < 0.001 | yes |
| 7 | job_type | categorical | 0.217 | 0.207 | < 0.001 | yes |
| 8 | missing_education | missing flag | 0.216 | 0.205 | < 0.001 | yes |
| 9 | body_words | numeric | 0.213 | 0.206 | < 0.001 | yes |
| 10 | max_age | numeric | 0.208 | 0.194 | < 0.001 | yes |
| 11 | experience | categorical | 0.208 | 0.212 | < 0.001 | yes |
| 12 | salary_lo | numeric | 0.159 | 0.148 | < 0.001 | yes |
| 13 | education | categorical | 0.156 | 0.148 | < 0.001 | yes |
| 14 | missing_salary_type | missing flag | 0.154 | 0.121 | < 0.001 | yes |
| 15 | vacancy | numeric | 0.152 | 0.111 | < 0.001 | yes |
| 16 | salary_type | categorical | 0.136 | 0.121 | < 0.001 | yes |
| 17 | missing_benefit | missing flag | 0.133 | 0.128 | < 0.001 | yes |
| 18 | salary_hi | numeric | 0.127 | 0.128 | < 0.001 | yes |
| 19 | contact_type | categorical | 0.114 | 0.114 | < 0.001 | yes |
| 20 | gender | categorical | 0.104 | 0.111 | < 0.001 | yes |
| 21 | missing_vacancy | missing flag | 0.087 | 0.081 | < 0.001 | yes |
| 22 | missing_gender | missing flag | 0.078 | 0.083 | < 0.001 | yes |
| 23 | missing_job_type | missing flag | 0.073 | 0.078 | < 0.001 | yes |
| 24 | missing_contact_type | missing flag | 0.073 | 0.076 | < 0.001 | yes |
| 25 | min_age | numeric | 0.067 | 0.060 | < 0.001 | yes |
| 26 | missing_experience | missing flag | 0.052 | 0.034 | < 0.001 | yes |
| 27 | missing_certification | missing flag | 0.036 | 0.038 | 0.002 | yes |
| 28 | missing_contact_name | missing flag | 0.000 | 0.000 | 0.520 | no |
| 29 | missing_body | missing flag | – | – | – | no |
| 30 | missing_location | missing flag | – | – | – | no |
| 31 | missing_phone | missing flag | – | – | – | no |
| 32 | missing_title | missing flag | – | – | – | no |

## Nhận xét

- **B12 và H10 (2–3 câu cho báo cáo):** Giữa các biến số, chỉ lương thấp và lương cao có tương quan Spearman rõ (0,60
  trên 6.364 cặp); các cặp khác đều dưới 0,36, và VIF lớn nhất chỉ 1,70 (ngưỡng cảnh báo 5), nên không có
  multicollinearity cần xử lý. Biến liên quan nhất với nhãn là cờ thiếu trường: 5 hạng đầu đều là cờ thiếu (lương cao,
  tên công ty, tuổi thấp, lương thấp, tuổi cao; V hiệu chỉnh 0,27–0,35), rồi đến số trường thiếu (0,27), `job_type`
  (0,22) và `experience` (0,21). Vì WARNING được định nghĩa là tin thiếu thông tin, mô hình có thể học "đường tắt" này
  thay vì học nội dung.
- **Hai cặp được issue yêu cầu xem:** `min_age` với `max_age` có rho = 0,14 (6.058 cặp) và `salary_lo` với `salary_hi`
  có rho = 0,60 (6.364 cặp). VIF của cả bốn biến này dưới 1,8 trong cả hai cách tính (giá trị gốc và hạng), nên chưa có
  cặp nào cần gộp hay bỏ.
- **VIF chỉ tính trên 2.564 tin (30,4% train)**, vì cần đủ cả 7 giá trị mà `vacancy` chỉ có ở 3.672 tin (43,5%) và
  lương, tuổi cũng thiếu. Đây là tập tin có điền đầy đủ thông tin, không đại diện cho toàn train; VIF của biến số
  trên toàn train chưa đo được.
- **Đường tắt cờ thiếu trường đã có bằng chứng ở H2:** hồi quy logistic chỉ dùng 19 cờ thiếu trường (`results.csv`, mã
  `H2-missing-lr`, CV 5 fold) đạt Macro F1 0,4775, so với 0,2015 của đoán lớp đa số và 0,6212 của TF-IDF (P0); F1 của
  WARNING là 0,5383 (đoán lớp đa số: 0). Vì vậy các cờ này nên được xem là tín hiệu có sẵn trong dữ liệu chứ không phải
  bằng chứng mô hình hiểu nội dung. Khi báo cáo #39 (TF-IDF cộng đặc trưng rủi ro), cần ghi rõ phần tăng đến từ cờ thiếu
  trường hay từ từ khóa.
- **`n_missing` là tổng của 19 cờ thiếu**, nên hạng 6 của nó không độc lập với các cờ ở trên (số trường thiếu cao thì
  các cờ thiếu cũng bật). `body_words` (0,21) ngang `max_age` (0,21) và lớn hơn `salary_lo` (0,16).
- **Thuộc tính phân loại:** `job_type` (V hiệu chỉnh 0,217; 25 mức sau khi gộp chuỗi có dưới 30 tin vào "(other)"),
  `experience` (0,208), `education` (0,156), `salary_type` (0,136), `contact_type` (0,114), `gender` (0,104). Với
  `education` và `contact_type`, lần lượt 14,3% và 11,1% ô có số kỳ vọng dưới 5, vẫn dưới ngưỡng 20% nên p dùng được.
  V hiệu chỉnh gần V thô (ví dụ `job_type`: 0,217 so với 0,224), nên số mức không làm xếp hạng lệch đáng kể.
- **Tin đăng lại có ảnh hưởng nhỏ đến thứ hạng:** khi chỉ giữ một tin mỗi cụm gần trùng (7.410 cụm), độ mạnh thay đổi
  không quá 0,05; phần lớn giảm (`missing_experience` 0,052 → 0,034, `missing_salary_type` 0,154 → 0,121, `vacancy`
  0,152 → 0,111) và có biến tăng nhẹ (`missing_max_salary` 0,346 → 0,355). Các cờ thiếu lương, công ty, tuổi vẫn đứng
  đầu.
- **Cờ không kiểm định được:** `missing_title`, `missing_body`, `missing_location`, `missing_phone` không tin nào bị
  trống nên không có phương sai. `missing_contact_name` không có ý nghĩa (p = 0,52, 50% ô có số kỳ vọng dưới 5).
- **Giới hạn:** đây là quan hệ mô tả trên train, không phải bằng chứng đặc trưng làm tăng Macro F1 (xem #39). Với n lớn,
  p gần như luôn dưới ngưỡng Bonferroni (27/28 kiểm định đạt), nên thứ hạng nên đọc theo độ mạnh (V, sqrt(eta²)) chứ
  không theo p. Mọi độ mạnh đều dưới 0,35, mức yếu đến vừa theo quy ước thường dùng. So sánh giữa V (phân loại) và
  sqrt(eta²) (biến số) chỉ là xấp xỉ.
