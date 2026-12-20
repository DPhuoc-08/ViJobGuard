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

## B12c. Thuộc tính phân loại, nhóm ngành và cờ thiếu với nhãn (chi², Cramér's V)

`job:<nhóm>` là cờ 0/1 cho từng nhóm ngành của `job_type` (trường đa lựa chọn, tách theo ";" như B13; tin chọn từ 20 nhóm trở lên coi là không xác định).
`V adj` = V hiệu chỉnh (Bergsma). `V cluster` = V hiệu chỉnh khi chỉ giữ một tin mỗi cụm gần trùng. `% cells E<5` = tỉ lệ ô có số kỳ vọng dưới 5 (trên 20% thì p không đáng tin).

| Variable | Levels | n | chi2 | dof | p | V | V adj | V cluster | % cells E<5 |
|---|---|---|---|---|---|---|---|---|---|
| missing_max_salary | 2 | 8437 | 1013.0 | 2 | < 0.001 | 0.347 | 0.346 | 0.355 | 0.0 |
| missing_company_name | 2 | 8437 | 898.0 | 2 | < 0.001 | 0.326 | 0.326 | 0.312 | 0.0 |
| missing_min_age | 2 | 8437 | 845.2 | 2 | < 0.001 | 0.317 | 0.316 | 0.299 | 0.0 |
| missing_min_salary | 2 | 8437 | 841.1 | 2 | < 0.001 | 0.316 | 0.315 | 0.308 | 0.0 |
| missing_max_age | 2 | 8437 | 630.1 | 2 | < 0.001 | 0.273 | 0.273 | 0.259 | 0.0 |
| missing_education | 2 | 8437 | 394.0 | 2 | < 0.001 | 0.216 | 0.216 | 0.205 | 0.0 |
| experience | 8 | 8437 | 741.3 | 14 | < 0.001 | 0.210 | 0.208 | 0.212 | 0.0 |
| education | 7 | 8437 | 421.4 | 12 | < 0.001 | 0.158 | 0.156 | 0.148 | 14.3 |
| missing_salary_type | 2 | 8437 | 201.6 | 2 | < 0.001 | 0.155 | 0.154 | 0.121 | 0.0 |
| job:Lái xe, phụ xe | 2 | 8437 | 161.6 | 2 | < 0.001 | 0.138 | 0.138 | 0.098 | 0.0 |
| salary_type | 5 | 8437 | 321.9 | 8 | < 0.001 | 0.138 | 0.136 | 0.121 | 0.0 |
| missing_benefit | 2 | 8437 | 151.9 | 2 | < 0.001 | 0.134 | 0.133 | 0.128 | 0.0 |
| contact_type | 9 | 8437 | 235.5 | 16 | < 0.001 | 0.118 | 0.114 | 0.114 | 11.1 |
| job:Lao động phổ thông khác | 2 | 8437 | 94.7 | 2 | < 0.001 | 0.106 | 0.105 | 0.089 | 0.0 |
| gender | 5 | 8437 | 190.1 | 8 | < 0.001 | 0.106 | 0.104 | 0.111 | 0.0 |
| job:Nhân viên Nhà hàng, khách sạn, quán | 2 | 8437 | 79.6 | 2 | < 0.001 | 0.097 | 0.096 | 0.090 | 0.0 |
| job:Kế toán, thu ngân | 2 | 8437 | 66.6 | 2 | < 0.001 | 0.089 | 0.088 | 0.099 | 0.0 |
| missing_vacancy | 2 | 8437 | 65.3 | 2 | < 0.001 | 0.088 | 0.087 | 0.081 | 0.0 |
| missing_gender | 2 | 8437 | 52.8 | 2 | < 0.001 | 0.079 | 0.078 | 0.083 | 0.0 |
| missing_job_type | 2 | 8437 | 47.4 | 2 | < 0.001 | 0.075 | 0.073 | 0.078 | 0.0 |
| missing_contact_type | 2 | 8437 | 46.4 | 2 | < 0.001 | 0.074 | 0.073 | 0.076 | 0.0 |
| job:Ngành nghề khác | 2 | 8437 | 38.0 | 2 | < 0.001 | 0.067 | 0.065 | 0.074 | 0.0 |
| job:Kinh doanh | 2 | 8437 | 36.0 | 2 | < 0.001 | 0.065 | 0.063 | 0.070 | 0.0 |
| job:Giám đốc, Quản lý, Trưởng phòng | 2 | 8437 | 35.9 | 2 | < 0.001 | 0.065 | 0.063 | 0.067 | 0.0 |
| job:Tư vấn, Chăm sóc khách hàng | 2 | 8437 | 35.6 | 2 | < 0.001 | 0.065 | 0.063 | 0.053 | 0.0 |
| job:Bếp, pha chế | 2 | 8437 | 27.1 | 2 | < 0.001 | 0.057 | 0.055 | 0.049 | 0.0 |
| missing_experience | 2 | 8437 | 24.8 | 2 | < 0.001 | 0.054 | 0.052 | 0.034 | 0.0 |
| job:May mặc, giầy da | 2 | 8437 | 24.1 | 2 | < 0.001 | 0.053 | 0.051 | 0.057 | 0.0 |
| job:Thợ in | 2 | 8437 | 20.9 | 2 | < 0.001 | 0.050 | 0.047 | 0.049 | 0.0 |
| job:Bán hàng | 2 | 8437 | 20.3 | 2 | < 0.001 | 0.049 | 0.047 | 0.033 | 0.0 |
| job:Cắt tóc, gội đầu, làm móng | 2 | 8437 | 17.0 | 2 | < 0.001 | 0.045 | 0.042 | 0.040 | 0.0 |
| job:Giao chở hàng | 2 | 8437 | 16.4 | 2 | < 0.001 | 0.044 | 0.041 | 0.031 | 0.0 |
| job:Giáo viên, gia sư | 2 | 8437 | 14.4 | 2 | < 0.001 | 0.041 | 0.038 | 0.032 | 0.0 |
| job:Công nghệ thông tin | 2 | 8437 | 14.2 | 2 | < 0.001 | 0.041 | 0.038 | 0.040 | 0.0 |
| missing_certification | 2 | 8437 | 12.7 | 2 | 0.002 | 0.039 | 0.036 | 0.038 | 0.0 |
| job:Thợ mộc | 2 | 8437 | 11.7 | 2 | 0.003 | 0.037 | 0.034 | 0.034 | 0.0 |
| job:Kỹ sư điện, điện tử | 2 | 8437 | 10.6 | 2 | 0.005 | 0.035 | 0.032 | 0.033 | 0.0 |
| job:Kỹ sư xây dựng, cơ khí | 2 | 8437 | 10.2 | 2 | 0.006 | 0.035 | 0.031 | 0.035 | 0.0 |
| job:Việc làm bán thời gian | 2 | 8437 | 9.9 | 2 | 0.007 | 0.034 | 0.031 | 0.036 | 0.0 |
| job:Marketing, PR, quảng cáo | 2 | 8437 | 9.2 | 2 | 0.010 | 0.033 | 0.029 | 0.034 | 0.0 |
| job:Massage, Thẩm mỹ | 2 | 8437 | 7.9 | 2 | 0.020 | 0.031 | 0.026 | 0.027 | 0.0 |
| job:Người giúp việc, tạp vụ | 2 | 8437 | 6.4 | 2 | 0.041 | 0.028 | 0.023 | 0.008 | 0.0 |
| job:Y dược | 2 | 8437 | 4.2 | 2 | 0.120 | 0.022 | 0.016 | 0.025 | 0.0 |
| job:An ninh, bảo vệ | 2 | 8437 | 0.9 | 2 | 0.634 | 0.010 | 0.000 | 0.000 | 0.0 |
| job:Công nhân | 2 | 8437 | 1.0 | 2 | 0.604 | 0.011 | 0.000 | 0.000 | 0.0 |
| job:NV Văn phòng, hành chính, nhân sự | 2 | 8437 | 0.2 | 2 | 0.923 | 0.004 | 0.000 | 0.000 | 0.0 |
| missing_contact_name | 2 | 8437 | 1.3 | 2 | 0.520 | 0.012 | 0.000 | 0.000 | 50.0 |
| missing_body | 1 | 8437 | – | 0 | – | – | – | – | – |
| missing_location | 1 | 8437 | – | 0 | – | – | – | – | – |
| missing_phone | 1 | 8437 | – | 0 | – | – | – | – | – |
| missing_title | 1 | 8437 | – | 0 | – | – | – | – | – |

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

Độ mạnh = V hiệu chỉnh (phân loại, cờ thiếu) hoặc sqrt(eta²) (biến số); so sánh giữa hai loại chỉ là xấp xỉ. Ngưỡng Bonferroni = 0.05/54 = 0.0009.

| Rank | Variable | Kind | Strength | Strength (1 per cluster) | p | Significant (Bonferroni) |
|---|---|---|---|---|---|---|
| 1 | missing_max_salary | missing flag | 0.346 | 0.355 | < 0.001 | yes |
| 2 | missing_company_name | missing flag | 0.326 | 0.312 | < 0.001 | yes |
| 3 | missing_min_age | missing flag | 0.316 | 0.299 | < 0.001 | yes |
| 4 | missing_min_salary | missing flag | 0.315 | 0.308 | < 0.001 | yes |
| 5 | missing_max_age | missing flag | 0.273 | 0.259 | < 0.001 | yes |
| 6 | n_missing | numeric | 0.267 | 0.260 | < 0.001 | yes |
| 7 | missing_education | missing flag | 0.216 | 0.205 | < 0.001 | yes |
| 8 | body_words | numeric | 0.213 | 0.206 | < 0.001 | yes |
| 9 | max_age | numeric | 0.208 | 0.194 | < 0.001 | yes |
| 10 | experience | categorical | 0.208 | 0.212 | < 0.001 | yes |
| 11 | salary_lo | numeric | 0.159 | 0.148 | < 0.001 | yes |
| 12 | education | categorical | 0.156 | 0.148 | < 0.001 | yes |
| 13 | missing_salary_type | missing flag | 0.154 | 0.121 | < 0.001 | yes |
| 14 | vacancy | numeric | 0.152 | 0.111 | < 0.001 | yes |
| 15 | job:Lái xe, phụ xe | job group | 0.138 | 0.098 | < 0.001 | yes |
| 16 | salary_type | categorical | 0.136 | 0.121 | < 0.001 | yes |
| 17 | missing_benefit | missing flag | 0.133 | 0.128 | < 0.001 | yes |
| 18 | salary_hi | numeric | 0.127 | 0.128 | < 0.001 | yes |
| 19 | contact_type | categorical | 0.114 | 0.114 | < 0.001 | yes |
| 20 | job:Lao động phổ thông khác | job group | 0.105 | 0.089 | < 0.001 | yes |
| 21 | gender | categorical | 0.104 | 0.111 | < 0.001 | yes |
| 22 | job:Nhân viên Nhà hàng, khách sạn, quán | job group | 0.096 | 0.090 | < 0.001 | yes |
| 23 | job:Kế toán, thu ngân | job group | 0.088 | 0.099 | < 0.001 | yes |
| 24 | missing_vacancy | missing flag | 0.087 | 0.081 | < 0.001 | yes |
| 25 | missing_gender | missing flag | 0.078 | 0.083 | < 0.001 | yes |
| 26 | missing_job_type | missing flag | 0.073 | 0.078 | < 0.001 | yes |
| 27 | missing_contact_type | missing flag | 0.073 | 0.076 | < 0.001 | yes |
| 28 | min_age | numeric | 0.067 | 0.060 | < 0.001 | yes |
| 29 | job:Ngành nghề khác | job group | 0.065 | 0.074 | < 0.001 | yes |
| 30 | job:Kinh doanh | job group | 0.063 | 0.070 | < 0.001 | yes |
| 31 | job:Giám đốc, Quản lý, Trưởng phòng | job group | 0.063 | 0.067 | < 0.001 | yes |
| 32 | job:Tư vấn, Chăm sóc khách hàng | job group | 0.063 | 0.053 | < 0.001 | yes |
| 33 | job:Bếp, pha chế | job group | 0.055 | 0.049 | < 0.001 | yes |
| 34 | missing_experience | missing flag | 0.052 | 0.034 | < 0.001 | yes |
| 35 | job:May mặc, giầy da | job group | 0.051 | 0.057 | < 0.001 | yes |
| 36 | job:Thợ in | job group | 0.047 | 0.049 | < 0.001 | yes |
| 37 | job:Bán hàng | job group | 0.047 | 0.033 | < 0.001 | yes |
| 38 | job:Cắt tóc, gội đầu, làm móng | job group | 0.042 | 0.040 | < 0.001 | yes |
| 39 | job:Giao chở hàng | job group | 0.041 | 0.031 | < 0.001 | yes |
| 40 | job:Giáo viên, gia sư | job group | 0.038 | 0.032 | < 0.001 | yes |
| 41 | job:Công nghệ thông tin | job group | 0.038 | 0.040 | < 0.001 | yes |
| 42 | missing_certification | missing flag | 0.036 | 0.038 | 0.002 | no |
| 43 | job:Thợ mộc | job group | 0.034 | 0.034 | 0.003 | no |
| 44 | job:Kỹ sư điện, điện tử | job group | 0.032 | 0.033 | 0.005 | no |
| 45 | job:Kỹ sư xây dựng, cơ khí | job group | 0.031 | 0.035 | 0.006 | no |
| 46 | job:Việc làm bán thời gian | job group | 0.031 | 0.036 | 0.007 | no |
| 47 | job:Marketing, PR, quảng cáo | job group | 0.029 | 0.034 | 0.010 | no |
| 48 | job:Massage, Thẩm mỹ | job group | 0.026 | 0.027 | 0.020 | no |
| 49 | job:Người giúp việc, tạp vụ | job group | 0.023 | 0.008 | 0.041 | no |
| 50 | job:Y dược | job group | 0.016 | 0.025 | 0.120 | no |
| 51 | job:An ninh, bảo vệ | job group | 0.000 | 0.000 | 0.634 | no |
| 52 | job:Công nhân | job group | 0.000 | 0.000 | 0.604 | no |
| 53 | job:NV Văn phòng, hành chính, nhân sự | job group | 0.000 | 0.000 | 0.923 | no |
| 54 | missing_contact_name | missing flag | 0.000 | 0.000 | 0.520 | no |

Not ranked (constant, no post has the field empty): missing_body, missing_location, missing_phone, missing_title.

## Nhận xét

- **B12 và H10 (2–3 câu cho báo cáo):** Giữa các biến số, chỉ lương thấp và lương cao có tương quan Spearman rõ (0,60
  trên 6.364 cặp); các cặp khác đều dưới 0,36, và VIF lớn nhất chỉ 1,70 (ngưỡng cảnh báo 5), nên không có
  multicollinearity cần xử lý. Biến liên quan nhất với nhãn là cờ thiếu trường: 5 hạng đầu đều là cờ thiếu (lương cao,
  tên công ty, tuổi thấp, lương thấp, tuổi cao; V hiệu chỉnh 0,27–0,35), rồi đến số trường thiếu (0,27), cờ thiếu
  `education` (0,22) và thuộc tính `experience` (0,21); nhóm ngành mạnh nhất chỉ là "Lái xe, phụ xe" (0,14). Vì WARNING được định
  nghĩa là tin thiếu thông tin, mô hình có thể học "đường tắt" này thay vì học nội dung.
- **Hai cặp được issue yêu cầu xem:** `min_age` với `max_age` có rho = 0,14 (6.058 cặp) và `salary_lo` với `salary_hi`
  có rho = 0,60 (6.364 cặp). VIF của cả bốn biến này dưới 1,8 trong cả hai cách tính (giá trị gốc và hạng), nên chưa có
  cặp nào cần gộp hay bỏ.
- **VIF chỉ tính trên 2.564 tin (30,4% train)**, vì cần đủ cả 7 giá trị mà `vacancy` chỉ có ở 3.672 tin (43,5%) và
  lương, tuổi cũng thiếu. Đây là tập tin có điền đầy đủ thông tin, không đại diện cho toàn train; VIF của biến số
  trên toàn train chưa đo được.
- **Đường tắt cờ thiếu trường đã có bằng chứng ở H2** (`H2_missing.md`): hồi quy logistic chỉ dùng 19 cờ thiếu trường
  (CV 5 fold có sẵn) đạt Macro F1 0,478, so với 0,201 của đoán lớp đa số; F1 của WARNING là 0,538. Vì vậy các cờ này
  nên được xem là tín hiệu có sẵn trong dữ liệu chứ không phải bằng chứng mô hình hiểu nội dung.
- **`n_missing` là tổng của 19 cờ thiếu**, nên hạng 6 của nó không độc lập với các cờ ở trên (số trường thiếu cao thì
  các cờ thiếu cũng bật). `body_words` (0,21) ngang `max_age` (0,21) và lớn hơn `salary_lo` (0,16).
- **`job_type` được kiểm định theo nhóm ngành, khớp với B13.** `job_type` là trường đa lựa chọn: 120 chuỗi thực ra là
  tổ hợp của 27 nhóm ngành (B13). Mỗi nhóm thành một cờ 0/1 (`job:<nhóm>`), nhóm lặp trong một tin chỉ tính một lần và
  7 tin chọn 20+ nhóm coi là không xác định (mọi cờ bằng 0), đúng như B13 đề xuất khi làm đặc trưng. Nhóm mạnh nhất là
  "Lái xe, phụ xe" (V hiệu chỉnh 0,138; hạng 15), rồi "Lao động phổ thông khác" (0,105), "Nhân viên Nhà hàng, khách
  sạn, quán" (0,096) và "Kế toán, thu ngân" (0,088); 4 nhóm đầu này đều yếu hơn cờ thiếu lương, tên công ty và tuổi.
  Nhóm "Công nhân", "An ninh, bảo vệ" và "NV Văn phòng, hành chính, nhân sự" không liên quan đến nhãn (V hiệu chỉnh 0,
  p ≥ 0,6). Cờ thiếu `job_type` (tin không chọn ngành nào) có V hiệu chỉnh 0,073.
- **Các thuộc tính phân loại khác:** `experience` (V hiệu chỉnh 0,208), `education` (0,156), `salary_type` (0,136),
  `contact_type` (0,114), `gender` (0,104). Với `education` và `contact_type`, lần lượt 14,3% và 11,1% ô có số kỳ vọng
  dưới 5, vẫn dưới ngưỡng 20% nên p dùng được. V hiệu chỉnh gần V thô (ví dụ `experience`: 0,208 so với 0,210), nên số
  mức không làm xếp hạng lệch đáng kể.
- **Tin đăng lại có ảnh hưởng nhỏ đến thứ hạng:** khi chỉ giữ một tin mỗi cụm gần trùng (7.410 cụm), độ mạnh thay đổi
  không quá 0,05; phần lớn giảm (`missing_experience` 0,052 → 0,034, `missing_salary_type` 0,154 → 0,121, `vacancy`
  0,152 → 0,111, "Lái xe, phụ xe" 0,138 → 0,098) và có biến tăng nhẹ (`missing_max_salary` 0,346 → 0,355). Các cờ thiếu
  lương, công ty, tuổi vẫn đứng đầu.
- **Cờ không kiểm định được:** `missing_title`, `missing_body`, `missing_location`, `missing_phone` không tin nào bị
  trống nên không có phương sai. `missing_contact_name` không có ý nghĩa (p = 0,52, 50% ô có số kỳ vọng dưới 5).
- **Giới hạn:** đây là quan hệ mô tả trên train, không phải bằng chứng đặc trưng làm tăng Macro F1. Với n lớn, p gần
  như luôn dưới ngưỡng Bonferroni (41/54 kiểm định đạt; 13 không đạt gồm 11 nhóm ngành, `missing_certification` và
  `missing_contact_name`), nên thứ hạng nên đọc theo độ mạnh (V, sqrt(eta²)) chứ không theo p. Mọi độ mạnh đều dưới 0,35,
  mức yếu đến vừa theo quy ước thường dùng. So sánh giữa V (phân loại) và sqrt(eta²) (biến số) chỉ là xấp xỉ.

## Ghi chú cho Báo cáo tiến độ 2

Không đưa mục này vào Báo cáo tiến độ 1. Khi báo cáo #39 (TF-IDF cộng đặc trưng rủi ro), cần ghi rõ phần tăng đến từ cờ
thiếu trường hay từ từ khóa, vì 19 cờ thiếu trường một mình đã đạt Macro F1 0,478 (H2). So sánh với kết quả TF-IDF (B8)
cũng thuộc báo cáo 2.
