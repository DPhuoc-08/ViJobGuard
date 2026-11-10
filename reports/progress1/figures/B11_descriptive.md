# B11: descriptive statistics (train, v2)

## Overview

Posts per split, from `B2_funnel.md`:

| split | raw (ViReCAX) | kept (v2) |
|---|---|---|
| train | 8437 | 8437 |
| val | 1205 | 1000 |
| test | 2412 | 1988 |
| total | 12054 | 11425 |

Attributes: 26 original ViReCAX columns = `recruitment_id` + 19 input fields + 6 label columns (`label`, `explanation`, 4 aspect labels). The split files also carry columns added by the pipeline (`text_orig`, `text_base`, `text`, `cluster_id`, `cluster_size`, `max_sim_train`, `fold`, `split`), which are not counted.

Missing = empty cell after base cleaning, as in H2 (`H2_missing.md` has the rate of each field by label):

| columns (train) | columns | % empty cells | % posts with >= 1 empty |
|---|---|---|---|
| 19 input fields | 19 | 18.2 | 90.0 |
| 6 label columns | 6 | 0.0 | 0.0 |
| all 26 original columns | 26 | 13.3 | 90.0 |

| input field (train) | kind | % empty | distinct values |
|---|---|---|---|
| title | free text (#75, #76) | 0.0 | 8326 |
| job_type | multi-select, 27 groups (B13) | 0.6 | 119 |
| body | free text (#75, #76) | 0.0 | 8424 |
| experience | categorical (few values) | 20.6 | 7 |
| education | categorical (few values) | 25.1 | 6 |
| certification | free text (#75, #76) | 74.2 | 1150 |
| benefit | free text (#75, #76) | 67.7 | 1936 |
| company_name | name (free text) | 13.3 | 111 |
| location | categorical (many values) | 0.0 | 393 |
| phone | masked by ViReCAX | 0.0 | 507 |
| contact_name | masked by ViReCAX | 0.0 | 1905 |
| vacancy | numeric (to_numeric) | 56.4 | 48 |
| contact_type | categorical (few values) | 0.6 | 8 |
| salary_type | categorical (few values) | 2.2 | 4 |
| min_salary | salary text (salary.py) | 13.5 | 238 |
| max_salary | salary text (salary.py) | 21.5 | 227 |
| gender | categorical (few values) | 0.5 | 4 |
| min_age | numeric (to_numeric) | 21.6 | 30 |
| max_age | numeric (to_numeric) | 27.7 | 48 |

## Numeric variables

`vacancy`, `min_age`, `max_age`: `pd.to_numeric` (a value that cannot be converted counts as missing). Low / high salary: `salary_lo` / `salary_hi` from `src/features/salary.py` (#17), million VND/month; a bound that cannot be read is missing (salary status out_of_range, mostly a bare 100-999 monthly amount whose unit is unknown; or a bare number such as "900" next to a high bound of a few million, so only the high bound is read; train has no "thỏa thuận" post). `% empty` = the raw field is empty (`min_salary`, `max_salary` for salary), as in H2; `% missing` = no numeric value. Variance is the sample variance (n - 1); Q1, Q3 use linear interpolation; IQR = Q3 - Q1.

| variable (train) | values | % empty | % missing | mean | median | variance | min | max | Q1 | Q3 | IQR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vacancy | 3672 | 56.4 | 56.5 | 9.43 | 4 | 1850.59 | 1 | 999 | 2 | 6 | 4 |
| min_age | 6618 | 21.6 | 21.6 | 19.97 | 18 | 13.17 | 16 | 57 | 18 | 20 | 2 |
| max_age | 6097 | 27.7 | 27.7 | 42.51 | 40 | 131.87 | 18 | 70 | 34 | 55 | 21 |
| salary_lo | 7236 | 13.5 | 14.2 | 7.82 | 7.5 | 19.2 | 0.52 | 70 | 6 | 8.2 | 2.2 |
| salary_hi | 6589 | 21.5 | 21.9 | 14.32 | 10 | 487.25 | 0.52 | 500 | 8 | 15 | 7 |

By label:

| variable / label (train) | values | % empty | % missing | mean | median | variance | min | max | Q1 | Q3 | IQR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vacancy / clean | 1498 | 59 | 59 | 5.62 | 3 | 284.25 | 1 | 500 | 2 | 5 | 3 |
| vacancy / warning | 1141 | 58.8 | 58.8 | 14.13 | 4 | 4039.06 | 1 | 999 | 2 | 8 | 6 |
| vacancy / seeding | 1033 | 48.7 | 48.8 | 9.75 | 4 | 1663.25 | 1 | 999 | 2 | 6 | 4 |
| min_age / clean | 3226 | 11.7 | 11.7 | 20.15 | 18 | 15.23 | 18 | 53 | 18 | 20 | 2 |
| min_age / warning | 1656 | 40.2 | 40.2 | 19.63 | 18 | 10.48 | 16 | 55 | 18 | 20 | 2 |
| min_age / seeding | 1736 | 13.9 | 13.9 | 19.98 | 19 | 11.73 | 18 | 57 | 18 | 20 | 2 |
| max_age / clean | 2950 | 19.3 | 19.3 | 40.04 | 40 | 119.23 | 18 | 70 | 30 | 50 | 20 |
| max_age / warning | 1515 | 45.2 | 45.2 | 44.35 | 45 | 138.17 | 18 | 65 | 35 | 55 | 20 |
| max_age / seeding | 1632 | 19 | 19 | 45.27 | 45 | 127.27 | 18 | 70 | 35 | 55 | 20 |
| salary_lo / clean | 3441 | 5.5 | 5.8 | 7.14 | 7 | 9.83 | 1 | 50 | 5.2 | 8 | 2.8 |
| salary_lo / warning | 1918 | 28.9 | 30.7 | 8.94 | 7.6 | 36.34 | 0.52 | 70 | 6.5 | 9 | 2.5 |
| salary_lo / seeding | 1877 | 6.7 | 6.9 | 7.95 | 7.5 | 16.73 | 1 | 70 | 6.5 | 8 | 1.5 |
| salary_hi / clean | 3216 | 11.8 | 12 | 12.16 | 10 | 264.07 | 1 | 500 | 8 | 13 | 5 |
| salary_hi / warning | 1585 | 41.9 | 42.7 | 16.78 | 10.5 | 635.24 | 0.52 | 500 | 8.5 | 15 | 6.5 |
| salary_hi / seeding | 1788 | 11.2 | 11.3 | 16.01 | 10 | 741.57 | 1 | 500 | 8.7 | 15 | 6.3 |

## Categorical attributes (figure `H7_attribute_dist.png`)

| field (train) | value | posts | % |
|---|---|---|---|
| salary_type | Theo tháng | 7427 | 88.0 |
| salary_type | Theo giờ | 341 | 4.0 |
| salary_type | Lương khoán | 266 | 3.2 |
| salary_type | Theo ngày | 215 | 2.5 |
| salary_type | (trống) | 188 | 2.2 |
| contact_type | Toàn thời gian | 6202 | 73.5 |
| contact_type | Bán thời gian | 902 | 10.7 |
| contact_type | Làm theo ca | 872 | 10.3 |
| contact_type | Khác | 167 | 2.0 |
| contact_type | Theo hợp đồng/Tư vấn | 99 | 1.2 |
| contact_type | Theo sản phẩm/Làm tại nhà | 72 | 0.9 |
| contact_type | Thời vụ | 61 | 0.7 |
| contact_type | Thực tập | 10 | 0.1 |
| contact_type | (trống) | 52 | 0.6 |
| gender | Không yêu cầu | 5252 | 62.2 |
| gender | Nam | 1576 | 18.7 |
| gender | Nữ | 1528 | 18.1 |
| gender | Không muốn tiết lộ | 37 | 0.4 |
| gender | (trống) | 44 | 0.5 |
| education | Trung học | 1747 | 20.7 |
| education | Trung cấp/Nghề | 523 | 6.2 |
| education | Cao đẳng | 319 | 3.8 |
| education | Đại học | 93 | 1.1 |
| education | Sau đại học | 9 | 0.1 |
| education | Khác | 3625 | 43.0 |
| education | (trống) | 2121 | 25.1 |
| experience | Không yêu cầu | 1688 | 20.0 |
| experience | < 1 năm | 3517 | 41.7 |
| experience | 1-2 năm | 852 | 10.1 |
| experience | 2-3 năm | 129 | 1.5 |
| experience | 3-5 năm | 190 | 2.3 |
| experience | 5-10 năm | 147 | 1.7 |
| experience | > 10 năm | 175 | 2.1 |
| experience | (trống) | 1739 | 20.6 |

Top 10 `job_type` and `location` values (as written, as in H4; equal counts ordered by name):

| field (train) | value | posts | % |
|---|---|---|---|
| job_type | Bán hàng | 1591 | 18.9 |
| job_type | Kinh doanh | 803 | 9.5 |
| job_type | Lao động phổ thông khác | 701 | 8.3 |
| job_type | Người giúp việc, tạp vụ | 621 | 7.4 |
| job_type | Tư vấn, Chăm sóc khách hàng | 499 | 5.9 |
| job_type | Lái xe, phụ xe | 464 | 5.5 |
| job_type | Nhân viên Nhà hàng, khách sạn, quán | 460 | 5.5 |
| job_type | An ninh, bảo vệ | 452 | 5.4 |
| job_type | Giao chở hàng | 401 | 4.8 |
| job_type | Kế toán, thu ngân | 395 | 4.7 |
| location | Quận Tân Bình, TP.HCM | 425 | 5.0 |
| location | Quận Bình Thạnh, TP.HCM | 417 | 4.9 |
| location | Quận Tân Phú, TP.HCM | 415 | 4.9 |
| location | Quận Gò Vấp, TP.HCM | 412 | 4.9 |
| location | Quận Bình Tân, TP.HCM | 396 | 4.7 |
| location | Quận 12, TP.HCM | 390 | 4.6 |
| location | TP. Thủ Đức - Quận Thủ Đức, TP.HCM | 331 | 3.9 |
| location | Quận 1, TP.HCM | 291 | 3.4 |
| location | Quận <XXX> | 286 | 3.4 |
| location | Quận 10, TP.HCM | 268 | 3.2 |

- `job_type` is counted by the full string as written. The field is multi-select: 423 posts join several of the 27 job groups with ";", and each combination is its own string, so "Bán hàng" has 1591 posts as a string but 1625 once the strings are split. Counts per group: B13 (`B13_outliers_invalid.md`, #73).
- `location`: rank 10 is tied: "Quận 10, TP.HCM", "Quận 7, TP.HCM" each have 268 posts; ties are broken by name, so "Quận 10, TP.HCM" is shown.

## Nhận xét

- Dữ liệu thiếu nhiều nhưng không đều: 18,2% ô của 19 trường đầu vào trống và 90,0% tin trống ít nhất một trường, chủ yếu ở `certification` (74,2%), `benefit` (67,7%) và `vacancy` (56,4%); 6 cột nhãn không trống ô nào. Với lương, "% missing" cao hơn "% empty" một chút (14,2% so với 13,5% ở lương thấp): 63 tin có điền `min_salary` nhưng không có lương thấp, gồm 41 tin không đọc được lương (trạng thái out_of_range, chủ yếu số trần 100–999 theo tháng, không rõ nghìn hay triệu) và 22 tin ghi số trần kiểu "900" cạnh lương cao vài triệu nên chỉ đọc được mức cao. Train không có tin nào ghi "thỏa thuận".
- Các biến số lệch phải và có giá trị nhập sai, nên trung vị và IQR đáng tin hơn mean và variance: `vacancy` có trung vị 4 nhưng mean 9,43 và variance 1.850,6, do 147 tin ghi trên 30 người, trong đó 5 tin ghi 999 (bỏ 5 tin này thì variance còn 515,7), và 3 ô `vacancy` thực ra là số tiền ("7.500.000"); lương cao có trung vị 10 nhưng mean 14,32, max 500 triệu. Tuổi được ghi theo số tròn: trong số tin có ghi tuổi, 52,4% có tuổi tối thiểu đúng 18 (41,1% trên toàn train) và 75,1% có tuổi tối đa là bội của 5.
- Các trường phân loại dồn vào một giá trị: 88,0% lương theo tháng, 73,5% toàn thời gian, 62,2% không yêu cầu giới tính; `education` có 43,0% "Khác" và 25,1% trống, nên hơn hai phần ba số tin không cho biết trình độ (WARNING 76,1% so với CLEAN 64,6%). 10 chuỗi `job_type` nhiều nhất chiếm 75,7% số tin, đếm theo chuỗi nguyên văn; `job_type` là trường đa lựa chọn (27 nhóm ngành nối bằng ";", xem B13), tách ra thì "Bán hàng" tăng từ 1.591 lên 1.625 tin. `location` là quận/huyện, 63,4% tin ở TP.HCM và 14,2% đã bị ViReCAX che tên ("Quận <XXX>").
