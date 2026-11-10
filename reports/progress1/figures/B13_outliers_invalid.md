# B13: outliers, invalid and inconsistent values (train, v2)

Checks only: no post in the v2 data is deleted or changed. Duplicates are covered by B9 (#9). `vacancy`, `min_age`, `max_age` via `pd.to_numeric`; low / high salary = `salary_lo` / `salary_hi` from `src/features/salary.py` (#17), million VND/month. Examples show only the checked fields (no title, body, name or phone).

## B13 table

One row per problem. `clean / warning / seeding` = number of flagged posts in each label (train: 3654 / 2767 / 2016).

| problem (train) | type | posts | % of train | clean / warning / seeding | example (fields only, no personal data) | handling / plan |
|---|---|---|---|---|---|---|
| IQR outlier: vacancy | outlier | 312 | 3.7 | 74 / 142 / 96 | vacancy="50" | Keep (descriptive check, not a deletion rule) |
| IQR outlier: min_age | outlier | 764 | 9.06 | 424 / 149 / 191 | min_age="25" | Keep (descriptive check, not a deletion rule) |
| IQR outlier: max_age | outlier | 0 | 0.0 | 0 / 0 / 0 | - | Keep (descriptive check, not a deletion rule) |
| IQR outlier: salary_lo | outlier | 676 | 8.01 | 188 / 365 / 123 | min_salary="16.000.000"; salary_type="Theo tháng" | Keep (descriptive check, not a deletion rule) |
| IQR outlier: salary_hi | outlier | 422 | 5.0 | 107 / 167 / 148 | max_salary="35.000.000"; salary_type="Theo tháng" | Keep (descriptive check, not a deletion rule) |
| vacancy is not a number | invalid | 3 | 0.04 | 1 / 0 / 2 | vacancy="7.500.000" | Already NaN via to_numeric (looks like a salary typed into vacancy); reported to the data owner |
| vacancy = 999 (placeholder) | invalid | 5 | 0.06 | 0 / 4 / 1 | vacancy="999"; job_type="Lái xe, phụ xe" | Treat as missing if vacancy becomes a feature; reported to the data owner |
| age outside [15, 65] | invalid | 4 | 0.05 | 2 / 0 / 2 | min_age="18"; max_age="70" | Keep; clip to 65 or set missing if age becomes a feature |
| min_age 15-17 (minor worker) | note | 6 | 0.07 | 0 / 6 / 0 | min_age="16"; max_age="52"; job_type="Lái xe, phụ xe" | Valid by law (restricted work); keep |
| min_age > max_age | invalid | 0 | 0.0 | 0 / 0 / 0 | - | Swap if any appear |
| min_age = max_age | note | 6 | 0.07 | 1 / 5 / 0 | min_age="31"; max_age="31" | Valid (one exact age); keep |
| salary min > max after normalization | invalid | 11 | 0.13 | 2 / 8 / 1 | min_salary="700"; max_salary="15.000.000"; salary_type="Theo ngày" | salary.py swaps the bounds; most cases are a small bare number in min_salary, so the low bound is doubtful; reported to the data owner |
| salary = 0 | invalid | 0 | 0.0 | 0 / 0 / 0 | - | salary.py treats 0 as not given |
| salary unreadable: bare 100-999 per month (unit unknown) | invalid | 39 | 0.46 | 7 / 31 / 1 | min_salary="250"; max_salary="450"; salary_type="Theo tháng" | NaN (status out_of_range): 500 could be 500 thousand or 500 million |
| salary unreadable: outside 0.5-500 million/month after conversion | invalid | 4 | 0.05 | 0 / 4 / 0 | min_salary="5.85"; max_salary="6.85"; salary_type="Theo ngày" | NaN (status out_of_range) |
| job_type: several groups joined by ';' | inconsistent | 423 | 5.01 | 166 / 201 / 56 | job_type="Kỹ sư xây dựng, cơ khí; Thợ in" | Split on ';' into the 27 groups (multi-hot) instead of using the joined string |
| job_type: 20+ groups selected | inconsistent | 7 | 0.08 | 0 / 7 / 0 | 27 groups, starting "Bán hàng; Người giúp việc, tạp vụ; Lái x..." | Treat as 'unspecified' (selecting nearly every group carries no information) |
| job_type: same group listed twice | inconsistent | 16 | 0.19 | 0 / 15 / 1 | Kỹ sư xây dựng, cơ khí (twice) | Deduplicate after splitting |
| location: other spelling of the same place | inconsistent | 64 | 0.76 | 22 / 34 / 8 | "quận Hoàng Mai, Hà Nội" vs "Quận Hoàng Mai, Hà Nội" | Normalize case and 'Thành phố' -> 'TP.' before grouping |
| location: old district name (Quận 2 / Quận 9 without TP. Thủ Đức) | inconsistent | 5 | 0.06 | 2 / 1 / 2 | "Quận 2, TP.HCM" | Map to 'TP. Thủ Đức - Quận 2/9, TP.HCM' |
| location: province unknown (masked or missing) | inconsistent | 626 | 7.42 | 288 / 209 / 129 | "Quận <XXX>" | Use 'unknown' province; cannot be recovered (masked by ViReCAX) |
| salary_type hour/day but amount is a monthly salary | inconsistent | 138 | 1.64 | 39 / 90 / 9 | min_salary="4.000.000"; max_salary="8.000.000"; salary_type="Theo giờ" | salary.py re-reads these as monthly (see H4_salary_status.md) |

## 1. Outliers (IQR rule, k = 1.5)

Outlier = value < Q1 - 1.5 x IQR or > Q3 + 1.5 x IQR, on posts with a value. `% <label>` = flagged / posts of that label with a value.

| variable (train) | values | Q1 | Q3 | IQR | lower fence | upper fence | below | above | % of values | % clean | % warning | % seeding |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vacancy | 3672 | 2 | 6 | 4 | -4 | 12 | 0 | 312 | 8.5 | 4.9 | 12.4 | 9.3 |
| min_age | 6618 | 18 | 20 | 2 | 15 | 23 | 0 | 764 | 11.5 | 13.1 | 9 | 11 |
| max_age | 6097 | 34 | 55 | 21 | 2.5 | 86.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| salary_lo | 7236 | 6 | 8.2 | 2.2 | 2.7 | 11.5 | 86 | 590 | 9.3 | 5.5 | 19 | 6.6 |
| salary_hi | 6589 | 8 | 15 | 7 | -2.5 | 25.5 | 0 | 422 | 6.4 | 3.3 | 10.5 | 8.3 |

Largest 5 distinct values (and smallest for salary):

| variable (train) | end | value | posts | clean / warning / seeding | most common job_type |
|---|---|---|---|---|---|
| vacancy | max | 999 | 5 | 0 / 4 / 1 | Lái xe, phụ xe |
| vacancy | max | 500 | 4 | 1 / 1 / 2 | Kinh doanh |
| vacancy | max | 200 | 1 | 1 / 0 / 0 | Công nhân |
| vacancy | max | 150 | 2 | 1 / 1 / 0 | Công nhân |
| vacancy | max | 148 | 1 | 0 / 1 / 0 | Bán hàng |
| min_age | max | 57 | 1 | 0 / 0 / 1 | Người giúp việc, tạp vụ |
| min_age | max | 56 | 1 | 0 / 0 / 1 | Lao động phổ thông khác |
| min_age | max | 55 | 2 | 0 / 1 / 1 | Bán hàng |
| min_age | max | 53 | 1 | 1 / 0 / 0 | Người giúp việc, tạp vụ |
| min_age | max | 50 | 5 | 4 / 1 / 0 | Người giúp việc, tạp vụ |
| max_age | max | 70 | 4 | 2 / 0 / 2 | Bán hàng |
| max_age | max | 65 | 73 | 27 / 17 / 29 | Người giúp việc, tạp vụ |
| max_age | max | 64 | 1 | 0 / 1 / 0 | Bán hàng |
| max_age | max | 63 | 1 | 0 / 1 / 0 | An ninh, bảo vệ |
| max_age | max | 62 | 45 | 9 / 9 / 27 | Lao động phổ thông khác |
| salary_lo | max | 70 | 2 | 0 / 1 / 1 | Massage, Thẩm mỹ |
| salary_lo | max | 50 | 8 | 3 / 4 / 1 | Massage, Thẩm mỹ |
| salary_lo | max | 45 | 6 | 0 / 3 / 3 | Bán hàng |
| salary_lo | max | 42 | 1 | 0 / 1 / 0 | Nhân viên Nhà hàng, khách sạn, quán |
| salary_lo | max | 41.6 | 1 | 1 / 0 / 0 | Nhân viên Nhà hàng, khách sạn, quán |
| salary_lo | min | 0.52 | 1 | 0 / 1 / 0 | Nhân viên Nhà hàng, khách sạn, quán |
| salary_lo | min | 0.57 | 2 | 0 / 2 / 0 | Nhân viên Nhà hàng, khách sạn, quán |
| salary_lo | min | 0.78 | 1 | 0 / 1 / 0 | Bán hàng |
| salary_lo | min | 1 | 25 | 8 / 16 / 1 | Kế toán, thu ngân |
| salary_lo | min | 1.2 | 2 | 0 / 2 / 0 | Marketing, PR, quảng cáo |
| salary_hi | max | 500 | 5 | 2 / 1 / 2 | Kinh doanh |
| salary_hi | max | 300 | 3 | 0 / 1 / 2 | Bán hàng |
| salary_hi | max | 250 | 3 | 1 / 0 / 2 | Kinh doanh |
| salary_hi | max | 200 | 15 | 2 / 7 / 6 | Kinh doanh |
| salary_hi | max | 180 | 1 | 0 / 1 / 0 | Tư vấn, Chăm sóc khách hàng |
| salary_hi | min | 0.52 | 1 | 0 / 1 / 0 | Marketing, PR, quảng cáo |
| salary_hi | min | 0.65 | 3 | 0 / 3 / 0 | Nhân viên Nhà hàng, khách sạn, quán |
| salary_hi | min | 0.73 | 1 | 0 / 1 / 0 | Bếp, pha chế |
| salary_hi | min | 1 | 4 | 1 / 1 / 2 | Bán hàng |
| salary_hi | min | 1.04 | 1 | 0 / 1 / 0 | Bán hàng |

## 2. Invalid values

Age range [15, 65]: 15 = minimum working age (Labour Code 2019); 65 = the highest retirement age (62 from 2028) plus a margin. Inverted salary: each salary field is read on its own with `salary.py`, and the smallest amount in `min_salary` is compared with the largest in `max_salary` (`parse_salary` swaps inverted bounds, so the check must come before it). Counts are in the B13 table.

## 3. Inconsistent values

`job_type`: 120 distinct strings including the empty one (119 non-empty), but only 27 job groups once the strings are split on ";": a post can select several groups, and each combination becomes a new string. Posts containing each group:

| job group (train) | posts |
|---|---|
| Bán hàng | 1625 |
| Kinh doanh | 830 |
| Lao động phổ thông khác | 741 |
| Người giúp việc, tạp vụ | 635 |
| Tư vấn, Chăm sóc khách hàng | 524 |
| Lái xe, phụ xe | 484 |
| Nhân viên Nhà hàng, khách sạn, quán | 481 |
| An ninh, bảo vệ | 461 |
| Giao chở hàng | 429 |
| Kế toán, thu ngân | 429 |
| NV Văn phòng, hành chính, nhân sự | 350 |
| Công nhân | 345 |
| Kỹ sư xây dựng, cơ khí | 322 |
| Kỹ sư điện, điện tử | 299 |
| Thợ mộc | 276 |
| Bếp, pha chế | 262 |
| May mặc, giầy da | 154 |
| Ngành nghề khác | 147 |
| Việc làm bán thời gian | 136 |
| Cắt tóc, gội đầu, làm móng | 110 |
| Massage, Thẩm mỹ | 79 |
| Thợ in | 58 |
| Marketing, PR, quảng cáo | 55 |
| Giám đốc, Quản lý, Trưởng phòng | 46 |
| Y dược | 44 |
| Giáo viên, gia sư | 38 |
| Công nghệ thông tin | 38 |

`location`: 393 distinct strings, 382 after lower-casing and treating "Thành phố" as "TP.".

Salary units depend on `salary_type`: the same field holds full VND for monthly pay, but bare thousands for hourly or daily pay ("25" per hour = 25 thousand VND). Format of `min_salary` by `salary_type`:

| salary_type \ min_salary format | bare 100-999 | bare < 100 | empty | grouped VND (7.000.000) |
|---|---|---|---|---|
| (empty) | 0 | 0 | 188 | 0 |
| Lương khoán | 11 | 3 | 64 | 188 |
| Theo giờ | 8 | 226 | 43 | 64 |
| Theo ngày | 106 | 7 | 33 | 69 |
| Theo tháng | 42 | 55 | 810 | 6520 |

## Posts to report to the data owner (recruitment_id)

- vacancy is not a number (3): 68781721, 68195979, 68830093
- vacancy = 999 (placeholder) (5): 68690878, 68702171, 68690932, 68690703, 68702059
- age outside [15, 65] (4): 68861461, 68736295, 68057391, 68079557
- salary min > max after normalization (11): 68837890, 68823045, 68866284, 68803491, 68162827, 68699423, 68856642, 68675769, 68784430, 68858193, 68123183

## Nhận xét

- Quy tắc IQR chỉ dùng để sàng lọc, không để xóa: `min_age` dồn ở 18–20 (IQR = 2) nên mọi tuổi từ 24 trở lên bị đánh dấu (764 tin), dù đó là tuổi hợp lệ (ví dụ việc giúp việc nhận người 50–57 tuổi); ngược lại `max_age` trải rộng nên không có ngoại lệ nào. Ngoại lệ thật nằm ở `vacancy` (999 là giá trị giữ chỗ, 3 ô là số tiền) và ở hai đầu của lương. Tỉ lệ ngoại lệ cao hơn ở WARNING: 12,4% tin có `vacancy` và 19,0% tin có lương thấp, so với 4,9% và 5,5% ở CLEAN.
- Giá trị không hợp lệ rất ít (không có tuổi tối thiểu > tối đa, không có lương bằng 0; 4 tin tuổi tối đa 70, 11 tin lương tối thiểu > tối đa, 43 tin lương không đọc được) nhưng dồn vào WARNING: 35/43 tin lương không đọc được, 8/11 tin lương ngược, 6/6 tin nhận người 16–17 tuổi. Vì WARNING được gán cho tin thiếu hoặc mập mờ thông tin, các lỗi nhập này chính là một phần tín hiệu, nên chỉ đánh dấu, không sửa hay bỏ tin.
- `job_type` có 120 giá trị (kể cả trống) vì một tin chọn được nhiều ngành và mỗi tổ hợp thành một chuỗi mới; tách theo ";" thì còn đúng 27 nhóm như thẻ dữ liệu. 7 tin chọn cả 27 nhóm và 15/16 tin lặp nhóm đều là WARNING. `location` có 393 cách viết, còn 382 sau khi gộp hoa/thường và "Thành phố"/"TP."; 626 tin (7,4%) không còn tỉnh/thành do bị che. Đơn vị lương đổi theo `salary_type` ("25" theo giờ là 25 nghìn, "7.000.000" theo tháng là đồng), và 138 tin ghi theo giờ/ngày nhưng mức lương là lương tháng.
