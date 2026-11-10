# B13: outliers, invalid and inconsistent values (train, v2)

Checks only: no post in the v2 data is deleted or changed (v2 stays identical to the ViReCAX source; flagged values are handled at the feature step). Duplicates are covered by B9 (#9). `vacancy`, `min_age`, `max_age` via `pd.to_numeric`; low / high salary = `salary_lo` / `salary_hi` from `src/features/salary.py` (#17), million VND/month. Examples show only the checked fields (no title, body, name or phone). This file holds counts only: post ids are part of the ViReCAX data, which may not be redistributed.

## B13 table

One row per problem. `posts` = flagged posts; `clusters` = distinct near-duplicate clusters (`cluster_id`) among them, so a problem seen in few clusters comes from few distinct posts (e.g. one post re-posted 5 times). `% of train` = flagged posts / all 8437 train posts (the IQR table below uses posts with a value of that variable instead, so the same outlier rate differs). `clean / warning / seeding` = flagged posts in each label (train: 3654 / 2767 / 2016).

| problem (train) | type | posts | clusters | % of train | clean / warning / seeding | example (fields only, no personal data) | handling / plan |
|---|---|---|---|---|---|---|---|
| IQR outlier: vacancy | outlier | 312 | 242 | 3.7 | 74 / 142 / 96 | vacancy="50" | Keep (descriptive check, not a deletion rule) |
| IQR outlier: min_age | outlier | 764 | 752 | 9.06 | 424 / 149 / 191 | min_age="25" | Keep (descriptive check, not a deletion rule) |
| IQR outlier: max_age | outlier | 0 | 0 | 0.0 | 0 / 0 / 0 | - | Keep (descriptive check, not a deletion rule) |
| IQR outlier: salary_lo | outlier | 676 | 590 | 8.01 | 188 / 365 / 123 | min_salary="16.000.000"; salary_type="Theo tháng" | Keep (descriptive check, not a deletion rule) |
| IQR outlier: salary_hi | outlier | 422 | 393 | 5.0 | 107 / 167 / 148 | max_salary="35.000.000"; salary_type="Theo tháng" | Keep (descriptive check, not a deletion rule) |
| vacancy is not a number | invalid | 3 | 3 | 0.04 | 1 / 0 / 2 | vacancy="7.500.000" | Looks like a salary typed into vacancy; NaN via to_numeric, kept as missing at the feature step |
| vacancy = 999 (placeholder) | invalid | 5 | 1 | 0.06 | 0 / 4 / 1 | vacancy="999"; job_type="Lái xe, phụ xe" | Set to missing at the feature step (a placeholder, not a head count) |
| age outside [15, 65] | invalid | 4 | 4 | 0.05 | 2 / 0 / 2 | min_age="18"; max_age="70" | Clip to 65 at the feature step |
| min_age 15-17 (minor worker) | note | 6 | 4 | 0.07 | 0 / 6 / 0 | min_age="16"; max_age="52"; job_type="Lái xe, phụ xe" | Valid by law (restricted work); keep |
| min_age > max_age | invalid | 0 | 0 | 0.0 | 0 / 0 / 0 | - | Swap if any appear |
| min_age = max_age | note | 6 | 6 | 0.07 | 1 / 5 / 0 | min_age="31"; max_age="31" | Valid (one exact age); keep |
| salary min > max after normalization | invalid | 11 | 11 | 0.13 | 2 / 8 / 1 | min_salary="700"; max_salary="15.000.000"; salary_type="Theo ngày" | In 6 of 11 posts a bare number (18-32) in min_salary sits next to a max_salary of a few million (monthly); salary.py swaps the bounds, so the bare number becomes a high salary of 18-32 million: the doubtful value is the high bound. Plan: drop the bare number instead of swapping (salary.py change in a separate issue after the report) |
| salary = 0 | invalid | 0 | 0 | 0.0 | 0 / 0 / 0 | - | salary.py treats 0 as not given |
| salary unreadable: bare 100-999 per month (unit unknown) | invalid | 39 | 34 | 0.46 | 7 / 31 / 1 | min_salary="250"; max_salary="450"; salary_type="Theo tháng" | NaN (status out_of_range): 500 could be 500 thousand or 500 million |
| salary unreadable: outside 0.5-500 million/month after conversion | invalid | 4 | 4 | 0.05 | 0 / 4 / 0 | min_salary="5.85"; max_salary="6.85"; salary_type="Theo ngày" | NaN (status out_of_range) |
| job_type: several groups joined by ';' | inconsistent | 423 | 400 | 5.01 | 166 / 201 / 56 | job_type="Kỹ sư xây dựng, cơ khí; Thợ in" | Split on ';' into the 27 groups (multi-hot) instead of using the joined string |
| job_type: 20+ groups selected | inconsistent | 7 | 3 | 0.08 | 0 / 7 / 0 | 27 groups, starting "Bán hàng; Người giúp việc, tạp vụ; Lái x..." | Treat as 'unspecified' (selecting nearly every group carries no information) |
| job_type: same group listed twice | inconsistent | 16 | 11 | 0.19 | 0 / 15 / 1 | Kỹ sư xây dựng, cơ khí (twice) | Deduplicate after splitting |
| location: other spelling of the same place (unmasked strings only) | inconsistent | 2 | 2 | 0.02 | 1 / 1 / 0 | "quận Hoàng Mai, Hà Nội" vs "Quận Hoàng Mai, Hà Nội" | Normalize case and 'Thành phố' -> 'TP.' before grouping; masked strings are not merged |
| location: old district name (Quận 2 / Quận 9 without TP. Thủ Đức) | inconsistent | 5 | 5 | 0.06 | 2 / 1 / 2 | "Quận 2, TP.HCM" | Map to 'TP. Thủ Đức - Quận 2/9, TP.HCM' |
| location: province unknown (masked or missing) | inconsistent | 626 | 569 | 7.42 | 288 / 209 / 129 | "Quận <XXX>" | Use 'unknown' province; cannot be recovered (masked by ViReCAX) |
| salary_type hour/day but amount is a monthly salary | inconsistent | 138 | 138 | 1.64 | 39 / 90 / 9 | min_salary="4.000.000"; max_salary="8.000.000"; salary_type="Theo giờ" | salary.py re-reads these as monthly (see H4_salary_status.md) |

## 1. Outliers (IQR rule, k = 1.5)

Outlier = value < Q1 - 1.5 x IQR or > Q3 + 1.5 x IQR, on posts with a value. `% of values` and `% <label>` = flagged / posts (of that label) with a value.

| variable (train) | values | Q1 | Q3 | IQR | lower fence | upper fence | below | above | % of values | % clean | % warning | % seeding |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vacancy | 3672 | 2 | 6 | 4 | -4 | 12 | 0 | 312 | 8.5 | 4.9 | 12.4 | 9.3 |
| min_age | 6618 | 18 | 20 | 2 | 15 | 23 | 0 | 764 | 11.5 | 13.1 | 9 | 11 |
| max_age | 6097 | 34 | 55 | 21 | 2.5 | 86.5 | 0 | 0 | 0 | 0 | 0 | 0 |
| salary_lo | 7236 | 6 | 8.2 | 2.2 | 2.7 | 11.5 | 86 | 590 | 9.3 | 5.5 | 19 | 6.6 |
| salary_hi | 6589 | 8 | 15 | 7 | -2.5 | 25.5 | 0 | 422 | 6.4 | 3.3 | 10.5 | 8.3 |

Same rates with one post per near-duplicate cluster (the first post of each `cluster_id`; fences unchanged):

| variable (one post per cluster) | % clean | % warning | % seeding |
|---|---|---|---|
| vacancy | 5.1 | 9.3 | 8.2 |
| min_age | 14 | 9.9 | 12.2 |
| max_age | 0 | 0 | 0 |
| salary_lo | 5.7 | 17.6 | 6.2 |
| salary_hi | 3.3 | 11.7 | 8.6 |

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

Age range [15, 65]: 15 = minimum working age (Labour Code 2019); 65 = above the highest retirement age (62 for men from 2028, 60 for women from 2035) by a margin. Inverted salary: each salary field is read on its own with `salary.py`, and the smallest amount in `min_salary` is compared with the largest in `max_salary` (`parse_salary` swaps inverted bounds, so the check must come before it). Counts are in the B13 table.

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

`location`: 393 distinct strings, nearly consistent once masking is set aside. Spellings are compared on unmasked strings only: a masked name ("TP. <XXX>", "Thành phố <XXX>") does not tell whether two strings are the same place, so the 133 masked strings are not merged. The main problem is masking: 7.4% of posts have no readable province (no comma, or the part after the last comma is masked). This differs from the 14.2% in B11, which counts posts with `<XXX>` anywhere in `location` (a masked district with a readable province counts there but not here).

Salary units depend on `salary_type`: the same field holds full VND for monthly pay, but bare thousands for hourly or daily pay ("25" per hour = 25 thousand VND). Format of `min_salary` by `salary_type`:

| salary_type \ min_salary format | bare 100-999 | bare < 100 | empty | grouped VND (7.000.000) |
|---|---|---|---|---|
| (empty) | 0 | 0 | 188 | 0 |
| Lương khoán | 11 | 3 | 64 | 188 |
| Theo giờ | 8 | 226 | 43 | 64 |
| Theo ngày | 106 | 7 | 33 | 69 |
| Theo tháng | 42 | 55 | 810 | 6520 |

## Flagged posts kept as is

Invalid values found, by check (posts). None is changed in v2; the post ids are written only to `data/interim/b13_flagged_ids.csv` (not in the repository).

- vacancy is not a number: 3
- vacancy = 999 (placeholder): 5
- age outside [15, 65]: 4
- min_age > max_age: 0
- salary min > max after normalization: 11
- salary = 0: 0
- salary unreadable: bare 100-999 per month (unit unknown): 39
- salary unreadable: outside 0.5-500 million/month after conversion: 4

## Nhận xét

- Quy tắc IQR chỉ dùng để sàng lọc, không để xóa: `min_age` dồn ở 18–20 (IQR = 2) nên mọi tuổi từ 24 trở lên bị đánh dấu (764 tin), dù đó là tuổi hợp lệ (ví dụ việc giúp việc nhận người 50–57 tuổi); ngược lại `max_age` trải rộng nên không có ngoại lệ nào. Ngoại lệ thật nằm ở `vacancy` (999 là giá trị giữ chỗ, 3 ô là số tiền) và ở hai đầu của lương. Tỉ lệ ngoại lệ có vẻ cao hơn ở WARNING: 12,4% tin có `vacancy` và 19,0% tin có lương thấp, so với 4,9% và 5,5% ở CLEAN; lấy một tin mỗi cụm tin gần trùng thì còn 9,3% so với 5,1% và 17,6% so với 5,7%, chiều chênh lệch vẫn giữ.
- Giá trị không hợp lệ rất ít: không có tuổi tối thiểu > tối đa, không có lương bằng 0; 4 tin tuổi tối đa 70, 11 tin lương tối thiểu > tối đa, 43 tin lương không đọc được. Trong 11 tin lương ngược, 6 tin có số trần 18–32 ở `min_salary` cạnh `max_salary` vài triệu, sau khi `salary.py` đổi chỗ thành lương cao 18–32 triệu, nên mức đáng ngờ là lương cao. Phần lớn các tin này là WARNING (35/43 tin lương không đọc được, thuộc 38 cụm; 8/11 tin lương ngược), gợi ý rằng lỗi nhập có thể đi kèm tin mập mờ thông tin, nhưng chưa đủ để kết luận: nhiều nhóm chỉ gồm vài cụm tin gần trùng, ví dụ 5 tin `vacancy` = 999 là một tin đăng lại (1 cụm, 4 tin WARNING và 1 tin SEEDING), 6 tin nhận người 16–17 tuổi thuộc 4 cụm. Vì vậy chỉ đánh dấu, không sửa hay bỏ tin (v2 giữ khớp bản gốc ViReCAX); giá trị lỗi xử lý ở bước làm đặc trưng.
- `job_type` có 120 giá trị (kể cả trống) vì một tin chọn được nhiều ngành và mỗi tổ hợp thành một chuỗi mới; tách theo ";" thì còn đúng 27 nhóm như thẻ dữ liệu. Tin chọn cả 27 nhóm (7 tin, 3 cụm) và tin lặp nhóm (16 tin, 11 cụm, 15 là WARNING) cũng chỉ đến từ ít tin gốc. `location` gần như đồng nhất: trong các chuỗi không bị che chỉ 2 tin viết khác (chữ thường, "quận Hoàng Mai, Hà Nội") và 5 tin dùng tên quận cũ; vấn đề chính là 626 tin (7,4%) mất tỉnh/thành do bị che. Đơn vị lương đổi theo `salary_type` ("25" theo giờ là 25 nghìn, "7.000.000" theo tháng là đồng), và 138 tin ghi theo giờ/ngày nhưng mức lương là lương tháng.
