# B10 (c): salary far above the job-type median (train, v2)

Salary = `salary_mid` (million VND/month) from `src/features/salary.py` (#17); posts without salary are never flagged. Job type = `job_type` as written (as in H4). Medians, Q1, Q3 are computed on **train** posts with salary. A job type needs at least 20 such posts to get its own median; smaller or empty job types use the overall train median (8.6, Q1 7.25, Q3 11).

**Chosen threshold (the example given in #22, not selected by comparing label rates):** salary_mid > 2 x the job-type median. A ratio does not depend on the salary scale of the job type, and the median is robust to outliers. The other rows are shown for comparison only.

## Cell for the B10 table

| salary > 2 x job median | high / with salary | % | 95% CI |
|---|---|---|---|
| clean | 85 / 3499 | 2.4 | 2.0–3.0 |
| warning | 194 / 2023 | 9.6 | 8.4–11.0 |
| seeding | 118 / 1939 | 6.1 | 5.1–7.2 |
| all | 397 / 7461 | 5.3 | 4.8–5.9 |

## All definitions

| % of posts with salary | clean | warning | seeding | all |
|---|---|---|---|---|
| > 2 x job median (chosen) | 2.4 | 9.6 | 6.1 | 5.3 |
| > job Q3 + 1.5 IQR | 3.7 | 12.2 | 6.3 | 6.7 |
| < job median / 2 | 2.9 | 4.4 | 1.3 | 2.9 |
| > 2 x overall median (no job grouping) | 4.3 | 12.8 | 9.5 | 7.9 |

| % of all posts | clean | warning | seeding | all |
|---|---|---|---|---|
| > 2 x job median (chosen) | 2.3 | 7.0 | 5.9 | 4.7 |
| > job Q3 + 1.5 IQR | 3.5 | 8.9 | 6.1 | 5.9 |
| < job median / 2 | 2.8 | 3.2 | 1.2 | 2.6 |
| > 2 x overall median (no job grouping) | 4.1 | 9.4 | 9.2 | 7.0 |

| number of posts | posts | with salary | high (chosen) | fallback median |
|---|---|---|---|---|
| clean | 3654 | 3499 | 85 | 24 |
| warning | 2767 | 2023 | 194 | 81 |
| seeding | 2016 | 1939 | 118 | 14 |
| all | 8437 | 7461 | 397 | 119 |

## Job-type medians used (22 job types with >= 20 posts with salary)

| job_type (train) | posts with salary | median | q1 | q3 |
|---|---|---|---|---|
| Bán hàng | 1525 | 8.1 | 6.25 | 9.0 |
| Kinh doanh | 727 | 13.5 | 10.0 | 19.0 |
| Lao động phổ thông khác | 605 | 8.45 | 8.0 | 9.0 |
| Người giúp việc, tạp vụ | 545 | 8.0 | 6.75 | 8.85 |
| Tư vấn, Chăm sóc khách hàng | 477 | 9.3 | 7.5 | 13.12 |
| An ninh, bảo vệ | 435 | 7.5 | 6.75 | 8.5 |
| Nhân viên Nhà hàng, khách sạn, quán | 415 | 6.75 | 5.0 | 8.5 |
| Giao chở hàng | 377 | 10.5 | 8.5 | 12.0 |
| Lái xe, phụ xe | 351 | 11.5 | 9.5 | 16.0 |
| Công nhân | 329 | 8.6 | 8.0 | 10.4 |
| Kế toán, thu ngân | 317 | 9.0 | 8.0 | 10.5 |
| NV Văn phòng, hành chính, nhân sự | 276 | 9.5 | 8.0 | 11.5 |
| Bếp, pha chế | 222 | 7.0 | 5.72 | 8.5 |
| Thợ mộc; Kỹ sư điện, điện tử; Kỹ sư xây dựng, cơ khí | 214 | 10.32 | 8.5 | 12.5 |
| Việc làm bán thời gian | 120 | 6.7 | 5.74 | 9.0 |
| May mặc, giầy da | 101 | 10.0 | 8.5 | 13.0 |
| Cắt tóc, gội đầu, làm móng | 85 | 10.0 | 8.0 | 12.5 |
| Ngành nghề khác | 84 | 8.6 | 8.0 | 10.0 |
| Massage, Thẩm mỹ | 52 | 16.0 | 8.38 | 26.25 |
| Marketing, PR, quảng cáo | 32 | 10.0 | 8.5 | 15.0 |
| Kỹ sư xây dựng, cơ khí; Thợ in | 30 | 12.75 | 10.25 | 15.0 |
| Y dược | 23 | 8.0 | 7.0 | 10.0 |

## Job types of the flagged posts (top 10)

| job_type | posts > 2 x median |
|---|---|
| Kinh doanh | 118 |
| Bán hàng | 58 |
| Tư vấn, Chăm sóc khách hàng | 53 |
| Nhân viên Nhà hàng, khách sạn, quán | 39 |
| NV Văn phòng, hành chính, nhân sự | 24 |
| Lao động phổ thông khác | 18 |
| Bếp, pha chế | 14 |
| Người giúp việc, tạp vụ | 9 |
| Massage, Thẩm mỹ | 8 |
| Giám đốc, Quản lý, Trưởng phòng | 8 |

Sensitivity: the chosen flag without the job type with the most flagged posts.

| % of posts with salary | clean | warning | seeding | all |
|---|---|---|---|---|
| > 2 x job median (chosen), without "Kinh doanh" | 1.9 | 8.1 | 3.9 | 4.1 |

## Nhận xét

- Trong các tin có lương, tỷ lệ lương lớn hơn 2 lần trung vị của ngành là 9,6% ở WARNING (KTC 95% 8,4–11,0) và 6,1% ở SEEDING (5,1–7,2), so với 2,4% ở CLEAN (2,0–3,0): KTC không chồng nhau, WARNING gấp khoảng 4 lần CLEAN. Lệch thấp (dưới một nửa trung vị) hiếm ở mọi nhãn (1,3–4,4%), nên tín hiệu nằm ở phía lương cao.
- So với ngưỡng 2 lần trung vị chung (không gom ngành), gom theo ngành gắn cờ ít tin hơn (5,3% so với 7,9%) nhưng tách nhãn rõ hơn (WARNING/CLEAN 9,6/2,4 ≈ 4,0 so với 12,8/4,3 ≈ 3,0). "Kinh doanh" chiếm 118/397 tin bị gắn cờ (khoảng lương hoa hồng rất rộng, như "5–50 triệu"); bỏ ngành này thì WARNING vẫn 8,1% so với CLEAN 1,9%, còn SEEDING giảm từ 6,1% xuống 3,9%. Độ rộng khoảng lương cũng góp phần: trong các tin bị gắn cờ, tỷ lệ có lương cao gấp từ 5 lần lương thấp trở lên là 38% ở CLEAN, 35% ở WARNING và 56% ở SEEDING (lương trung điểm của "7–50 triệu" là 28,5 nên dễ bị gắn cờ), vậy một phần tín hiệu ở SEEDING đến từ khoảng lương rộng.
- Paper ViReCAX báo SEEDING và WARNING hay bị đoán thành CLEAN; baseline B8 của nhóm cũng vậy (warning → clean 27,0%, seeding → clean 23,2%), và mô hình văn bản chỉ thấy lương như các token "000", không biết mức đó cao so với ngành. Vì vậy Tuần 7 sẽ thêm đặc trưng số `salary_ratio` (lương / trung vị ngành, fit lại trong từng fold) và cờ lệch nhiều cạnh TF-IDF, rồi đo ΔMacro F1 so với P0 và xem lỗi WARNING → CLEAN có giảm không.
