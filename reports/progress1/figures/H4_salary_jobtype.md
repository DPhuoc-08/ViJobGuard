# H4: salary and job type by label (train, v2)

Figure: `H4_salary_jobtype.png`. Salary = `salary_mid` from `src/features/salary.py` (#17), midpoint of the readable bounds in million VND/month. No salary = `salary_mid` is NaN (every status other than ok, same as `unreadable` in `H4_salary_status.md`).

|  | clean | warning | seeding | all |
|---|---|---|---|---|
| no salary (%) | 4.2 | 26.9 | 3.8 | 11.6 |

| salary_mid (million VND/month) | posts with salary | Q1 | median | Q3 |
|---|---|---|---|---|
| clean | 3499 | 6.5 | 8.3 | 10.5 |
| warning | 2023 | 7.75 | 9.0 | 12.5 |
| seeding | 1939 | 8.0 | 8.7 | 11.0 |
| all | 7461 | 7.25 | 8.6 | 11.0 |

Top 10 `job_type` values by number of posts (48 posts with an empty `job_type` are not ranked). Overall label share on train: clean 43.3%, warning 32.8%, seeding 23.9%.

| job_type (% of posts) | posts | clean | warning | seeding |
|---|---|---|---|---|
| Bán hàng | 1591 | 45.9 | 27.2 | 26.8 |
| Kinh doanh | 803 | 40.2 | 26.7 | 33.1 |
| Lao động phổ thông khác | 701 | 28.0 | 36.7 | 35.4 |
| Người giúp việc, tạp vụ | 621 | 44.0 | 35.6 | 20.5 |
| Tư vấn, Chăm sóc khách hàng | 499 | 53.1 | 18.6 | 28.3 |
| Lái xe, phụ xe | 464 | 23.9 | 58.2 | 17.9 |
| Nhân viên Nhà hàng, khách sạn, quán | 460 | 64.1 | 23.3 | 12.6 |
| An ninh, bảo vệ | 452 | 45.6 | 30.1 | 24.3 |
| Giao chở hàng | 401 | 52.9 | 20.4 | 26.7 |
| Kế toán, thu ngân | 395 | 32.7 | 47.8 | 19.5 |

## Nhận xét

- Mức lương gần như không tách được ba nhãn: trung vị lương trung điểm là 8,3 (CLEAN), 9,0 (WARNING) và 8,7 (SEEDING) triệu đồng/tháng, WARNING trải rộng hơn (Q1–Q3 7,75–12,5); WARNING và SEEDING đều có nhiều tin lương rất cao hơn CLEAN (trung điểm từ 30 triệu: 4,7% và 3,3% so với 1,1% tin có lương). Tín hiệu mạnh là việc không có lương: 26,9% tin WARNING so với 4,2% CLEAN và 3,8% SEEDING.
- Tỷ lệ nhãn khác rõ theo ngành: "Lái xe, phụ xe" (58% WARNING; 52,6% nếu mỗi cụm tin gần trùng chỉ tính một tin, so với 31,6% của toàn train cũng tính theo cụm) và "Kế toán, thu ngân" (48%) cao hơn nhiều so với tỷ lệ WARNING chung 32,8%; "Nhân viên Nhà hàng, khách sạn, quán" có 64% CLEAN (chung 43,3%); SEEDING cao nhất ở "Lao động phổ thông khác" (35%) và "Kinh doanh" (33%), so với chung 23,9%.
- Không ngành nào gần như thuần một nhãn, nên ngành chỉ là tín hiệu phụ; vì lương khác nhau theo ngành, độ lệch lương so với trung vị của ngành (#22) có thể có ích hơn mức lương thô.
