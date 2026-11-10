# H8: label distribution and imbalance (v2)

| split | clean | warning | seeding | total | max / min |
|---|---|---|---|---|---|
| train | 3654 | 2767 | 2016 | 8437 | 1.81 |
| val | 447 | 307 | 246 | 1000 | 1.82 |
| test | 894 | 617 | 477 | 1988 | 1.87 |

| % of train posts | negative | neutral | positive | not_mentioned |
|---|---|---|---|---|
| title_aspect | 26.8 | 1.0 | 72.1 | 0.0 |
| desc_aspect | 38.0 | 0.0 | 62.0 | 0.0 |
| company_aspect | 33.3 | 4.9 | 48.9 | 12.9 |
| other_aspect | 11.4 | 0.0 | 85.0 | 3.7 |

## Nhận xét

- Cả ba tập có cùng thứ tự CLEAN > WARNING > SEEDING (train 43,3% / 32,8% / 23,9%), tỉ số lớp nhiều nhất / ít nhất chỉ 1,81–1,87 và gần như giống nhau giữa train, val và test, nên dữ liệu mất cân bằng nhẹ và tỉ lệ nhãn được giữ đều khi chia tập.
- Mức này không cần lấy mẫu lại, nhưng một mô hình đoán toàn bộ là CLEAN vẫn đúng khoảng 43–45% số tin trong khi Macro F1 chỉ 0,20 (B8), nên nhóm đánh giá bằng Macro F1 và thử `class_weight="balanced"`; ở B8, cách này làm F1 SEEDING trên CV tăng từ 0,526 lên 0,578.
- Ở nhãn khía cạnh, 12,9% tin train không nhắc đến công ty (`company_aspect = not_mentioned`), và 70,5% trong số đó là WARNING, khớp với định nghĩa WARNING là tin thiếu thông tin.
