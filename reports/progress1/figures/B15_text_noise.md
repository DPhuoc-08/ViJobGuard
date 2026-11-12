# B15: sentence length, character types and noise (train, v2)

Sentences: field `body`, split at line breaks and after . ! ? … ; followed by a space; pieces without letters are dropped. Words = whitespace-separated tokens. Abbreviations with a dot ("TP. HCM") are split too.

| sentences per post | mean | median | Q1 | Q3 |
|---|---|---|---|---|
| clean | 11.5 | 10.0 | 6.0 | 16.0 |
| warning | 14.7 | 12.0 | 6.0 | 21.0 |
| seeding | 16.3 | 16.0 | 9.0 | 22.0 |
| all | 13.7 | 12.0 | 6.0 | 19.0 |

| words per sentence (n = 115704 sentences) | mean | median | Q1 | Q3 |
|---|---|---|---|---|
| clean | 9.4 | 8.0 | 5.0 | 12.0 |
| warning | 9.2 | 8.0 | 4.0 | 12.0 |
| seeding | 9.2 | 8.0 | 5.0 | 12.0 |
| all | 9.3 | 8.0 | 5.0 | 12.0 |

Characters: content of `text_base` without field names, "(trống)" and the anonymization masks `<XXX>` / `09XXXXXX08`; whitespace excluded. Punctuation = Unicode P*, special = Unicode S* except emoji (e.g. + = < > ₫ ▪), upper includes styled letters.

| % of characters (mean per post) | clean | warning | seeding | all |
|---|---|---|---|---|
| digit | 7.5 | 6.4 | 6.9 | 7.0 |
| punctuation | 6.8 | 7.2 | 7.2 | 7.0 |
| special | 0.4 | 0.6 | 0.5 | 0.5 |
| emoji | 0.4 | 0.5 | 0.6 | 0.5 |
| upper | 12.1 | 13.4 | 12.5 | 12.6 |

Noise: HTML on `text_orig`; URL (emails excluded), emoji, styled letters (e.g. 𝐊) on `text_base`; not NFC on `text_orig`.

| % of posts with | clean | warning | seeding | all | posts |
|---|---|---|---|---|---|
| html | 94.1 | 91.5 | 97.3 | 94.0 | 7932 |
| url | 0.8 | 0.8 | 1.2 | 0.9 | 75 |
| emoji | 29.5 | 33.6 | 40.5 | 33.5 | 2823 |
| styled | 2.0 | 2.8 | 3.3 | 2.6 | 217 |
| not_nfc | 0.2 | 0.4 | 0.4 | 0.3 | 28 |

Check against P2 in `findings.md` (same functions on all raw posts from `load_all()`, before dedup and split; train above is a subset, so its counts are smaller).

| posts, all raw data (n = 12054) | this script | findings.md P2 |
|---|---|---|
| html | 11329 | 11329 |
| url | 100 | - |
| emoji | 3979 | 3979 |
| styled | 297 | 297 |
| not_nfc | 38 | 38 |

## Nhận xét

- Tin WARNING và SEEDING dài hơn CLEAN vì có nhiều câu hơn, không phải vì câu dài hơn: phần mô tả có trung vị 10 câu ở CLEAN, 12 ở WARNING, 16 ở SEEDING, trong khi số từ mỗi câu gần như bằng nhau ở cả ba nhãn (trung vị 8, trung bình 9,2–9,4); vậy độ dài tài liệu ở H3 đến từ số ý được liệt kê.
- Tỉ lệ từng loại ký tự chênh nhau ít (dưới 1,5 điểm phần trăm): WARNING ít chữ số hơn (6,4% so với 7,5% ở CLEAN), có thể do hay thiếu lương và tuổi (H2), và nhiều chữ hoa hơn (13,4% so với 12,1%); rõ hơn là tỉ lệ tin có emoji tăng dần CLEAN 29,5% → WARNING 33,6% → SEEDING 40,5%, cùng chiều với chữ kiểu 𝐊 (2,0% → 2,8% → 3,3%), khớp với P2.
- Nhiễu kỹ thuật đã được làm sạch nền xử lý (94,0% tin train có thẻ HTML, 0,3% chưa ở dạng NFC; URL chỉ có ở 0,9% tin), còn emoji và chữ hoa bị P0 bỏ hoặc đưa về chữ thường nên baseline và PhoBERT không thấy tín hiệu tăng dần này; nếu muốn dùng thì phải đưa vào thành đặc trưng đếm riêng ở các bước sau.
