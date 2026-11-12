# B10 (a): obfuscated text by label (v2, train)

Rules in `src/features/obfuscation.py`. Vocabulary for inserted characters: 1727 words seen at least 20 times in train. Author masks (`09XXXXXX08`, `N.T.T`) and the interleaved mask removed by `clean.py` are not counted.

## Cell for the B10 table

| (a) obfuscated text | clean | warning | seeding |
|---|---|---|---|
| any pattern: % of posts | 2,30 | 4,12 | 3,82 |
| any pattern: 95% CI (Wilson) | 1,86–2,84 | 3,44–4,93 | 3,07–4,75 |
| any pattern: posts | 84 / 3654 | 114 / 2767 | 77 / 2016 |
| any pattern except styled letters: % of posts | 0,41 | 1,37 | 0,55 |
| any pattern except styled letters: 95% CI (Wilson) | 0,25–0,68 | 1,00–1,88 | 0,30–0,97 |
| any pattern except styled letters: posts | 15 / 3654 | 38 / 2767 | 11 / 2016 |

## By category

| % of v2 train posts | clean | warning | seeding | all | n (clean) | n (warning) | n (seeding) |
|---|---|---|---|---|---|---|---|
| contact app name spelled to dodge filters (z.a.l.o, Z@lo, ZaL0) | 0.0 | 0.14 | 0.1 | 0.07 | 3654 | 2767 | 2016 |
| letters split by inserted characters (T.U.Y.Ể.N) | 0.0 | 0.04 | 0.0 | 0.01 | 3654 | 2767 | 2016 |
| phone digits split one by one or as keycap emoji (0 9 1 2…) | 0.16 | 0.9 | 0.35 | 0.45 | 3654 | 2767 | 2016 |
| number written as words (không chín một…) | 0.14 | 0.14 | 0.05 | 0.12 | 3654 | 2767 | 2016 |
| Cyrillic/Greek lookalike letters inside a Latin word (gấр) | 0.11 | 0.14 | 0.05 | 0.11 | 3654 | 2767 | 2016 |
| mathematical styled letters (𝐊, 𝘢) | 1.97 | 2.82 | 3.32 | 2.57 | 3654 | 2767 | 2016 |
| any of the above | 2.3 | 4.12 | 3.82 | 3.26 | 3654 | 2767 | 2016 |
| any except styled letters | 0.41 | 1.37 | 0.55 | 0.76 | 3654 | 2767 | 2016 |

| category | train posts flagged |
|---|---|
| contact_spelling | 6 |
| inserted_chars | 1 |
| split_digits | 38 |
| number_words | 10 |
| homoglyph | 9 |
| styled | 217 |
| any | 275 |
| any_except_styled | 64 |

## Precision

Precision on 20 randomly sampled flagged train posts (seed 42) read by hand: 20/20 = 100%. Reader: assistant proposed; Đạt reviewed and confirmed all 20 judgements on 12/11/2026. Categories in the sample: {'styled': 17, 'split_digits': 2, 'homoglyph,styled': 1}. A yes means the flagged span really has a pattern listed in #48; it does not judge whether the poster meant to evade a filter.

## Nhận xét

- Che giấu hiếm nhưng tách nhãn: tính mọi mẫu, WARNING 4,12% và SEEDING 3,82% so với CLEAN 2,30%; không tính chữ kiểu, WARNING 1,37% so với CLEAN 0,41% (KTC Wilson không chồng nhau). Chữ kiểu chiếm 217/275 tin bị gắn cờ và thường chỉ để làm nổi tiêu đề, nên báo cáo riêng dòng không tính chữ kiểu; không suy ra ý định lách bộ lọc từ các cờ này.
- Số điện thoại viết bằng emoji keycap là mẫu phổ biến nhất ngoài chữ kiểu (37 tin; cả loại số tách chữ số là 38 tin, WARNING 0,90%); các số này không bị tác giả che như `09XXXXXX08`, nên ví dụ công bố phải che lại.
- Precision 20/20 trên mẫu ngẫu nhiên chủ yếu đo loại chữ kiểu (17/20 tin); các loại hiếm có quá ít tin để đo riêng. Số tách từng chữ số bằng dấu cách hay dấu chấm (`0 9 1 2…`) chỉ có 1 tin trên train; 37 tin còn lại của loại này là keycap.
- Pipeline P0 làm theo cách tiền xử lý của ViReCAX (chữ thường, bỏ emoji) giữ nguyên chữ kiểu (`𝐓𝐔𝐘𝐄̂̉𝐍` khác `tuyển`) và chữ Cyrillic (`gấр`), nên mô hình văn bản coi các từ này là token lạ; vì vậy Tuần 7 sẽ thử chuẩn hóa chữ kiểu và chữ giả về chữ Latin trước TF-IDF, thêm cờ `any_except_styled` làm đặc trưng, rồi đo ΔMacro F1 so với P0 bằng 5-fold CV (giả thuyết ghi vào registry trước khi chạy).
