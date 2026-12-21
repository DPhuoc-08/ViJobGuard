# B10d: risk sentences after the PhoBERT cut (train, v2)

A risk sentence (`risk_sentences()`, `risk.py` v1) is *lost* when its first token is outside the 255 positions kept at 256 tokens, so PhoBERT reads none of it. Cells: % [95% Wilson CI] (posts).

| train | clean | warning | seeding | all |
|---|---|---|---|---|
| has a risk sentence: % of posts | 34,6 [33,1–36,2] (1266/3654) | 50,0 [48,1–51,8] (1383/2767) | 51,4 [49,3–53,6] (1037/2016) | 43,7 [42,6–44,7] (3686/8437) |
| at least one risk sentence lost: % of posts | 1,8 [1,4–2,3] (65/3654) | 8,6 [7,6–9,7] (239/2767) | 5,0 [4,1–6,0] (100/2016) | 4,8 [4,4–5,3] (404/8437) |
| every risk sentence lost: % of posts with one | 2,8 [2,1–3,9] (36/1266) | 8,2 [6,8–9,7] (113/1383) | 4,3 [3,3–5,8] (45/1037) | 5,3 [4,6–6,0] (194/3686) |

A keyword group is lost when every sentence that contains it is lost.

| train | clean | warning | seeding | all |
|---|---|---|---|---|
| `fee_request`: lost in % of posts with it | 0,0 [0,0–8,0] (0/44) | 15,2 [6,7–30,9] (5/33) | 2,3 [0,4–12,1] (1/43) | 5,0 [2,3–10,5] (6/120) |
| `doc_request`: lost in % of posts with it | 6,2 [4,1–9,4] (20/322) | 20,7 [17,5–24,3] (113/545) | 12,9 [9,1–17,9] (29/225) | 14,8 [12,9–17,1] (162/1092) |
| `doc_original`: lost in % of posts with it | 3,8 [0,7–18,9] (1/26) | 19,7 [14,6–26,0] (36/183) | 17,4 [7,0–37,1] (4/23) | 17,7 [13,3–23,1] (41/232) |
| `offplatform_contact`: lost in % of posts with it | 6,1 [4,4–8,4] (35/570) | 12,9 [9,9–16,5] (51/396) | 13,5 [10,0–17,8] (40/297) | 10,0 [8,4–11,8] (126/1263) |
| `urgency`: lost in % of posts with it | 1,0 [0,5–2,2] (6/585) | 6,1 [4,7–7,8] (55/907) | 2,4 [1,5–3,7] (17/721) | 3,5 [2,8–4,4] (78/2213) |
| `promise`: lost in % of posts with it | 0,0 [0,0–12,1] (0/28) | 0,0 [0,0–10,4] (0/33) | 0,0 [0,0–8,4] (0/42) | 0,0 [0,0–3,6] (0/103) |

## Nhận xét

- 4,8% tin train có ít nhất một câu rủi ro mà PhoBERT không đọc được: WARNING 8,6%, SEEDING 5,0%, CLEAN 1,8%. Phần bị cắt vì vậy lấy đi tín hiệu của WARNING nhiều hơn của CLEAN.
- Trong các tin có câu rủi ro, 5,3% mất hết mọi câu đó. Đa số câu rủi ro nằm ở phần đầu nên vẫn được đọc.
- Nhóm nhắc tới giấy tờ mất nhiều nhất: `doc_original` 17,7% và `doc_request` 14,8% số tin có nhóm này. Nhóm thúc giục chỉ 3,5%. `fee_request` ở WARNING là 5/33 tin, quá ít để kết luận.
- Câu rủi ro tìm bằng luật từ khóa, có bắt nhầm (ví dụ "ko thu phí" vẫn tính là `fee_request`). KTC Wilson coi các tin là độc lập trong khi train có cụm tin gần trùng, nên hơi hẹp. Bảng không cho biết PhoBERT đoán sai vì mất các câu này.
