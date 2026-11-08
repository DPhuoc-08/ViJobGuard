# B4: PhoBERT input length and truncation (train, v2)

Words = words after VnCoreNLP segmentation, separators excluded. Tokens = PhoBERT tokens before truncation, including `<s>`, `</s>` and the 18 field separators.

| median | clean | warning | seeding |
|---|---|---|---|
| words | 180 | 201 | 225 |
| tokens | 219 | 243 | 270 |

| % of posts over | clean | warning | seeding | all |
|---|---|---|---|---|
| > 128 | 99.8 | 99.5 | 99.9 | 99.7 |
| > 256 | 30.8 | 45.5 | 56.9 | 41.8 |
| > 384 | 5.0 | 16.9 | 12.5 | 10.7 |
| > 512 | 0.9 | 7.2 | 3.3 | 3.5 |

At 256 tokens only the first 255 are kept, then `</s>` is added. A group is *fully lost* when its first field starts at position 255 or later, and *cut* when its last field does not fit.

| % of posts at 256 | clean | warning | seeding | all |
|---|---|---|---|---|
| TITLE fully lost | 0.0 | 0.0 | 0.0 | 0.0 |
| TITLE cut | 0.0 | 0.0 | 0.0 | 0.0 |
| DESC fully lost | 0.0 | 0.0 | 0.0 | 0.0 |
| DESC cut | 11.3 | 24.3 | 23.2 | 18.4 |
| COMPANY fully lost | 11.6 | 24.8 | 23.9 | 18.9 |
| COMPANY cut | 16.7 | 31.7 | 33.8 | 25.7 |
| OTHER fully lost | 17.0 | 32.2 | 35.0 | 26.3 |
| OTHER cut | 30.8 | 45.5 | 56.9 | 41.8 |

## Nhận xét

- Ở mốc 256 token, 41,8% tin train bị cắt, và tỷ lệ này khác nhau rõ theo nhãn: CLEAN 30,8%, WARNING 45,5%, SEEDING 56,9% (trung vị số token lần lượt 219, 243, 270).
- Vì văn bản ghép theo thứ tự TITLE → DESC → COMPANY → OTHER, phần bị mất luôn nằm ở cuối: TITLE và DESC không bao giờ mất hẳn, nhưng 18,9% tin mất hẳn nhóm COMPANY và 26,3% mất hẳn nhóm OTHER (lương, tuổi); với nhóm OTHER, WARNING (32,2%) và SEEDING (35,0%) mất nhiều gần gấp đôi CLEAN (17,0%).
- Đây lại là các trường giúp nhận ra WARNING (theo H2, WARNING trống tên công ty 29,1% và trống lương tối thiểu 28,9%, so với 4,8% và 5,5% ở CLEAN), nên ở Tuần 7 cần thử đưa COMPANY và OTHER lên trước DESC, hoặc chỉ cắt bớt phần mô tả, rồi so Macro F1 với cách cắt hiện tại.
