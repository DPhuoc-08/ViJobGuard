# P0_truncation: cutting and field order on the P0 baseline (5-fold CV on train, v2)

TF-IDF + LR, C=1; each variant differs from P0 only in the input text. Differences are per fold: mean ± sd.

| variant | posts changed (%) | Macro F1 | F1 clean | F1 warning | F1 seeding | minus P0 (folds higher) | minus tail_cut (folds higher) |
|---|---|---|---|---|---|---|---|
| P0 | 0.0 | 0.6212 | 0.7274 | 0.6101 | 0.5262 | – | – |
| tail_cut | 41.8 | 0.6116 | 0.7195 | 0.5996 | 0.5157 | -0.0096 ± 0.0102 (0/5) | – |
| head_tail | 41.8 | 0.5971 | 0.7101 | 0.6042 | 0.4769 | -0.0242 ± 0.0086 (0/5) | -0.0145 ± 0.0101 (0/5) |
| reorder | 100.0 | 0.6202 | 0.7272 | 0.6089 | 0.5244 | -0.0011 ± 0.0024 (1/5) | +0.0086 ± 0.0114 (4/5) |
| reorder_tail_cut | 100.0 | 0.6069 | 0.7131 | 0.6093 | 0.4982 | -0.0144 ± 0.0138 (1/5) | -0.0048 ± 0.0091 (2/5) |

- `tail_cut`: keep the first 254 PhoBERT tokens
- `head_tail`: keep the first 127 and last 127 PhoBERT tokens
- `reorder`: COMPANY and OTHER before DESC, no cut
- `reorder_tail_cut`: COMPANY and OTHER before DESC, keep the first 254 PhoBERT tokens

## Nhận xét

- Cắt như PhoBERT (`tail_cut`) làm baseline giảm 0,0096 Macro F1, thấp hơn P0 ở cả 5 fold: phần bị cắt có chứa tín hiệu, nhưng ít.
- Giữ đầu và cuối (`head_tail`) kém hơn cả `tail_cut` ở 5/5 fold (−0,0145), chủ yếu ở SEEDING (F1 0,5157 → 0,4769), trái với dự đoán. Với baseline này, 127 token ở giữa tin có ích hơn 127 token cuối.
- Đưa COMPANY và OTHER lên trước rồi cắt (`reorder_tail_cut`) không cho thấy khác biệt với `tail_cut` (cao hơn ở 2/5 fold), cũng trái với dự đoán: WARNING tăng nhẹ nhưng SEEDING giảm vì mô tả bị cắt nhiều hơn.
- Chỉ đổi thứ tự, không cắt (`reorder`) gần như không đổi kết quả, đúng như mong đợi với TF-IDF.
- Đây là chỉ báo trên TF-IDF, không kết luận được về PhoBERT. Kết quả không cho lý do để đổi cách cắt hiện tại.
