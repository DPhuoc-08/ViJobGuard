# B19 (phần val): PhoBERT huấn luyện lại trên toàn train, ba seed (#124, M3v)

Cấu hình chọn bằng CV (M3), không đổi sau khi thấy val: lr 3e-05, 4 epoch, batch 16, `max_len` 256, fp16, `vinai/phobert-base`, Kaggle T4, 1 GPU. Huấn luyện trên toàn train (8.437 tin), không đánh giá giữa chừng; val đọc một lần, sau khi huấn luyện xong, và không dùng để chọn gì.

| Seed | Macro F1 val | F1 clean | F1 warning | F1 seeding | Huấn luyện (phút) | SHA-256 trọng số |
|---|---|---|---|---|---|---|
| 42 | 0.6892 | 0.7785 | 0.6274 | 0.6618 | 7.1 | `1ab54e348747d84db053a8f5ae45f3fc5bb1b63be9c35b712fb8fc76c30fca58` |
| 43 | 0.6634 | 0.7657 | 0.5936 | 0.6310 | 7.2 | `e2b88492fcdecd1606c495017c645802984ce093ad55e4a6b7cc475008946753` |
| 44 | 0.6812 | 0.7715 | 0.6115 | 0.6605 | 7.2 | `ce3c167acb8f49d1456e624dea2d15912b0ef3b27dd2717213b0f5f78686f78b` |

**Trung bình ba seed: Macro F1 val 0.6779 ± 0.0132** (độ lệch chuẩn giữa seed, ddof = 1). F1 từng lớp: clean 0.7719 ± 0.0064, warning 0.6108 ± 0.0169, seeding 0.6511 ± 0.0174.

KTC 95% bootstrap theo tin của seed 42 (đại diện, `preds/phobert/val.csv`): 0.6586-0.7193. B8 TF-IDF + LR trên val: 0.6548 (KTC 95% 0.6246-0.6846).

Cách báo KTC khi có ba seed (trung bình ± độ lệch chuẩn giữa seed, bootstrap trên một seed đại diện) là đề xuất, đang chờ Hiệp xác nhận ở #124.
