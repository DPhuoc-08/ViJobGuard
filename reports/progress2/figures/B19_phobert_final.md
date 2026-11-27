# B19 (phần val): PhoBERT huấn luyện lại trên toàn train, ba seed (#124, M3v)

Cấu hình chọn bằng CV (M3), không đổi sau khi thấy val: lr 3e-05, 4 epoch, batch 16, `max_len` 256, fp16, `vinai/phobert-base`, Kaggle T4, 1 GPU. Huấn luyện trên toàn train (8.437 tin), không đánh giá giữa chừng; val đọc một lần, sau khi huấn luyện xong, và không dùng để chọn gì.

| Seed | Macro F1 val | F1 clean | F1 warning | F1 seeding | Huấn luyện (phút) | SHA-256 trọng số |
|---|---|---|---|---|---|---|
| 42 | 0.6892 | 0.7785 | 0.6274 | 0.6618 | 7.1 | `1ab54e348747d84db053a8f5ae45f3fc5bb1b63be9c35b712fb8fc76c30fca58` |
| 43 | 0.6634 | 0.7657 | 0.5936 | 0.6310 | 7.2 | `e2b88492fcdecd1606c495017c645802984ce093ad55e4a6b7cc475008946753` |
| 44 | 0.6812 | 0.7715 | 0.6115 | 0.6605 | 7.2 | `ce3c167acb8f49d1456e624dea2d15912b0ef3b27dd2717213b0f5f78686f78b` |

**Trung bình ba seed: Macro F1 val 0.6779 ± 0.0132** (độ lệch chuẩn giữa seed, ddof = 1). F1 từng lớp: clean 0.7719 ± 0.0064, warning 0.6108 ± 0.0169, seeding 0.6511 ± 0.0174.

## Ensemble ba seed (trung bình xác suất, `preds/phobert_ens/val.csv`)

Macro F1 val **0.6828**, KTC 95% bootstrap theo tin 0.6536-0.7122. F1 từng lớp: clean 0.7822, warning 0.6106, seeding 0.6556. B8 trên val: 0.6548 (KTC 95% 0.6246-0.6846). `preds/phobert/val.csv` là seed 42 (cùng mô hình với `oof*.csv`, vì P1 #126 học nhiệt độ trên OOF rồi áp lên val); ensemble ở `preds/phobert_ens/val.csv`, từng seed ở `preds/phobert_s*/val.csv`.

So với B8 (paired bootstrap theo tin): Δ +0.0280, KTC 95% [-0.0015; +0.0581]. KTC chứa 0 nên chưa viết PhoBERT tốt hơn B8 trên val.

## So với B8 trên val (paired bootstrap theo tin, từng seed)

| Seed | Δ Macro F1 (PhoBERT - B8) | KTC 95% của Δ | KTC chứa 0 |
|---|---|---|---|
| 42 | +0.0344 | +0.0047 đến +0.0646 | không |
| 43 | +0.0086 | -0.0210 đến +0.0412 | có |
| 44 | +0.0264 | -0.0061 đến +0.0555 | có |

Chỉ 1/3 seed có KTC của Δ không chứa 0, nên chưa kết luận PhoBERT tốt hơn B8 trên val chỉ dựa vào từng seed riêng lẻ; xu hướng là cao hơn.

## Cách báo KTC và hạn chế

- Cách báo KTC cho ba seed do Hiệp chốt ở #124: lấy trung bình xác suất của ba seed trên val, argmax, coi là một mô hình PhoBERT, rồi báo KTC 95% bootstrap theo tin và paired bootstrap so với B8; số đăng ký vẫn là trung bình ± độ lệch chuẩn giữa ba seed để cho thấy độ ổn định. Cách này được chốt **sau khi đã có số val** (đọc lại các file dự đoán val có sẵn; không huấn luyện lại, không đọc nhãn val để chọn cấu hình), không phải trước khi chạy như ô 1 của #124 yêu cầu.
- Ensemble cao hơn trung bình seed là hiệu ứng thông thường của ensemble, không phải một phát hiện riêng. Không dùng KTC của riêng một seed cho kết luận.
- Epoch 4 là biên của lưới epoch và đường Macro F1 theo CV chưa giảm (xem B19 phần CV); chưa biết số epoch lớn hơn có tốt hơn không.
- Val 1.000 tin có nhiễu lớn: độ lệch chuẩn giữa seed (0.0132) lớn hơn chênh giữa hai lr ở bước CV.
