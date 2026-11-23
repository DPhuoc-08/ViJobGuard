# B9: dedup rules compared (#9)

Removed = val/test posts dropped by the rule. Leak = their share of the original split. Manual precision = pairs at or above the threshold read as the same post, with 95% Wilson CI; strata were sampled by band and none above 0.95. Label mismatch = pairs at or above the threshold with different labels. Macro F1 = baseline B8 fitted once on train, one prediction on the original val, scored on the posts each rule keeps (from B9_dedup_f1.md; val was not re-run). The frozen rule is cosine >= 0.7; it was chosen by leakage and manual reading, not by F1.

| rule | val_removed | test_removed | val_leak | test_leak | manual_precision | label_mismatch | macro_f1_val |
|---|---|---|---|---|---|---|---|
| none (original ViReCAX) | 0 | 0 | - | - | - | - | 0.6574 [0.6291, 0.6839] |
| cosine >= 0.7 | 205 | 424 | 17.0% | 17.6% | 28/28 [0.88-1.00] | 35.1% | 0.6548 [0.6246, 0.6846] |
| cosine >= 0.8 | 140 | 291 | 11.6% | 12.1% | 20/20 [0.84-1.00] | 36.8% | 0.6524 [0.6221, 0.6810] |
| cosine >= 0.9 | 58 | 114 | 4.8% | 4.7% | 10/10 [0.72-1.00] | 35.6% | 0.6521 [0.6238, 0.6793] |
| cosine >= 0.95 | 23 | 47 | 1.9% | 1.9% | not sampled | 37.7% | 0.6551 [0.6285, 0.6829] |
| loose hash (no phone, URL, digits) | 0 | 0 | 0.0% | 0.0% | no pairs | no pairs | 0.6574 [0.6291, 0.6839] |

Before - after = +0.0026, 95% CI [-0.0104, +0.0153] (original val minus val kept at 0.7, paired bootstrap).

Removed val posts with the same label as their nearest train post: 130/205 (63.4%).

## Nhận xét

Giữ ngưỡng 0,7 vì đây là ngưỡng thấp nhất mà các cặp đọc tay đều là cùng một tin (28/28, KTC 0,88–1,00), và nó loại được nhiều tin rò rỉ nhất (17,0% val, 17,6% test); ngưỡng không được chọn theo F1. Hash lỏng không bắt được tin nào, nên các tin đăng lại khác nhau ở cả nội dung chứ không chỉ ở SĐT, URL hay chữ số.

Với baseline TF-IDF + LR, **chưa có bằng chứng tin trùng làm điểm val bị thổi phồng**: Macro F1 trên val gốc hơn val sau khử trùng 0,0026, KTC 95% [−0,0104; +0,0153] chứa 0, và các ngưỡng khác chỉ dao động trong 0,652–0,655. KTC này cho thấy mức thổi phồng, nếu có, khó vượt quá khoảng 1,5 điểm phần trăm với baseline này. Giả thuyết ban đầu (điểm trước khử trùng cao hơn) không được ủng hộ.

Một cách giải thích có thể là nhiễu nhãn: chỉ 130/205 tin val bị loại (63,4%) cùng nhãn với tin train giống nó nhất, thấp hơn độ chính xác của mô hình trên chính 205 tin này (136/205, 66,3%), nên "nhớ" tin trùng không mang lại lợi thế. Kết quả này mới đo trên val với TF-IDF + LR; PhoBERT có thể nhớ tin trùng khác đi, nên Tuần 7 sẽ đo lại. Khử trùng vẫn cần giữ để val/test không chứa lại tin đã có trong train.
