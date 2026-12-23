# B20: PhoBERT + đặc trưng rủi ro (#125, M4)

Vector ẩn của token `<s>` ghép với đặc trưng rủi ro rồi qua MLP; encoder fine-tune cùng đầu phân loại. Đặc trưng fit trong phần train của từng fold. CV trên train (5 fold theo cụm, cùng fold với PhoBERT M3); val đọc một lần sau khi huấn luyện xong cả ba seed; không đọc test. Giả thuyết và luật kết luận: dòng M4 của `reports/progress2/registry.csv`.

## Tham số

| Biến thể | model_id | Số đặc trưng | lr | Epoch | Batch | `max_len` | Seed | fp16 | MLP | Dropout |
|---|---|---|---|---|---|---|---|---|---|---|
| đủ 4 nhóm | `hybrid` | 35 | 3e-5 | 4 | 16 | 256 | 42 | True | 256 | 0.1 |
| bỏ nhóm missing | `hybrid_nomissing` | 15 | 3e-5 | 4 | 16 | 256 | 42 | True | 256 | 0.1 |
| bỏ nhóm salary | `hybrid_nosalary` | 32 | 3e-5 | 4 | 16 | 256 | 42 | True | 256 | 0.1 |
| bỏ nhóm keyword | `hybrid_nokeyword` | 29 | 3e-5 | 4 | 16 | 256 | 42 | True | 256 | 0.1 |
| bỏ nhóm obfuscation | `hybrid_noobfuscation` | 29 | 3e-5 | 4 | 16 | 256 | 42 | True | 256 | 0.1 |
| đối chứng, mọi đặc trưng bằng 0 | `hybrid_control` | 35 | 3e-5 | 4 | 16 | 256 | 42 | True | 256 | 0.1 |

Encoder `vinai/phobert-base`, GPU: Kaggle T4, 1 GPU. Phiên bản thư viện: `docs/reproduce.md`, bước 4.

## Thời gian huấn luyện (phút, mỗi fold)

| Biến thể | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Tổng |
|---|---|---|---|---|---|---|
| đủ 4 nhóm | 6.4 | 6.5 | 6.5 | 6.5 | 6.5 | 32.5 |
| bỏ nhóm missing | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 32.5 |
| bỏ nhóm salary | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 32.5 |
| bỏ nhóm keyword | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 32.5 |
| bỏ nhóm obfuscation | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 32.6 |
| đối chứng, mọi đặc trưng bằng 0 | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 32.5 |

## Macro F1 theo epoch (trung bình 5 fold)

| Biến thể | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---|---|---|---|---|
| đủ 4 nhóm | 0.6084 | 0.6695 | 0.6867 | 0.6869 |
| bỏ nhóm missing | 0.6244 | 0.6701 | 0.6876 | 0.6898 |
| bỏ nhóm salary | 0.5954 | 0.6557 | 0.6849 | 0.6842 |
| bỏ nhóm keyword | 0.6190 | 0.6631 | 0.6810 | 0.6869 |
| bỏ nhóm obfuscation | 0.6241 | 0.6759 | 0.6886 | 0.6930 |
| đối chứng, mọi đặc trưng bằng 0 | 0.6072 | 0.6702 | 0.6854 | 0.6869 |

## CV: Macro F1 từng fold (dạng structured, tính từ `oof.csv`)

| Mô hình | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|---|---|---|---|
| PhoBERT (M3) | 0.7137 | 0.6916 | 0.7009 | 0.6748 | 0.6793 | 0.6921 ± 0.0159 | 0.7762 | 0.6321 | 0.6679 |
| Kết hợp, đủ 4 nhóm | 0.7072 | 0.6883 | 0.6977 | 0.6625 | 0.6785 | 0.6869 ± 0.0173 | 0.7767 | 0.6221 | 0.6619 |
| Kết hợp, bỏ nhóm missing | 0.7161 | 0.6966 | 0.6924 | 0.6667 | 0.6772 | 0.6898 ± 0.0190 | 0.7784 | 0.6256 | 0.6655 |
| Kết hợp, bỏ nhóm salary | 0.7016 | 0.6889 | 0.7013 | 0.6647 | 0.6646 | 0.6842 ± 0.0186 | 0.7748 | 0.6260 | 0.6518 |
| Kết hợp, bỏ nhóm keyword | 0.6975 | 0.6981 | 0.7092 | 0.6573 | 0.6724 | 0.6869 ± 0.0213 | 0.7755 | 0.6305 | 0.6547 |
| Kết hợp, bỏ nhóm obfuscation | 0.7080 | 0.7039 | 0.7016 | 0.6749 | 0.6767 | 0.6930 ± 0.0159 | 0.7804 | 0.6337 | 0.6650 |
| Kết hợp, đối chứng, mọi đặc trưng bằng 0 | 0.7035 | 0.6957 | 0.7132 | 0.6641 | 0.6579 | 0.6869 ± 0.0245 | 0.7754 | 0.6225 | 0.6627 |

## CV: hiệu từng fold so với PhoBERT (không tính KTC trên CV)

| Kết hợp − PhoBERT | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | Fold dương |
|---|---|---|---|---|---|---|---|
| đủ 4 nhóm | -0.0065 | -0.0034 | -0.0032 | -0.0122 | -0.0008 | -0.0052 ± 0.0044 | 0/5 |
| bỏ nhóm missing | +0.0024 | +0.0049 | -0.0084 | -0.0081 | -0.0021 | -0.0023 ± 0.0060 | 2/5 |
| bỏ nhóm salary | -0.0122 | -0.0027 | +0.0004 | -0.0101 | -0.0147 | -0.0079 ± 0.0064 | 1/5 |
| bỏ nhóm keyword | -0.0162 | +0.0064 | +0.0083 | -0.0175 | -0.0069 | -0.0052 ± 0.0122 | 2/5 |
| bỏ nhóm obfuscation | -0.0057 | +0.0123 | +0.0007 | +0.0001 | -0.0026 | +0.0010 ± 0.0068 | 3/5 |
| đối chứng, mọi đặc trưng bằng 0 | -0.0103 | +0.0041 | +0.0123 | -0.0106 | -0.0215 | -0.0052 ± 0.0133 | 2/5 |

## Ablation: bỏ từng nhóm so với bản đủ

| Biến thể − bản đủ | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | Fold dương |
|---|---|---|---|---|---|---|---|
| bỏ nhóm missing | +0.0089 | +0.0083 | -0.0053 | +0.0042 | -0.0013 | +0.0030 ± 0.0061 | 3/5 |
| bỏ nhóm salary | -0.0057 | +0.0006 | +0.0035 | +0.0021 | -0.0139 | -0.0027 ± 0.0072 | 3/5 |
| bỏ nhóm keyword | -0.0097 | +0.0098 | +0.0115 | -0.0052 | -0.0061 | +0.0000 ± 0.0098 | 2/5 |
| bỏ nhóm obfuscation | +0.0007 | +0.0157 | +0.0039 | +0.0124 | -0.0018 | +0.0062 ± 0.0075 | 4/5 |

## Đối chứng cùng kiến trúc: bản đủ − bản có mọi đặc trưng bằng 0 (registry M4-ctl)

| Hiệu | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | Fold dương |
|---|---|---|---|---|---|---|---|
| bản đủ − đối chứng | +0.0038 | -0.0074 | -0.0155 | -0.0016 | +0.0207 | -0.0000 ± 0.0136 | 2/5 |

## PhoBERT chạy lại cùng phiên (registry M3r; chỉ để đo nhiễu, không thay mốc so sánh)

| Mô hình | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|---|---|---|---|
| PhoBERT (M3r) | 0.7057 | 0.7029 | 0.6979 | 0.6667 | 0.6767 | 0.6900 ± 0.0173 | 0.7779 | 0.6328 | 0.6592 |

| Hiệu | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | Fold dương |
|---|---|---|---|---|---|---|---|
| M3r − M3 (cùng cấu hình, cùng seed) | -0.0080 | +0.0112 | -0.0030 | -0.0080 | -0.0026 | -0.0021 ± 0.0079 | 1/5 |
| đủ 4 nhóm − M3r | +0.0015 | -0.0146 | -0.0001 | -0.0042 | +0.0018 | -0.0031 ± 0.0068 | 2/5 |
| đối chứng, mọi đặc trưng bằng 0 − M3r | -0.0023 | -0.0072 | +0.0153 | -0.0026 | -0.0188 | -0.0031 ± 0.0123 | 1/5 |

## Dạng page và post (bản bỏ cờ thiếu trường; thăm dò, ngoài luật kết luận)

| Dạng: mô hình | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | F1 clean | F1 warning | F1 seeding |
|---|---|---|---|---|---|---|---|---|---|
| page: PhoBERT | 0.6698 | 0.6475 | 0.6827 | 0.6376 | 0.6290 | 0.6533 ± 0.0224 | 0.7585 | 0.5433 | 0.6581 |
| page: kết hợp | 0.6674 | 0.6464 | 0.6520 | 0.6376 | 0.6299 | 0.6466 ± 0.0143 | 0.7557 | 0.5254 | 0.6589 |
| post: PhoBERT | 0.6246 | 0.6093 | 0.6257 | 0.5996 | 0.6059 | 0.6130 ± 0.0116 | 0.6889 | 0.5605 | 0.5896 |
| post: kết hợp | 0.6130 | 0.6142 | 0.6258 | 0.5950 | 0.6099 | 0.6116 ± 0.0110 | 0.6822 | 0.5676 | 0.5849 |

| Kết hợp − PhoBERT | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Trung bình ± std | Fold dương |
|---|---|---|---|---|---|---|---|
| page | -0.0024 | -0.0011 | -0.0307 | -0.0000 | +0.0009 | -0.0067 ± 0.0135 | 1/5 |
| post | -0.0116 | +0.0048 | +0.0001 | -0.0046 | +0.0039 | -0.0015 ± 0.0068 | 3/5 |

## Val (ba seed, đọc một lần)

| Seed | Macro F1 val | F1 clean | F1 warning | F1 seeding | Huấn luyện (phút) | SHA-256 trọng số |
|---|---|---|---|---|---|---|
| 42 | 0.6844 | 0.7749 | 0.6092 | 0.6691 | 7.6 | `300988d1454a8e79bcdf6deb9226b6b758a2d1aec3f72ccabaafefe54b5ea1eb` |
| 43 | 0.6766 | 0.7702 | 0.6053 | 0.6543 | 7.6 | `853c1455e1871a04180afcadf06d01c2a947a62a83dba2add1959df97f5a4b79` |
| 44 | 0.6768 | 0.7646 | 0.6177 | 0.6483 | 7.6 | `e01e3a4f034fb7424f9e83a362e807bb1b10b25210110b4c8bb78dca086a857d` |

Trung bình ba seed: **0.6793 ± 0.0044** (ddof = 1).

| So sánh trên val | Macro F1 kết hợp (KTC 95%) | Macro F1 PhoBERT (KTC 95%) | Δ | KTC 95% của Δ |
|---|---|---|---|---|
| Ensemble ba seed (`hybrid_ens` − `phobert_ens`), số chính | 0.6834 [0.6547; 0.7129] | 0.6828 [0.6536; 0.7122] | +0.0006 | [-0.0134; +0.0149] |
| Seed 42 (`hybrid` − `phobert`), phụ | 0.6844 | 0.6892 [0.6586; 0.7193] | -0.0048 | [-0.0238; +0.0150] |

F1 từng lớp của ensemble: clean 0.7774, warning 0.6160, seeding 0.6569.

## Kết luận

Không đạt đủ hai điều kiện (hiệu CV dương ở 0/5 fold (cần ít nhất 4); KTC 95% của hiệu ensemble trên val [-0.0134; +0.0149] không nằm hoàn toàn trên 0) nên không viết đặc trưng rủi ro bổ sung giá trị.

## Đối chiếu dự đoán đã đăng ký

- Hiệu CV trong [-0.010; +0.015]: đúng (-0.0052).
- KTC val của hiệu ensemble chứa 0: đúng ([-0.0134; +0.0149]).
- Bỏ nhóm missing đổi Macro F1 CV dưới 0.01: đúng (+0.0030).
- Bỏ nhóm salary đổi Macro F1 CV dưới 0.01: đúng (-0.0027).
- Bỏ nhóm keyword đổi Macro F1 CV dưới 0.01: đúng (+0.0000).
- Bỏ nhóm obfuscation đổi Macro F1 CV dưới 0.01: đúng (+0.0062).
- M4-ctl, bản đủ − đối chứng trong [-0.010; +0.015]: đúng (-0.0000).
- M4-ctl, đối chứng lệch PhoBERT (M3) không quá 0.01: đúng (-0.0052).
- M3r, PhoBERT chạy lại lệch lần gốc không quá 0.01 (trung bình) và 0.02 (từng fold): đúng (-0.0021; lớn nhất 0.0112).

## Hạn chế

- Đầu phân loại là MLP một lớp ẩn, khác đầu phân loại của PhoBERT, nên hiệu số không chỉ do đặc trưng.
- Bản bỏ nhóm cờ thiếu trường vẫn còn `salary_unreadable`, và PhoBERT vẫn đọc "(trống)" trong văn bản: tín hiệu thiếu trường không bị bỏ hoàn toàn.
- Ở dạng post không có trường lương nên nhóm lương lệch xa phân phối lúc huấn luyện (mọi tin coi như không ghi lương).
- Nếu hiệu thật bằng 0, xác suất có ít nhất 4/5 fold dương chỉ do ngẫu nhiên vẫn là 6/32 (18,8%), nên điều kiện CV tự nó là bằng chứng yếu. KTC trên val lấy mẫu lại theo tin, không gồm nhiễu do huấn luyện; đối chứng không có số val.
- Các mẫu từ khóa rủi ro được soạn sau khi xem toàn bộ train, không soạn lại theo fold: có thể làm CV của các bản dùng đặc trưng cao hơn một chút; val không bị ảnh hưởng.
- CV chỉ có 5 fold và không có KTC; val 1.000 tin có nhiễu lớn; số epoch cố định theo M3, không dò lại.

## Nhận xét

- CV: bản đủ đặc trưng 0.6869 so với PhoBERT 0.6921, hiệu từng fold -0.0052 ± 0.0044, dương 0/5 fold; độ lệch chuẩn giữa fold của PhoBERT là 0.0159, lớn hơn độ lớn của hiệu.
- Val: ensemble kết hợp 0.6834, ensemble PhoBERT 0.6828, Δ +0.0006 [-0.0134; +0.0149]; ba seed 0.6793 ± 0.0044.
- Ablation (4/4 biến thể đã chạy): thay đổi lớn nhất là bỏ nhóm obfuscation, +0.0062 ± 0.0075 so với bản đủ. Khi chọn mô hình ở G2, hiệu cỡ này phải đọc cùng độ lệch giữa fold.
