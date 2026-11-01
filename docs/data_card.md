# Thẻ dữ liệu ViJobGuard v1 (bản nháp B1)

Đóng băng T5 29/10/2026. Người phụ trách: Phước. Tạo bằng `python -m src.data.split`.
**Không ai sửa file trong `data/splits/v1/`.** Nếu thấy lỗi thì báo Phước để ra v2 (plan-to-w6.md, mục 5).

## Nguồn và quyền sử dụng

- **ViReCAX** (Nguyen và cộng sự, *Neural Computing and Applications*, 2026, DOI [10.1007/s00521-026-12153-5](https://doi.org/10.1007/s00521-026-12153-5)), do UIT, ĐHQG-HCM xây dựng. Nhóm nhận dữ liệu trực tiếp từ tác giả ngày 27/10/2026.
- Tin tuyển dụng trên muaban.net, đăng từ 05/2022 đến 07/2023, thuộc 27 nhóm ngành. Gán nhãn thủ công, kappa trung bình 0,60.
- SĐT và tên người liên hệ đã được tác giả che sẵn (`09XXXXXX08`, `<XXX>`, `M.D`).
- **Điều khoản sử dụng:** *chưa điền, chờ đọc User Agreement* (phát tán, trích dẫn, ví dụ trong báo cáo, slide, app).
- Lưu trữ: Kaggle dataset **private** [`dphuoc08/vijobguard-data`](https://www.kaggle.com/datasets/dphuoc08/vijobguard-data), chỉ chia sẻ cho 5 thành viên (Settings → Sharing). Không đưa lên repo, không bật public, không đính kèm vào app.

## Nhãn

| Task | Cột | Giá trị |
|---|---|---|
| 1: loại tin | `label` | `clean` (rõ ràng, đầy đủ), `warning` (thiếu, mơ hồ, mâu thuẫn, không xác minh được), `seeding` (thêm thắt, phóng đại để thu hút) |
| 2: từng khía cạnh | `title_aspect`, `desc_aspect`, `company_aspect`, `other_aspect` | POSITIVE / NEGATIVE / NOT-MENTIONED / NEUTRAL |
| 3: giải thích | `explanation` | Câu tiếng Việt, mỗi khía cạnh một vế |

Các cột nhãn **không được** đưa vào đầu vào mô hình (`build_text()` sẽ báo lỗi nếu có).

## Các file trong `data/splits/v1/`

| File | Số tin | Nội dung |
|---|---|---|
| `train.csv` | 8.437 | Toàn bộ train gốc, có cột `fold` |
| `val.csv` | 1.147 | `dev.csv` gốc, đã bỏ 58 tin gần trùng với train |
| `test.csv` | 2.298 | `test.csv` gốc, đã bỏ 114 tin gần trùng với train |
| `removed.csv` | 172 | Các tin bị loại, thêm cột `drop_reason` |
| `MD5SUMS` | | Checksum của 4 file trên |

Checksum (md5):

```
c83f299312e97ea4db1c2920af28e0eb  train.csv
3d519b7c295d7ff4eff221285ded0f11  val.csv
112fecaf833d2bca631cb1204824245b  test.csv
6c1fc08ced875b0e7faf8ca32e0ea7db  removed.csv
```

### Các cột

| Cột | Ý nghĩa |
|---|---|
| `recruitment_id`, `split` | Mã tin, tập (`train` / `val` / `test`) |
| `label`, `*_aspect`, `explanation` | Nhãn (xem trên) |
| `title` … `max_age` (19 trường) | Đã làm sạch nền: bỏ HTML, NFC, gộp khoảng trắng, sửa mã che bị chèn giữa ký tự, tuổi `18.0` thành `18`. Ô trống là `""` |
| `text_orig` | `build_text()` trên dữ liệu gốc, để đối chiếu và lấy ví dụ trước/sau |
| `text_base` | `build_text()` sau làm sạch nền; còn chữ hoa, emoji, chữ kiểu 𝐊. Dành cho `risk.py`, `obfuscation.py` |
| `text` | P0 (bỏ emoji, chữ thường). Dành cho baseline và PhoBERT |
| `cluster_id`, `cluster_size` | Cụm gần trùng (cosine ≥ 0,9), tính trên cả ba tập; `cluster_size` đếm cả tin ở tập khác |
| `max_sim_train` | Cosine lớn nhất với một tin train khác (đo mức rò rỉ ở ngưỡng bất kỳ) |
| `fold` | 0–4 cho train (5-fold, chia theo `cluster_id`, phân tầng theo nhãn, seed 42); −1 ở val và test |

## Cách dùng

Tải về (cần Kaggle CLI và token, xem README):

```bash
kaggle datasets download dphuoc08/vijobguard-data -p data/splits/v1 --unzip
```

Trên Kaggle Notebook: Add Input → Your Datasets (hoặc Shared with you) → `vijobguard-data`; file nằm ở `/kaggle/input/vijobguard-data/`, đọc bằng `load_v1("train", "/kaggle/input/vijobguard-data")`.

```python
from src.data.split import load_v1
train = load_v1("train")        # tự kiểm tra checksum, báo lỗi nếu file khác bản đóng băng
```

- **Hiệp:** chạy CV bằng cột `fold` có sẵn (`PredefinedSplit(train["fold"])`), không tự chia lại, để số CV của mọi người so được với nhau. Để đo F1 trước khử trùng thì ghép `val.csv` với các dòng `split == "val"` trong `removed.csv`.
- **Khang:** cần `sep=" </s> "` thì dựng lại văn bản từ các trường đã làm sạch: `build_texts(df, sep=" </s> ").map(normalize_p0)`.
- **Phúc:** H2 tính trên các trường đã làm sạch. Trường chỉ có thẻ HTML giờ đã thành `""`.
- **Đạt:** lấy văn bản dựng ảnh từ `test.csv` (cột `text_base`). Không xem cột nhãn.
- Kiểm tra bản trên máy mình có khớp không: `python -m src.data.split --check` (cần `data/raw/`, chạy khoảng 1 phút).

## Quy trình (B2)

1. Đọc `data/raw/` (`load.py`): kiểm tra cột, nhãn, `recruitment_id` không trùng.
2. Làm sạch nền và P0 (`clean.py`).
3. Khử trùng lặp (`dedup.py`) trên phần nội dung (không tên trường, không ghi "(trống)"): trùng hoàn toàn theo md5, gần trùng theo cosine TF-IDF ký tự `char_wb` 3–5-gram, IDF học trên train.
4. Loại khỏi val/test các tin có tin train giống ≥ 0,9. Train giữ nguyên, các tin gần trùng trong train được gom chung cụm.
5. Gán fold, ghi file, checksum (`split.py`).

| Bước | train | val | test | Tổng |
|---|---|---|---|---|
| Dữ liệu gốc (ViReCAX) | 8.437 | 1.205 | 2.412 | 12.054 |
| Loại: trùng hoàn toàn trong cùng tập | 0 | 0 | 0 | 0 |
| Loại: gần trùng với train (≥ 0,9) | 0 | −58 | −114 | −172 |
| **Còn lại (v1)** | **8.437** | **1.147** | **2.298** | **11.882** |

## Phân bố nhãn (B3)

| Tập | clean | warning | seeding | Tổng |
|---|---|---|---|---|
| train | 3.654 (43,3%) | 2.767 (32,8%) | 2.016 (23,9%) | 8.437 |
| val | 494 (43,1%) | 367 (32,0%) | 286 (24,9%) | 1.147 |
| test | 995 (43,3%) | 734 (31,9%) | 569 (24,8%) | 2.298 |

Mỗi fold có khoảng 1.687 tin; tỷ lệ nhãn giữa các fold lệch nhau không quá 1 tin.

## Mức rò rỉ và lưu ý

- Trước khi khử trùng, 4,8% tin val và 4,7% tin test có tin train giống ≥ 0,9 (ở ngưỡng 0,8 là 11,6% và 12,1%).
- 11.619 cụm, 247 cụm có hơn 1 tin; cụm lớn nhất có 75 tin (tuyển tài xế đăng hàng loạt ở nhiều tỉnh).
- 36% cặp gần trùng ≥ 0,9 mang nhãn khác nhau, phần lớn là WARNING ↔ SEEDING. **Nhãn được giữ nguyên**, không sửa.
- Ngưỡng 0,9 chưa được kiểm tra bằng đọc tay (20 cặp, B9). Nếu đọc tay cho thấy ngưỡng sai rõ rệt thì ra v2.
