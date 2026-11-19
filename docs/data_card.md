# Thẻ dữ liệu ViJobGuard v2 (bản nháp B1)

Bản hiện hành: **v2**, đóng băng CN 01/11/2026. Người phụ trách: Phước. Tạo bằng `python -m src.data.split`.
**Không ai sửa file trong `data/splits/v*/`.** Nếu thấy lỗi thì báo Phước để ra bản mới (plan-to-w6.md, mục 5).

## Lịch sử phiên bản

| Bản | Ngày | Ngưỡng gần trùng | train / val / test | Lý do |
|---|---|---|---|---|
| v1 | T5 29/10 | 0,9 | 8.437 / 1.147 / 2.298 | Ngưỡng mặc định trong plan, chưa kiểm tra bằng mắt |
| **v2** | CN 01/11 | **0,7** | 8.437 / 1.000 / 1.988 | Đọc tay hai vòng (#8): mọi cặp ≥ 0,7 là cùng một tin (28/28); 13,3% tin val/test của v1 vẫn có tin train giống ≥ 0,7 |

Train **không đổi** giữa v1 và v2 (cùng 8.437 tin, cùng nội dung). Thay đổi: val/test nhỏ hơn, `cluster_id` và `fold` gom theo ngưỡng 0,7.
Code viết cho v1 vẫn chạy: `load_v1()` đọc v1, `load_data()` đọc bản hiện hành.

## Nguồn và quyền sử dụng

- **ViReCAX** (Nguyen và cộng sự, *Neural Computing and Applications*, 2026, DOI [10.1007/s00521-026-12153-5](https://doi.org/10.1007/s00521-026-12153-5)), do UIT, ĐHQG-HCM xây dựng. Nhóm nhận dữ liệu trực tiếp từ tác giả ngày 27/10/2026.
- Tin tuyển dụng trên muaban.net, đăng từ 05/2022 đến 07/2023, thuộc 27 nhóm ngành. Gán nhãn thủ công, kappa trung bình 0,60.
- SĐT, tên người liên hệ và phần lớn tên công ty đã được tác giả che sẵn (`09XXXXXX08`, `<XXX>`, `M.D`).
- **Điều khoản sử dụng:** xem mục ngay dưới.
- Lưu trữ: Kaggle dataset **private** [`dphuoc08/vijobguard-data`](https://www.kaggle.com/datasets/dphuoc08/vijobguard-data), chỉ chia sẻ cho 5 thành viên (Settings → Sharing). Phiên bản mới nhất trên Kaggle là bản hiện hành; v1 nằm trong lịch sử phiên bản của dataset. Không đưa lên repo, không bật public, không đính kèm vào app.

## Điều khoản sử dụng (ViReCAX User Agreement)

Nguồn: mẫu thỏa thuận `ViReCAX_User_Agreement.docx` của nhóm tác giả (gửi bản PDF đã ký cho email liên hệ trong repo GitHub `quocnguyenx43/ViReCAX`).
Với sinh viên, thỏa thuận phải do **giảng viên hướng dẫn ký**. Bản PDF nhóm đã gửi tác giả **có chữ ký của TS. Bùi Tiến Lên** (Đạt xác nhận T2 02/11/2026).

| Điều khoản | Áp dụng cho ViJobGuard |
|---|---|
| Chỉ dùng cho nghiên cứu phi lợi nhuận về xử lý ngôn ngữ tự nhiên và cho giáo dục; **không dùng trong hệ thống thương mại** | Đồ án môn học là hợp lệ. App demo ghi rõ "phục vụ học tập, phi thương mại"; không thương mại hóa, không gắn quảng cáo |
| **Không phát tán dữ liệu**, kể cả bản đã chỉnh sửa hay cải tiến | Mọi bản (thô, v1, v2) chỉ nằm ở Kaggle private, dùng nội bộ 5 thành viên. Không đưa lên repo, không bật public, không đóng gói vào app, không gửi ra ngoài nhóm. **App không được hiển thị tin của ViReCAX cho người dùng**: tính năng kiểu "tin này giống N tin đã biết" chỉ được trả về số đếm hoặc độ giống, không trả về nội dung tin |
| Được công bố **tóm tắt, phân tích, diễn giải** về dữ liệu, **với điều kiện không thể dựng lại thông tin** từ đó | Bảng đếm, tỷ lệ, biểu đồ, n-gram đặc trưng: được. Ví dụ trong báo cáo và slide: chỉ trích **đoạn ngắn** (một vài câu), che SĐT, tên, địa chỉ; **không dán nguyên một tin**; không công bố `recruitment_id` kèm nội dung |
| Tên và địa điểm trong dữ liệu nếu trùng với người hay tổ chức thật là ngẫu nhiên | Ghi câu miễn trừ này ở mục Dữ liệu của báo cáo |
| **Bắt buộc trích dẫn** paper ViReCAX trong mọi công bố dùng dữ liệu | Trích dẫn theo bản đã xuất bản (dưới). Mẫu thỏa thuận ghi thứ tự tác giả "Tran, Truong", bản xuất bản ghi "Truong, Tran"; dùng theo bản xuất bản kèm DOI |

Trích dẫn:

> Vuong-Quoc Huynh Nguyen, Bao-Khanh Phuoc Truong, Anh Hoang Tran, Duong Tien Pham, Son T. Luu, Trong-Hop Do. 2026. Abnormal job postings detection with explanation on Vietnamese job hunter platforms. *Neural Computing and Applications*, 38:445. Springer. https://doi.org/10.1007/s00521-026-12153-5

Ghi chú: mô hình đã huấn luyện được dùng trong app (không kèm dữ liệu). Việc chia sẻ dataset trong Kaggle private cho 5 thành viên được hiểu là dùng nội bộ của nhóm thực hiện đồ án dưới thỏa thuận đã ký, không phải phát tán.

### Mô hình đã huấn luyện và app công khai (L1, T3 17/11/2026)

Thỏa thuận **không có điều nào nhắc tới mô hình** huấn luyện từ dữ liệu. Các điều liên quan, trích nguyên văn (đánh số theo thứ tự gạch đầu dòng trong mục "Terms and Conditions"):

> - Điều 1: "The dataset is only used for non-profit research for natural language processing and education."
> - Điều 2: "The dataset is not allowed to be used in commercial systems."
> - Điều 3: "Do not redistribute the dataset. This dataset may be modified or improved to serve a research purpose better, but the edited dataset may not be distributed."
> - Điều 5: "Summaries, analyses, and interpretations of the properties of the dataset may be derived and published, provided it is not possible to reconstruct the information from these summaries."

Nhóm hiểu theo hướng thận trọng: trọng số mô hình được xem như một dạng dẫn xuất của dữ liệu, nên áp điều 3 và điều kiện "không dựng lại được thông tin" của điều 5.

Lý do thận trọng có số đo: pipeline B8 (TF-IDF 1–2gram, `min_df=2`, LR) fit trên train lưu **74.678 n-gram âm tiết** lấy từ các tin (mỗi n-gram có trong ít nhất 2 tin) trong `vocabulary_`; file pickle nặng 3,6 MB (sklearn 1.9.1, không lưu thuộc tính `stop_words_`). Từ một túi n-gram khó dựng lại nguyên tin, nhưng các tin gần trùng có chung nhiều n-gram hiếm. Mô hình ngôn ngữ đã được chứng minh có thể ghi nhớ và để lộ đoạn văn bản huấn luyện (Carlini và cộng sự, 2021, trên mô hình sinh văn bản); với PhoBERT fine-tune để phân loại thì rủi ro thấp hơn nhưng nhóm không đo, nên cũng giữ private.

| Câu hỏi | Kết luận |
|---|---|
| Chạy app công khai trên Hugging Face Spaces? | **Được.** App phục vụ học tập, phi thương mại (điều 1, 2): không quảng cáo, không thu phí, giao diện ghi rõ "phục vụ học tập, phi thương mại". App không trả về văn bản ViReCAX (đã ghi ở bảng trên) |
| Lưu trọng số trên Hugging Face Hub? | **Được, ở repo private**, chỉ cấp quyền cho 5 thành viên (giống Kaggle private). **Không công khai trọng số**, không đính trọng số vào bài nộp công khai |
| Trọng số có được nằm trong repo của Space? | **Không.** Space công khai thì mọi file trong repo của Space đều tải về được. App tải mô hình từ repo private lúc khởi động bằng token lưu trong Secrets của Space |
| Ảnh Docker hoặc repo Space có kèm dữ liệu? | **Không.** Không chép `data/` vào ảnh; `.dockerignore` loại `data/`, `*.csv` |
| App có được lộ n-gram của mô hình? | Lớp giải thích được hiện vài n-gram ngắn có trọng số cao nhất cho **tin người dùng nhập** (là phân tích, điều 5). Không có endpoint trả toàn bộ từ vựng hay toàn bộ hệ số |
| Nộp mô hình cho thầy? | Nộp qua kênh riêng của môn (không công khai) hoặc cấp quyền đọc repo private. Không đăng lên nơi công khai |
| Báo cáo, slide | Giữ quy tắc ở bảng trên; mọi công bố trích dẫn paper ViReCAX |

**Không cần hỏi tác giả** với cách dùng trên, vì không phát tán dữ liệu hay trọng số ra ngoài nhóm và người chấm. Chỉ soạn email hỏi tác giả nếu sau này nhóm muốn **công khai trọng số**. Luật 9 của kế hoạch (trọng số ở repo private trên Hugging Face Hub) giữ nguyên.

Tham khảo: Carlini, N. và cộng sự (2021). Extracting Training Data from Large Language Models. *USENIX Security Symposium*.

## Nhãn

| Task | Cột | Giá trị |
|---|---|---|
| 1: loại tin | `label` | `clean` (rõ ràng, đầy đủ), `warning` (thiếu, mơ hồ, mâu thuẫn, không xác minh được), `seeding` (thêm thắt, phóng đại để thu hút) |
| 2: từng khía cạnh | `title_aspect`, `desc_aspect`, `company_aspect`, `other_aspect` | POSITIVE / NEGATIVE / NOT-MENTIONED / NEUTRAL |
| 3: giải thích | `explanation` | Câu tiếng Việt, mỗi khía cạnh một vế |

Các cột nhãn **không được** đưa vào đầu vào mô hình (`build_text()` sẽ báo lỗi nếu có).

## Các file trong `data/splits/v2/`

| File | Số tin | Nội dung |
|---|---|---|
| `train.csv` | 8.437 | Toàn bộ train gốc, có cột `fold` |
| `val.csv` | 1.000 | `dev.csv` gốc, đã bỏ 205 tin gần trùng với train |
| `test.csv` | 1.988 | `test.csv` gốc, đã bỏ 424 tin gần trùng với train |
| `removed.csv` | 629 | Các tin bị loại, thêm cột `drop_reason` |
| `MD5SUMS` | | Checksum của 4 file trên |

Checksum (md5):

```
f6019fecb6ece2557297376b8c18983c  train.csv
7ec5811f447823b7f18cc5457ca7bc96  val.csv
4da5831c450bd28fceccf4e01317a14f  test.csv
a17948f992d14076e7253a2184784938  removed.csv
```

<details><summary>Checksum v1</summary>

```
c83f299312e97ea4db1c2920af28e0eb  train.csv
3d519b7c295d7ff4eff221285ded0f11  val.csv
112fecaf833d2bca631cb1204824245b  test.csv
6c1fc08ced875b0e7faf8ca32e0ea7db  removed.csv
```
</details>

### Các cột

| Cột | Ý nghĩa |
|---|---|
| `recruitment_id`, `split` | Mã tin, tập (`train` / `val` / `test`) |
| `label`, `*_aspect`, `explanation` | Nhãn (xem trên) |
| `title` … `max_age` (19 trường) | Đã làm sạch nền: bỏ HTML, NFC, gộp khoảng trắng, sửa mã che bị chèn giữa ký tự, tuổi `18.0` thành `18`. Ô trống là `""` |
| `text_orig` | `build_text()` trên dữ liệu gốc, để đối chiếu và lấy ví dụ trước/sau |
| `text_base` | `build_text()` sau làm sạch nền; còn chữ hoa, emoji, chữ kiểu 𝐊. Dành cho `risk.py`, `obfuscation.py` |
| `text` | P0 (bỏ emoji, chữ thường). Dành cho baseline và PhoBERT |
| `cluster_id`, `cluster_size` | Cụm gần trùng (cosine ≥ 0,7), tính trên cả ba tập; `cluster_size` đếm cả tin ở tập khác |
| `max_sim_train` | Cosine lớn nhất với một tin train khác (đo mức rò rỉ ở ngưỡng bất kỳ) |
| `fold` | 0–4 cho train (5-fold, chia theo `cluster_id`, phân tầng theo nhãn, seed 42); −1 ở val và test |

## Cách dùng

Tải về (cần Kaggle CLI và token, xem README):

```bash
kaggle datasets download dphuoc08/vijobguard-data -p data/splits/v2 --unzip
```

Trên Kaggle Notebook: Add Input → Your Datasets (hoặc Shared with you) → `vijobguard-data`; file nằm ở `/kaggle/input/vijobguard-data/`, đọc bằng `load_data("train", splits_dir="/kaggle/input/vijobguard-data")`.

```python
from src.data.split import load_data
train = load_data("train")      # bản hiện hành (v2); tự kiểm tra checksum
```

- **Hiệp:** chạy CV bằng cột `fold` có sẵn (`PredefinedSplit(train["fold"])`), không tự chia lại. Để đo F1 trước khử trùng (test/val gốc của ViReCAX) thì ghép `val.csv` với các dòng `split == "val"` trong `removed.csv`.
- **Khang:** cần `sep=" </s> "` thì dựng lại văn bản từ các trường đã làm sạch: `build_texts(df, sep=" </s> ").map(normalize_p0)`.
- **Phúc:** H2 tính trên các trường đã làm sạch. Trường chỉ có thẻ HTML giờ đã thành `""`.
- **Đạt:** lấy văn bản dựng ảnh từ `test.csv` (cột `text_base`). Không xem cột nhãn.
- Kiểm tra bản trên máy mình có khớp không: `python -m src.data.split --check` (cần `data/raw/`, chạy khoảng 1 phút).

## Quy trình (B2)

1. Đọc `data/raw/` (`load.py`): kiểm tra cột, nhãn, `recruitment_id` không trùng.
2. Làm sạch nền và P0 (`clean.py`).
3. Khử trùng lặp (`dedup.py`) trên phần nội dung (không tên trường, không ghi "(trống)"): trùng hoàn toàn theo md5, gần trùng theo cosine TF-IDF ký tự `char_wb` 3–5-gram, IDF học trên train.
4. Loại khỏi val/test các tin có tin train giống ≥ 0,7. Train giữ nguyên, các tin gần trùng trong train được gom chung cụm.
5. Gán fold, ghi file, checksum (`split.py`).

| Bước | train | val | test | Tổng |
|---|---|---|---|---|
| Dữ liệu gốc (ViReCAX) | 8.437 | 1.205 | 2.412 | 12.054 |
| Loại: trùng hoàn toàn trong cùng tập | 0 | 0 | 0 | 0 |
| Loại: gần trùng với train (≥ 0,7) | 0 | −205 | −424 | −629 |
| **Còn lại (v2)** | **8.437** | **1.000** | **1.988** | **11.425** |

## Phân bố nhãn (B3)

| Tập | clean | warning | seeding | Tổng |
|---|---|---|---|---|
| train | 3.654 (43,3%) | 2.767 (32,8%) | 2.016 (23,9%) | 8.437 |
| val | 447 (44,7%) | 307 (30,7%) | 246 (24,6%) | 1.000 |
| test | 894 (45,0%) | 617 (31,0%) | 477 (24,0%) | 1.988 |

Mỗi fold có khoảng 1.686–1.691 tin; số tin mỗi nhãn giữa các fold lệch nhau tối đa 3. Không cụm nào nằm ở hai fold.

## Mức rò rỉ và lưu ý

- Trước khi khử trùng, 17,0% tin val và 17,6% tin test có tin train giống ≥ 0,7 (ở 0,9 chỉ là 4,8% và 4,7%).
- Tin bị loại nghiêng về WARNING (41,2%, so với 32,7% trong val+test gốc) và ít CLEAN hơn (30,7% so với 42,4%), nên val/test của v2 có tỷ lệ CLEAN cao hơn train khoảng 1,5 điểm phần trăm.
- 10.349 cụm, 794 cụm có hơn 1 tin; cụm lớn nhất có 157 tin trên cả ba tập (107 tin trong train, 1,3% train).
- 35% cặp gần trùng ≥ 0,7 mang nhãn khác nhau. Theo đọc tay, các cặp này là cùng một tin, nên đây là nhiễu nhãn. **Nhãn được giữ nguyên**, không sửa.
- Ngưỡng 0,7 dựa trên một người chấm (Phước). Đang nhờ Đạt chấm mù độc lập để đo độ đồng thuận.
- Chi tiết đọc tay và so sánh các ngưỡng: `reports/progress1/figures/B9_manual_review.md`, `B9_thresholds.md`.
