# Tái lập kết quả ViJobGuard

Hướng dẫn chạy lại, từ dữ liệu đã đóng băng tới từng bảng số trong báo cáo. Mỗi bước ghi: lệnh, đầu ra, cần gì (CPU, GPU, Java, ảnh OCR) và đã chạy thử trên bản checkout sạch hay chưa.

**Chạy thử ngày 08/12/2026** (Hiệp, #224): `git archive` của `main` tại `8e695cf` giải nén vào thư mục mới, chỉ thêm `data/splits/v2/`; venv mới Python 3.12.16 cài bằng `uv pip install -r requirements.txt` (torch 2.15.0+cpu, transformers 5.27.0, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5); Windows 11, CPU, không GPU. Cột "Chạy thử" bên dưới là kết quả của lần đó: **khớp** nghĩa là file đầu ra trùng từng byte với file đã commit.

Tóm tắt lần chạy thử: 32 lệnh. **Khớp từng byte** (so sau khi bỏ ký tự CR của Windows): 15 bảng `.md` (H8, B10, B10c, B11, B12, B13, B18, B22b, B24, B27, CV accuracy, H2, H4, H5, P1 chọn ngưỡng) và `preds/b8_lr/{oof,val}.csv`; bảng của B5 và B10a khớp, trừ đoạn viết tay. **Không chạy được**: 7 lệnh, vì thiếu dữ liệu gốc `data/raw/`, VnCoreNLP hoặc đầu ra của Kaggle; lý do ghi ở từng dòng. 2 lệnh từ chối đúng thiết kế (`calibration evaluate`, `lock --check` với trọng số fit lại). Lần chạy thử tìm ra 2 lỗi, đã sửa trên branch `chore/reproduce-zip`: bảng B12 xếp các dòng bằng nhau theo thứ tự khác nhau giữa pandas 2.3 và 3.1, và 3 script ghi bảng `.md` không chỉ định UTF-8 nên dừng trên Windows. File `.png` khác byte giữa các máy (font, phiên bản matplotlib) nên không so.

## 0. Cài đặt

```bash
uv venv --python 3.12
source .venv/bin/activate              # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt     # mã nguồn, EDA, mô hình, QA
uv pip install -r requirements-app.txt # chỉ khi chạy app (phiên bản cố định, khớp mô hình của app)
```

Đặt `MPLBACKEND=Agg` khi chạy không có màn hình. Trên Windows đặt thêm `PYTHONIOENCODING=utf-8`.

## 1. Dữ liệu

Dữ liệu ViReCAX **không** có trong repo hay ZIP (User Agreement, [docs/data_card.md](data_card.md)). Bộ chia đã đóng băng (v2) ở Kaggle dataset private `dphuoc08/vijobguard-data`, chỉ cấp quyền cho thành viên nhóm và người chấm:

```bash
kaggle datasets download dphuoc08/vijobguard-data -p data/splits/v2 --unzip
```

`load_data("train" | "val" | "test")` tự kiểm MD5 với `data/splits/v2/MD5SUMS`; sai một byte là dừng.

| Bước | Lệnh | Đầu ra | Cần | Chạy thử |
|---|---|---|---|---|
| Dựng lại bộ chia từ dữ liệu gốc và so checksum | `python -m src.data.split --check` | không ghi gì | `data/raw/` (train/dev/test gốc của ViReCAX, Drive nhóm) | không chạy (máy chạy thử không có `data/raw/`) |

## 2. Thống kê mô tả và EDA (Báo cáo tiến độ 1)

Chỉ đọc train (trừ H8 đếm nhãn cả ba tập). CPU, mỗi lệnh dưới 2 phút. Các bảng có trong `qa/reproduce.yaml` được kiểm từng byte tự động bằng `python -m qa.scripts.mech_check --reproduce`.

| Bảng / hình | Lệnh | Chạy thử |
|---|---|---|
| B11, H7 | `python -m src.eda.descriptive` | **khớp** |
| H8 | `python -m src.eda.label_dist` | **khớp** |
| B4, H3 | `python -m src.eda.length` | cần VnCoreNLP (đếm token PhoBERT trên văn bản đã tách từ) |
| B5 | `python -m src.eda.ngrams` | bảng **khớp**; đoạn "Nhận xét" viết tay bị script ghi đè bằng chỗ giữ chỗ (xem ghi chú cuối mục) |
| B15, H9 | `python -m src.eda.text_noise` | cần `data/raw/` (so dữ liệu gốc với bản đã làm sạch) |
| B13 | `python -m src.eda.quality` | **khớp** |
| B12, H10 | `python -m src.eda.correlation` | **khớp** sau bản sửa thứ tự (trên cả pandas 2.3.3 và 3.1.2) |
| H4 | `python -m src.eda.salary_jobtype` | **khớp** |
| H5 | `python -m src.eda.risk_by_label` | **khớp** |
| B10 | `python -m src.eda.b10_signals` | **khớp** |
| B10c | `python -m src.features.salary_deviation` | **khớp** |
| B10a | `python -m src.features.obfuscation` | bảng **khớp**; dòng precision cần file đọc tay `data/features/obfuscation_review.csv` (`--review`) |
| H2 | `python -m src.eda.missing` (ghi thêm một dòng `results.csv`) | **khớp** sau bản sửa UTF-8 |
| B14 | `python -m src.eda.keywords` | cần VnCoreNLP, khoảng 13 phút |
| B9 | `python -m src.data.dedup` rồi `python -m src.data.review` | cần `data/raw/` |

Ghi chú: `ngrams` và `obfuscation` viết lại toàn bộ file, nên đoạn nhận xét hay số đọc tay đã có sẽ bị thay. Sau khi chạy lại, lấy lại các đoạn đó bằng `git checkout -p`.

## 3. Mô hình trên CPU: TF-IDF + LR (B8) và SVM (M1)

**Giao thức:** cấu hình chọn bằng CV 5 fold trên train (cột `fold`); val chạy **một lần** cho cấu hình đã chọn; test chỉ mở một lần ở bước 6. Script tự từ chối chạy val lần hai: nếu `results.csv` đã có dòng val của mã đó thì dừng trước khi đọc val. Vì vậy để tái lập, dùng các lệnh **không ghi kết quả mới** dưới đây.

| Việc | Lệnh | Đầu ra | Chạy thử |
|---|---|---|---|
| Xem lại lưới CV của B8 (không đọc val, không ghi) | `python -m src.models.b8_baseline --cv-only` | màn hình | chạy được, 5 phút |
| Xem lại lưới CV của SVM | `python -m src.models.svm --cv-only` | màn hình | chạy được, 6 phút |
| Dự đoán OOF và val của B8 (fit lại cấu hình đã chốt) | `python -m src.models.b8_preds` | `preds/b8_lr/{oof,val}.csv` | **khớp** |
| Fit lại LR, SVM đã đóng băng; kiểm xác suất val trùng `preds/` | `python -m src.models.frozen` | `checkpoints/*.joblib` | chạy được, sai lệch ≤ 1e-6 |
| Dự đoán in-sample (xét overfit) | `python -m src.eval.train_insample` | B27, `preds/*/train_insample.csv` | B27 **khớp**; vài xác suất khác ở chữ số thứ 8 |

Lệnh gốc đã ghi các dòng trong `reports/progress1/results.csv` (chỉ chạy lần đầu, không chạy lại): `python -m src.models.b8_baseline`, `python -m src.models.svm --nguoi … --gia-thuyet …`.

## 4. PhoBERT (cần GPU)

Huấn luyện chạy trên Kaggle (1 GPU, fp16). Dự đoán đã gộp được commit ở `preds/phobert*/`, nên các bảng so sánh ở bước 5 chạy lại được trên CPU mà không cần huấn luyện lại.

1. Tách từ bằng VnCoreNLP (Java 17, mô hình trong `vncorenlp/`, xem README), cache ở `data/segmented/`:
   `python -m src.prep.segment` (khoảng 6,5 phút trên CPU).
2. CV 5 fold cho hai cấu hình (lr 2e-5 và 3e-5), trên Kaggle:
   `python scripts/run_phobert_cv_kaggle.py --splits-dir <bộ chia v2> --segmented-dir <cache tách từ>`.
   Chép `preds/<id>_f<k>/` và `checkpoints/<id>_f<k>/` về, rồi gộp và chọn cấu hình:
   `python -m src.models.phobert_cv --models phobert_lr2e5 phobert_lr3e5` → `B19_phobert_cv.md`.
3. Huấn luyện lại trên toàn train, ba seed, mỗi seed dự đoán val một lần:
   `python scripts/run_phobert_final_kaggle.py --splits-dir … --segmented-dir …` → `preds/phobert_s{42,43,44}/val.csv`, trọng số `checkpoints/phobert_s<seed>/model/` (khoảng 0,5 GB, không commit).
4. So PhoBERT với B8 (RQ1): `python -m src.eval.phobert_rq1 --logs-dir <thư mục log 5 fold>` → `B19_phobert_rq1.md`, `B19_phobert_confusion.png`.

Chạy thử: không chạy (cần GPU). Bước gộp `phobert_cv` cũng cần thư mục dự đoán từng fold `preds/<id>_f<k>/` từ Kaggle, không commit.

## 5. So sánh, hiệu chỉnh, phân tích lỗi (Báo cáo tiến độ 2)

Chỉ đọc `preds/` và nhãn train/val; không huấn luyện, không đọc test.

| Bảng | Lệnh | Chạy thử |
|---|---|---|
| CV accuracy | `python -m src.eval.cv_accuracy` | **khớp** |
| B18, H12 | `python -m src.eval.compare --models svm b8_lr phobert phobert_ens --base svm` | **khớp** (thứ tự `--models` quyết định thứ tự dòng) |
| B24 | `python -m src.eval.compare --formats --models b8_lr phobert svm` | **khớp** |
| P1 chọn ngưỡng (trên OOF) | `python -m src.eval.calibration select --models b8_lr phobert svm` | **khớp**, kể cả `p1_thresholds.yaml`; phải truyền đủ các mô hình đã đăng ký |
| P1 đánh giá trên val | `python -m src.eval.calibration evaluate --models …` | không chạy lại: mỗi mô hình chỉ được đánh giá một lần, script từ chối |
| B22b | `python -m src.eval.error_missing` | **khớp** |
| B23 | `python -m src.eval.label_quality run --models b8_lr` | cần `data/interim/near_pairs.csv` (từ `src.data.dedup`, cần `data/raw/`) |
| B22 | `python -m src.eval.error_analysis counts` (sau B23) | cần file cờ của B23 trong `data/interim/`; phần đọc tay (`sample`, `score`) không tái lập bằng máy |

## 6. Đóng băng và mở test (G4, chạy đúng một lần)

Ba mô hình chốt ở `reports/progress2/freeze_manifest.yaml` (LR, SVM, PhoBERT seed 42), mỗi mô hình có SHA-256 của file trọng số.

```bash
python -m src.models.frozen                     # fit lại LR, SVM; kiểm xác suất val trùng preds/ đã commit
python -m src.eval.lock --check                 # kiểm manifest, hash, registry; không đọc test
python -m src.eval.lock --nguoi … --ma G4 --gia-thuyet …   # mở test MỘT lần, ghi preds/<id>/test*.csv và test_lock.yaml
```

`lock` từ chối chạy khi đã có dòng `che_do=test` hoặc file `test_lock.yaml`. Hash của file `.joblib` phụ thuộc máy (cùng xác suất, khác byte), nên lock dùng đúng file trọng số đã ghi hash trong manifest, không fit lại ở máy khác. Trọng số không nằm trong repo hay ZIP: xem mục "Mô hình đã lưu" bên dưới.

Chạy thử: `lock --check` trên bản sạch **từ chối** như thiết kế: file `.joblib` vừa fit lại có SHA-256 khác manifest. Lock chưa chạy (chờ #136).

## 7. OCR (RQ3)

Ảnh tin tuyển dụng không có trong repo hay ZIP (ảnh thật có thông tin cá nhân; ảnh dựng lấy chữ từ tập test). Các bảng B7, B16, H13, B21 chỉ tái lập được khi có thư mục ảnh của nhóm; lệnh và cấu hình máy đo ở [docs/ocr_notes.md](ocr_notes.md).

## 8. App

[app/README.md](../app/README.md): chạy local, deploy, ca kiểm `qa/app_cases.yaml`, đo độ trễ và RAM (`python -m qa.scripts.app_bench`).

## 9. Kiểm toàn bộ

```bash
python -m pytest -q                     # test đơn vị (test cần data/ tự bỏ qua khi không có dữ liệu)
python -m qa.scripts.facts --check      # facts.yaml khớp các bảng .md hiện có
python -m qa.scripts.mech_check --reproduce   # pytest + giao thức + registry + riêng tư + tái lập từng byte
```

Chạy thử: `pytest`: 850 passed, 12 skipped, 37 failed. Cả 37 chỉ lỗi trên Windows, ở test OCR: 16 test cần quyền tạo symlink, 21 test do mã hóa cp1252. CI trên Linux không gặp. `facts --check` sạch sau hai bản sửa ở trên.

## Mô hình đã lưu

Trọng số không nằm trong repo hay ZIP nộp bài: theo [docs/data_card.md](data_card.md) (mục "Mô hình đã huấn luyện và app công khai"), trọng số được coi là dẫn xuất của ViReCAX nên chỉ để ở nơi private và chỉ nộp cho người chấm qua kênh riêng. Mỗi file nộp kèm SHA-256 để đối chiếu với `freeze_manifest.yaml`.

## Đóng ZIP mã nguồn

```bash
python scripts/make_zip.py --list   # xem trước danh sách file
python scripts/make_zip.py          # dist/ViJobGuard_src_<sha>.zip, in SHA-256
```

ZIP lấy từ `git archive` (chỉ file đã commit), bỏ `data/`, trọng số, ảnh ngoài `reports/` và `docs/`, notebook; dừng hẳn nếu gặp file `.csv` có cột văn bản hoặc nhãn của ViReCAX hoặc chuỗi giống token. Cùng commit cho cùng một file ZIP (cùng SHA-256).
