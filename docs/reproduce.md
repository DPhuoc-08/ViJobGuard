# Tái lập kết quả ViJobGuard

Hướng dẫn chạy lại, từ dữ liệu đã đóng băng tới từng bảng số trong báo cáo. Mỗi bước ghi: lệnh, đầu ra, cần gì (CPU, GPU, Java, ảnh OCR) và kết quả chạy thử.

**Chạy thử bản sạch ngày 30/12/2026** (Hiệp, #224): `git archive` của `main` tại `99e24c5` giải nén vào thư mục mới, chỉ thêm `data/splits/v2/`; venv mới Python 3.12.16 cài đúng `requirements.txt` bằng `uv` (torch 2.15.0+cpu, transformers 5.22.2, accelerate 1.15.0, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4); Windows 11, CPU, không GPU, không đặt `HF_TOKEN`. (Các lệnh cần kiểm lịch sử commit bằng `git` như `mech_check --only reproduce`, `app_select`, `calibration evaluate` được kiểm bổ sung trong `git worktree` sạch tại cùng commit `99e24c5`.) Cột "Chạy thử" bên dưới ghi kết quả lượt này (**khớp** = trùng từng byte sau khi bỏ ký tự CR của Windows).

Tóm tắt lượt chạy thử 30/12 trên `main@99e24c5`: **19 bảng `.md` và file cấu hình khớp từng byte** (H8, B10, B10a, B10c, B11, B12, B13, B5, B5 `text_checks`, H2, H4, H5, B18, B18-test, B22b, B24, B27, CV accuracy, P1 chọn ngưỡng + `p1_thresholds.yaml`), cùng `preds/b8_lr/{oof,val}.csv` và `preds/svm/train_insample.csv`; 8 lệnh trên bản sạch không chạy được vì thiếu `data/raw/`, VnCoreNLP, GPU/đầu ra từng fold từ Kaggle hoặc tập ảnh dựng RQ3; 6 lệnh bảo vệ giao thức/hash từ chối đúng thiết kế (`calibration evaluate`, `calibration evaluate-test`, `lock --check`, `app_select cv`, `app_select val`, `app.export_model` với file `.joblib` fit lại). Phát hiện và sửa lỗi thiếu `pytest.importorskip("fastapi")` ở `tests/test_app_ocr_limits.py` khi chạy `pytest` trong venv chỉ cài `requirements.txt`. File `.png` khác byte giữa các máy (font, phiên bản matplotlib) nên không so. (Lượt chạy thử bản sạch đầu tiên ngày 08/12/2026 tại `8e695cf` trước G4 đã sửa thứ tự dòng hòa ở B12, mã hóa UTF-8 trên Windows ở `missing.py`/`review.py`/`split.py` và giữ phần viết tay ở B5/B10a.)

## 0. Cài đặt

`requirements.txt` ghim bộ phiên bản cho LR/SVM, lượt test G4 và các bảng báo cáo (`numpy==2.5.4`). Ứng dụng dùng `requirements-app.txt` (`numpy==2.3.5`, khớp mô hình đã xuất cho app), nên cài ở **venv riêng** — không cài chung hai file trong một lệnh hay cùng một venv.

```bash
# Môi trường phân tích, huấn luyện LR/SVM, sinh bảng và QA
uv venv --python 3.12
source .venv/bin/activate              # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# Môi trường chạy ứng dụng (venv riêng, không cài chung với requirements.txt)
uv venv .venv-app --python 3.12
source .venv-app/bin/activate          # Windows: .venv-app\Scripts\activate
uv pip install -r requirements-app.txt
```

Đặt `MPLBACKEND=Agg` khi chạy không có màn hình. Trên Windows đặt thêm `PYTHONUTF8=1` (hoặc `PYTHONIOENCODING=utf-8`).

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

Chỉ đọc train (trừ H8 đếm nhãn cả ba tập). CPU, mỗi lệnh dưới 2 phút. Các bảng tái lập được trực tiếp từ `data/splits/v2/` nằm trong `qa/reproduce.yaml` và được kiểm từng byte tự động bằng `python -m qa.scripts.mech_check --reproduce` (không đưa lệnh cần VnCoreNLP hay `data/raw/` vào `reproduce.yaml`).

| Bảng / hình | Lệnh | Chạy thử |
|---|---|---|
| B11, H7 | `python -m src.eda.descriptive` | **khớp** |
| H8 | `python -m src.eda.label_dist` | **khớp** |
| B4, H3 | `python -m src.eda.length` | cần VnCoreNLP (đếm token PhoBERT trên văn bản đã tách từ) |
| B5 | `python -m src.eda.ngrams` | **khớp** (sau bản sửa giữ `## Nhận xét` viết tay) |
| Kiểm tra B5 cho mục 3.2 báo cáo cuối | `python -m src.eda.text_checks` | **khớp** |
| B15, H9 | `python -m src.eda.text_noise` | cần `data/raw/` (so dữ liệu gốc với bản đã làm sạch) |
| B13 | `python -m src.eda.quality` | **khớp** |
| B12, H10 | `python -m src.eda.correlation` | **khớp** sau bản sửa thứ tự (trên cả pandas 2.3.3 và 3.1.2) |
| H4 | `python -m src.eda.salary_jobtype` | **khớp** |
| H5 | `python -m src.eda.risk_by_label` | **khớp** |
| B10 | `python -m src.eda.b10_signals` | **khớp** |
| B10c | `python -m src.features.salary_deviation` | **khớp** |
| B10a | `python -m src.features.obfuscation` | **khớp** (sau bản sửa giữ `## Precision` đã đọc tay khi không truyền `--review`) |
| H2 | `python -m src.eda.missing` (ghi thêm một dòng `results.csv`) | **khớp** sau bản sửa UTF-8 |
| B14 | `python -m src.eda.keywords` | cần VnCoreNLP, khoảng 13 phút |
| B9 | `python -m src.data.dedup` rồi `python -m src.data.review` | cần `data/raw/` |

## 3. Mô hình trên CPU: TF-IDF + LR (B8) và SVM (M1)

**Giao thức:** cấu hình chọn bằng CV 5 fold trên train (cột `fold`); val chạy **một lần** cho cấu hình đã chọn; test chỉ mở một lần ở bước 6. Script tự từ chối chạy val lần hai: nếu `results.csv` đã có dòng val của mã đó thì dừng trước khi đọc val. Vì vậy để tái lập, dùng các lệnh **không ghi kết quả mới** dưới đây.

| Việc | Lệnh | Đầu ra | Chạy thử |
|---|---|---|---|
| Xem lại lưới CV của B8 (không đọc val, không ghi) | `python -m src.models.b8_baseline --cv-only` | màn hình | chạy được, 5 phút |
| Xem lại lưới CV của SVM | `python -m src.models.svm --cv-only` | màn hình | chạy được, 6 phút |
| Dự đoán OOF và val của B8 (fit lại cấu hình đã chốt) | `python -m src.models.b8_preds` | `preds/b8_lr/{oof,val}.csv` | **khớp** |
| Fit lại LR, SVM đã đóng băng; kiểm xác suất val trùng `preds/` | `python -m src.models.frozen` | `checkpoints/*.joblib` | chạy được, sai lệch ≤ 1e-6 |
| Dự đoán in-sample (xét overfit) | `python -m src.eval.train_insample` | B27, `preds/*/train_insample.csv` | B27 và `preds/svm/train_insample.csv` **khớp**; `preds/b8_lr/train_insample.csv` khác ở chữ số thứ 8 trên 7/8.437 dòng |

Lệnh gốc đã ghi các dòng trong `reports/progress1/results.csv` (chỉ chạy lần đầu, không chạy lại): `python -m src.models.b8_baseline`, `python -m src.models.svm --nguoi … --gia-thuyet …`.

## 4. PhoBERT và mô hình kết hợp (cần GPU)

Huấn luyện chạy trên Kaggle (1 GPU, fp16). Dự đoán đã gộp được commit ở `preds/phobert*/`, nên các bảng so sánh ở bước 5 và 6 chạy lại được trên CPU mà không cần huấn luyện lại.

- **Phiên bản môi trường Kaggle:** lượt huấn luyện PhoBERT gốc (CV và 3 seed M3) nhóm **không ghi lại** phiên bản thư viện. Lượt chạy RQ2 (mô hình kết hợp, đối chứng và PhoBERT chạy lại) chạy trên Kaggle với Python 3.13.16, `torch==2.11.0`, `transformers==5.20.2`, `scikit-learn==1.6.1`, `pandas==2.3.3`, `numpy==2.1.3`. Trên Kaggle **không** chạy `pip install -r requirements.txt` vì file này ghim `torch==2.15.0` và sẽ ghi đè `torch` có sẵn của Kaggle.

1. Tách từ bằng VnCoreNLP (Java 17, mô hình trong `vncorenlp/`, xem README), cache ở `data/segmented/`:
   `python -m src.prep.segment` (khoảng 6,5 phút trên CPU).
2. CV 5 fold cho hai cấu hình (lr 2e-5 và 3e-5), trên Kaggle:
   `python scripts/run_phobert_cv_kaggle.py --splits-dir <bộ chia v2> --segmented-dir <cache tách từ>`.
   Chép `preds/<id>_f<k>/` và `checkpoints/<id>_f<k>/` về, rồi gộp và chọn cấu hình:
   `python -m src.models.phobert_cv --models phobert_lr2e5 phobert_lr3e5` → `B19_phobert_cv.md`.
   Đường học train/validation theo epoch: `python -m src.eval.phobert_curve` → `H6_phobert_curve_cv.md`, `H6_phobert_curve_cv.png`.
3. Huấn luyện lại trên toàn train, ba seed, mỗi seed dự đoán val một lần:
   `python scripts/run_phobert_final_kaggle.py --splits-dir … --segmented-dir …` → `preds/phobert_s{42,43,44}/val.csv`, trọng số `checkpoints/phobert_s<seed>/model/` (khoảng 0,5 GB, không commit), và dự đoán in-sample `preds/phobert/train_insample.csv` (`B27_phobert_train_insample.md`).
4. So PhoBERT với B8 (RQ1): `python -m src.eval.phobert_rq1 --logs-dir <thư mục log 5 fold>` → `B19_phobert_rq1.md`, `B19_phobert_confusion.png`.

Chạy thử: không chạy (cần GPU). Bước gộp `phobert_cv` cũng cần thư mục dự đoán từng fold `preds/<id>_f<k>/` từ Kaggle, không commit.

## 5. So sánh, hiệu chỉnh, phân tích lỗi (Báo cáo tiến độ 2)

Chỉ đọc `preds/` và nhãn train/val; không huấn luyện, không đọc test.

| Bảng | Lệnh | Chạy thử |
|---|---|---|
| CV accuracy | `python -m src.eval.cv_accuracy` | **khớp** |
| B18, H12 (val) | `python -m src.eval.compare --models svm b8_lr phobert phobert_ens --base svm` | **khớp** (thứ tự `--models` quyết định thứ tự dòng) |
| B24 | `python -m src.eval.compare --formats --models b8_lr phobert svm` | **khớp** |
| P1 chọn ngưỡng (trên OOF) | `python -m src.eval.calibration select --models b8_lr phobert svm` | **khớp**, kể cả `p1_thresholds.yaml`; phải truyền đủ các mô hình đã đăng ký |
| P1 đánh giá trên val | `python -m src.eval.calibration evaluate --models …` | từ chối chạy lại đúng thiết kế (mỗi mô hình chỉ đánh giá val một lần; cần bản clone có `.git` để kiểm commit) |
| B22b | `python -m src.eval.error_missing` | **khớp** |
| B23 | `python -m src.eval.label_quality run --models b8_lr` | cần `data/interim/near_pairs.csv` (từ `src.data.dedup`, cần `data/raw/`) |
| B22 | `python -m src.eval.error_analysis counts` (sau B23) | cần file cờ của B23 trong `data/interim/`; phần đọc tay (`sample`, `score`) không tái lập bằng máy |

## 6. Đóng băng và mở test (G4, đã chạy một lần ngày 11/12/2026)

Ba mô hình đóng băng trong `reports/progress2/freeze_manifest.yaml` (`b8_lr`, `svm`, `phobert` seed 42), mỗi mô hình kèm SHA-256 trọng số. **G4 đã mở test đúng một lần ngày 11/12/2026** (`reports/progress2/test_lock.yaml`: 1.988 tin, ba dạng `structured`, `page`, `post`, ba mô hình trên; `preds/{b8_lr,svm,phobert}/test*.csv` đã commit).

```bash
python -m src.models.frozen                     # fit lại LR, SVM; kiểm xác suất val trùng preds/ đã commit
python -m src.eval.lock --check                 # kiểm manifest, hash, registry; không đọc test
# Lệnh gốc đã chạy một lần ở G4 (mọi lần chạy sau đều bị từ chối vì đã có test_lock.yaml):
python -m src.eval.lock --nguoi … --ma G4 --gia-thuyet …
```

Sau G4, các bảng trên test đọc lại `preds/*/test*.csv` đã lưu (không chạy dự đoán lại và không mở lại khóa):

| Bảng / hình sau G4 | Lệnh | Đầu ra | Chạy thử |
|---|---|---|---|
| B18-test, H12-test (3 dạng đầu vào trên test) | `python -m src.eval.test_report` | `B18_compare_test.md`, `H12_confusion_test.png` (`G4_macro_precision_recall.md` tính từ `B18_compare_test.md`) | `B18_compare_test.md` **khớp** |
| P1 ngưỡng rà soát trên test | `python -m src.eval.calibration evaluate-test` | `P1_test.md` (chỉ chạy một lần sau G4) | từ chối chạy lại đúng thiết kế (`P1_test.md` đã tồn tại) |

`lock` từ chối mọi lần chạy lại khi đã có `test_lock.yaml` hoặc dòng `che_do=test` (lượt chạy thử 30/12: `lock --check` từ chối đúng thiết kế vì `test_lock.yaml` đã tồn tại). Hash của file `.joblib` phụ thuộc máy (cùng xác suất, khác byte), nên nếu chưa mở test thì `lock --check` trên file `.joblib` fit lại ở máy khác cũng từ chối đúng thiết kế. Trọng số gốc không nằm trong repo hay ZIP: xem mục "Mô hình đã lưu" bên dưới.

## 7. OCR (RQ3)

Ảnh tin tuyển dụng không có trong repo hay ZIP (ảnh thật có thông tin cá nhân; ảnh dựng lấy chữ từ tập test). Các bảng B7, B16, H13, B21 chỉ tái lập được khi có thư mục ảnh của nhóm; lệnh đọc ảnh và cấu hình máy đo ở [docs/ocr_notes.md](ocr_notes.md) và [docs/ocr_real_300_evaluation.md](ocr_real_300_evaluation.md).

- Dự đoán trên văn bản tự do (ảnh thật hoặc ảnh dựng tập test, qua `prepare_free_texts()`, không dùng `build_text()`):
  ```bash
  python -m src.ocr.rq3_predict --help          # hỗ trợ b8_lr, svm, phobert, phobert_ens, hybrid; cờ --synthetic-dataset cho ảnh dựng
  ```
- Tính ΔMacro F1 ghép cặp trên ảnh dựng sau G4 (đọc `reference.csv`, `clean.csv`, `noisy.csv` từ `rq3_predict --synthetic-dataset`, ghép trang theo tin nguồn):
  ```bash
  python -m src.ocr.rq3_synthetic --dataset <thư mục ảnh dựng> --preds-dir <thư mục dự đoán> --out reports/progress2/figures/B21_synthetic_delta.md
  ```

Chạy thử (30/12): `rq3_predict --help` chạy được; `rq3_synthetic` không chạy trên bản sạch vì thiếu thư mục ảnh dựng và file dự đoán OCR từ tập ảnh (không commit).

## 8. Chọn mô hình cho app (A2), xuất trọng số và kiểm thử app

Bản cuối của ứng dụng phục vụ **`b8_lr`** xuất từ file đã đóng băng ở G4 (#220), không huấn luyện lại. Theo luật chọn ở A2 (#217), mô hình được chọn bằng 5-fold CV là `b8_lr_mix` (cùng cấu hình B8, huấn luyện trên train trộn ba dạng `structured`, `page`, `post`), nhưng bản trộn chưa có ngưỡng OCR riêng khi tới hạn triển khai nên không được đưa lên ứng dụng (chi tiết ở mục 8.1 và 8.2 báo cáo cuối kỳ); các lệnh A2 bên dưới giữ nguyên để tái lập phép chọn mô hình:

```bash
# A2 bước 1: chọn mô hình bằng 5-fold CV trên dạng page/post (không đọc val/test)
python -m src.models.app_select cv              # → reports/progress2/figures/A2_app_model_cv.md, preds/b8_lr_mix/oof*.csv

# A2 bước 2: đánh giá val một lần và lưu trọng số nguồn (đã chạy; script từ chối chạy lần hai)
python -m src.models.app_select val             # → reports/progress2/figures/A2_val.md, preds/b8_lr_mix/val.csv, checkpoints/b8_lr_mix.joblib

# Xuất trọng số đã đóng băng sang định dạng app (kiểm SHA-256 nguồn khớp KNOWN_SHA256, xác suất trùng trên train)
python -m app.export_model --from-joblib checkpoints/b8_lr.joblib --model-id b8_lr          # bản triển khai cuối (#220)
python -m app.export_model --from-joblib checkpoints/b8_lr_mix.joblib --model-id b8_lr_mix  # bản thử nghiệm A2 (không triển khai)
# Thêm --push <user>/<repo> để đẩy lên kho Hugging Face private (chỉ kho private; KHÔNG chạy lại --push sau ngày 28/12/2026 vì đổi sha256)
```

Chạy thử (30/12): trong bản clone có `.git`, cả `app_select cv` và `app_select val` đều từ chối chạy lại đúng thiết kế (`A2_app_model_cv.md` và `preds/b8_lr_mix/val.csv` đã tồn tại; trên bản `git archive` không có `.git` thì dừng ở bước kiểm dòng `registry.csv` đã commit). `app.export_model --from-joblib checkpoints/b8_lr.joblib --model-id b8_lr` từ chối đúng thiết kế trên file `.joblib` fit lại cục bộ vì SHA-256 khác bản đóng băng G4 (`4d7d868f…`).

Dự đoán hàng loạt ở dòng lệnh và đo tốc độ suy luận: `python -m src.models.predict`, `python -m src.models.predict_bench`. Chạy local, deploy, ca kiểm `qa/app_cases.yaml` và đo độ trễ/RAM (`python -m qa.scripts.app_bench`): xem [app/README.md](../app/README.md).

## 9. Kiểm toàn bộ

```bash
python -m pytest -q                             # test đơn vị (test cần data/ tự bỏ qua khi không có dữ liệu)
python -m qa.scripts.facts --check              # facts.yaml khớp các bảng .md hiện có
python -m qa.scripts.mech_check --reproduce     # pytest + giao thức + registry + riêng tư + tái lập từng byte
```

Chạy thử bản sạch trên `main` (`99e24c5`, ngày 30/12/2026, Windows 11, Python 3.12.16, venv sạch cài đúng `requirements.txt`, `PYTHONUTF8=1`, `MPLBACKEND=Agg`, không `HF_TOKEN`):
- `pytest -q`: **1.132 passed, 13 skipped, 27 failed** (sau khi thêm `pytest.importorskip("fastapi")` ở `tests/test_app_ocr_limits.py` cho venv không cài `requirements-app.txt`). Cả 27 lỗi đều do môi trường Windows/bản `git archive` không có `HF_TOKEN`: 16 test tạo symlink trên Windows, 8 test tải tokenizer `vinai/phobert-base` (repo gated cần `HF_TOKEN`, #240), 2 test `test_calibration_mix.py` khác CRLF/LF khi so byte trên Windows, và 1 test `git check-ignore` trong `test_train_phobert.py` cần thư mục `.git`. Trên Linux Python 3.12 (CI, có `.git`, `HF_TOKEN` và cài đủ `requirements.txt` + `requirements-app.txt`), toàn bộ qua xanh.
- `facts --check`: **khớp** (`facts.yaml is up to date`).
- `mech_check --only reproduce`: cần bản clone có `.git` để tạo worktree tạm (trên bản `git archive` không có `.git` báo `UNVERIFIED`); chạy trên bản clone tại `99e24c5` với cùng venv Python 3.12.16: **PASS 8/8 bảng trong `qa/reproduce.yaml` khớp từng byte** (B11, H8, B5, B13, B12, B10c, B10a, B5 `text_checks`).
- `python scripts/make_zip.py --list --ref 99e24c5`: **554 file** vào ZIP, 1 file bỏ qua, 0 file bị chặn.

## Mô hình đã lưu

Trọng số **không** nằm trong repo hay ZIP nộp bài: theo [docs/data_card.md](data_card.md) (mục "Mô hình đã huấn luyện và app công khai"), trọng số được coi là dẫn xuất của ViReCAX (áp điều 3 không phân phối lại và điều 5 không dựng lại dữ liệu).

**Cách nộp (đã chốt ở #224):** thư mục Google Drive của nhóm chỉ chia sẻ quyền xem riêng cho email của giảng viên (không bật "ai có link cũng xem được"), gồm:

1. `b8_lr.joblib`, `svm.joblib`: đúng hai file trọng số đóng băng có SHA-256 ghi trong `reports/progress2/freeze_manifest.yaml` (fit lại trên máy khác sẽ khác byte/hash).
2. `phobert_s42/model.safetensors` kèm `config.json`: checkpoint PhoBERT seed 42 khớp `freeze_manifest.yaml`.
3. Mô hình của app — **`b8_lr`** (#220): bản xuất cho app `models/b8_lr/model.joblib` kèm `meta.json`, xuất bằng `--from-joblib` từ đúng file đóng băng `b8_lr.joblib` ở mục 1 (`source_sha256` = `4d7d868f63580a2417d5b096cdf0921fa1e17467a6ff54b0c6700b9f3fb21ff9`, khớp `freeze_manifest.yaml`; `sha256` của file xuất = `a8de08dc70ad548271a69f869ac1aa4e9bb02ff67ceacd07d094001db088bab0`, khớp `model_sha256` ở `/health` của cả Azure và Render ngày 28/12/2026).
4. Bản thử nghiệm A2 (không triển khai) — **`b8_lr_mix`**: file nguồn `checkpoints/b8_lr_mix.joblib` (SHA-256 `e27388a865db7110b5498a744d2a7c5afffcd7defaebffa348e3e5d7688e294d`, xem `reports/progress2/figures/A2_val.md`) và bản xuất `models/b8_lr_mix/model.joblib` kèm `meta.json` (lưu để tái lập thí nghiệm A2, không phục vụ trên app).
5. `SHA256SUMS` và README ngắn hướng dẫn nạp: LR/SVM qua `joblib.load`, PhoBERT qua `src.models.frozen`, app qua biến môi trường `MODEL_DIR`.

Trong báo cáo cuối kỳ và trong tài liệu này chỉ ghi SHA-256 và cách xin quyền truy cập, không ghi liên kết công khai tới trọng số.

## Đóng ZIP mã nguồn

```bash
python scripts/make_zip.py --list   # xem trước danh sách file
python scripts/make_zip.py          # dist/ViJobGuard_src_<sha>.zip, in SHA-256
```

ZIP lấy từ `git archive` (chỉ file đã commit), **giữ `preds/`** (chỉ có `recruitment_id` và xác suất, không có văn bản hay nhãn, giúp tái lập các bảng so sánh không cần GPU; thêm `--no-preds` nếu muốn bỏ). Script bỏ `data/`, trọng số, ảnh ngoài `reports/` và `docs/`, notebook; và **dừng hẳn** nếu gặp file `.csv`/`.tsv`/`.json`/`.jsonl` có cột/khóa văn bản hoặc nhãn của ViReCAX, hay chuỗi giống token. Cùng commit cho cùng một file ZIP (cùng SHA-256).
