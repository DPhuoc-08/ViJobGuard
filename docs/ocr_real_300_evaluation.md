# B7 và H13 trên 300 ảnh thật (#47)

Bộ gộp D3 đã được tải lên Google Drive nhóm và kiểm định tải ngược trong #46, #119 và PR #167 (`c5f3c8d`). Hai dòng đăng ký trước `B7-300` và `H13` trong `reports/progress2/registry.csv` được giữ nguyên lịch sử commit (`763f7fe`, `33efd46`), không squash hay ghi đè sau khi chạy.

Lượt đánh giá CER300 (`20261123T134033_006383Z`) đã hoàn tất ngày 23/11/2026 sau commit đăng ký `33efd46`, tạo đủ đầu ra BC2 trong `reports/progress2/figures/` (`B7_cer.md`, `H13_confidence_cer.md`, `H13_confidence_cer.png`) và điền cột `phan_tich` trong `reports/progress2/registry.csv`.

## Khóa đầu vào trước khi chấm

Tải đủ 300 ảnh gốc từ Drive vào `data/ocr_pairs/real/originals/`, giải nén `real_300_merged_20261122.zip` vào `data/ocr_pairs/real_300_merged_20261122/`. Xác minh checksum văn bản và lập inventory cho đúng 300 cặp ảnh gốc và văn bản đã duyệt:

```bash
(cd data/ocr_pairs/real_300_merged_20261122 && sha256sum --check TRANSCRIPTS_SHA256SUMS)
```

```bash
python -m src.ocr.reference_preflight data/ocr_pairs/real/originals \
  data/ocr_pairs/real_300_merged_20261122/originals --expected 300 \
  --out data/ocr_pairs/b7_real_300_input_inventory.json
```

Lệnh dừng khi thiếu ảnh, trùng ID ảnh, thiếu tham chiếu, tham chiếu rỗng, có BOM hoặc chưa NFC. Lưu ý: `reference_preflight`, `reference_review` và `reference_merge` từ chối symlink ở thư mục/tệp đầu vào, nên cần truyền đường dẫn thư mục vật lý gốc (không dùng bản liên kết symlink). Toàn bộ 300 cặp trong `b7_real_300_input_inventory.json` đối chiếu khớp 300/300 `image_sha256` và `reference_sha256` với `REFERENCE_PROVENANCE.json` (`5bd12db8...`). Không tự coi nháp OCR đã sửa tự động là bản đã rà ảnh.

## Kiểm và gộp 3 gói bàn giao theo quyết định D3 (#46, #118, #119)

Theo quyết định D3, 270 bản chép mới được chia thành 3 gói bàn giao (`Dat`: `real_031`–`real_120`, `Khang`: `real_121`–`real_210`, `Phuc`: `real_211`–`real_300`), mỗi gói gồm `review_<ten>.csv` và các file `real_XXX.txt` (trong `.zip` hoặc thư mục đã giải nén).

Kiểm riêng từng gói bàn giao khi nhận:

```bash
python -m src.ocr.reference_merge \
  --verify-part Dat=data/ocr_pairs/handoffs/reviewed_dat_20261122.zip \
  --images data/ocr_pairs/real/originals \
  --candidates-zip data/ocr_pairs/review_candidates_20261115.zip \
  --report-out data/ocr_pairs/handoffs/verify_dat.json
```

Sau khi cả 3 gói đều hợp lệ, gộp cùng 30 bản gốc (`real_001`–`real_030`, sao nguyên byte) vào thư mục tham chiếu mới:

```bash
python -m src.ocr.reference_merge --merge \
  --base-refs data/ocr_pairs/real_v1/originals \
  --images data/ocr_pairs/real/originals \
  --part Dat=data/ocr_pairs/handoffs/reviewed_dat_20261122.zip \
  --part Khang=data/ocr_pairs/handoffs/reviewed_khang_20261121.zip \
  --part Phuc=data/ocr_pairs/handoffs/reviewed_phuc_20261122.zip \
  --candidates-zip data/ocr_pairs/review_candidates_20261115.zip \
  --out data/ocr_pairs/real_300_merged_20261122
```

Lệnh gộp kiểm tra cột CSV, khoảng ID từng người, dấu thời gian ISO-8601 có múi giờ, UTF-8 NFC không BOM và SHA-256 khớp cả văn bản lẫn ảnh gốc trước khi ghi `originals/`, `TRANSCRIPTS_SHA256SUMS` và `REFERENCE_PROVENANCE.json` (chỉ lưu hash và số đếm, không lưu nội dung văn bản).

## Lượt đánh giá cuối và tái lập

1. Dùng đủ 300 tham chiếu đã duyệt từ `real_300_merged_20261122`; giữ nguyên lượt B7 30 ảnh và `reports/progress1/figures/B7_cer.md` của BC1.
2. Giữ nguyên lịch sử đăng ký `B7-300` và `H13` (`763f7fe`, `33efd46`). Cố định `PP-OCRv5_mobile_det + VietOCR vgg_transformer`, CPU; không chọn cấu hình bằng CER test.
3. Lượt ảnh dựng giữ nguyên `20261112T073342_094944Z`. Lượt 300 ảnh thật mới (`20261123T134033_006383Z`) chạy trên 300 ảnh gốc với văn bản chuẩn từ `real_300_merged_20261122/originals`:

   ```bash
   python -m src.ocr.run_ocr --dataset data/ocr_pairs/real/originals --image-type real \
     --references data/ocr_pairs/real_300_merged_20261122/originals \
     --output data/ocr_pairs/b7_runs --torch-threads 6 --paddle-threads 6 --batch-size 8
   ```
4. Tạo `reports/progress2/figures/B7_cer.md` từ hai lượt chạy, đối chiếu `REFERENCE_PROVENANCE.json` và trích commit đăng ký `33efd46` (có thể tải `b7_runs/` cùng dữ liệu về một thư mục khác và truyền `--data-root` để kiểm tra giống hệt từng byte):

   ```bash
   python -m src.ocr.cer_table data/ocr_pairs/b7_runs/20261112T073342_094944Z \
     data/ocr_pairs/b7_runs/20261123T134033_006383Z \
     --reference-provenance data/ocr_pairs/real_300_merged_20261122/REFERENCE_PROVENANCE.json \
     --registration-commit 33efd46 --notes-profile bc2 \
     --data-root data/ocr_pairs --figures-dir reports/progress2/figures
   ```

5. Tạo `reports/progress2/figures/H13_confidence_cer.md`, `H13_confidence_cer.png` và `h13_points.csv` (dùng cho B21/RQ3, lưu ngoài Git):

   ```bash
   python -m src.ocr.confidence_cer data/ocr_pairs/b7_runs/20261112T073342_094944Z \
     data/ocr_pairs/b7_runs/20261123T134033_006383Z \
     --reference-provenance data/ocr_pairs/real_300_merged_20261122/REFERENCE_PROVENANCE.json \
     --registration-commit 33efd46 \
     --data-root data/ocr_pairs --figures-dir reports/progress2/figures \
     --points-out data/ocr_pairs/b7_runs/20261123T134033_006383Z/h13_points.csv
   ```

   H13 đối chiếu SHA-256 của ảnh và văn bản đã dùng để chấm từng ảnh thật với
   `REFERENCE_PROVENANCE.json`, xác minh các tệp hiện tại và kiểm tra số ký tự sau chuẩn hóa.
   Độ tin cậy của ảnh là trung bình điểm các dòng; ảnh không có dòng nào có điểm
   được đếm riêng, không gán điểm. Spearman và KTC 95% lấy mẫu lại theo tin nguồn. H13 chỉ mô tả, không dùng để
   chọn ngưỡng rà soát của RQ3 (#129).

## Lưu trữ đầu ra và kiểm chứng Drive (23/11/2026)

- **Thư mục Drive:** [`images_data/data/ocr_pairs/b7_runs/20261123T134033_006383Z/`](https://drive.google.com/drive/folders/129jV6TAvspSi7GaEO672MNGvHJgdckJw) (giữ nguyên hai lượt cũ `20261112T073342_094944Z` và `20261112T075136_991862Z`).
- **Tệp đã tải lên & SHA-256 kiểm định:**
  - [`ocr_outputs.csv`](https://drive.google.com/file/d/1mZ_oo8LZLDrbyn8kp3wJF6FfjvaOxqNe/view): `71a39701f17ae55315306d2d3519323eb48a667f2a7830ebd07d6d0519dd3b37`
  - [`predictions.json`](https://drive.google.com/file/d/1ECDZ7CT46odUQ5YvPNmq7kKTHRnGd19V/view): `7d63ee24d9d1c23dde374cf4584638ae5a601d25ac69b748b829b078cfa69fef`
  - [`run_status.json`](https://drive.google.com/file/d/16-NpxexjN-zNKOTgCSS24q0nP9zY78hK/view): `4e734741a78c3b17ea47a66a763d37d8ffc01c54c95ed4b964a2f99724d6f12f`
  - [`h13_points.csv`](https://drive.google.com/file/d/11-B18lN96ukMkEL2vRn0gTM91Zr_8kw4/view): `b841862ffe4f179cfa0af3f42fc6c399ca95914e7be225321410af11b53ca790`
  - [`b7_real_300_input_inventory.json`](https://drive.google.com/file/d/1FMn4WflwJxxb0LAqXi9SeavvATY4MNtz/view): `679d4fda20e95f9a2974253779997d86f77e1c3315e94c7e80758389dae20fb2`
  - [`SHA256SUMS`](https://drive.google.com/file/d/1omCf3LrFfK3JGvIkjjC2x4tPCc7T3zQ4/view): `0f0de1102b0018d2ada70c0c404c1f755a9c96774daf322fdb0966ab0b68d2d9`

Việc gán nhãn phân loại của #51 không thay thế tham chiếu ký tự của #46.

## ΔMacro F1 trên ảnh dựng sau G4

Dùng manifest và file đánh dấu từ G4 (#136), cùng thư mục `synthetic_test_v2`
và lượt OCR `20261112T073342_094944Z`. Mỗi tin có một đầu vào cho từng nhánh sau khi
ghép trang theo thứ tự. Ba nhánh dùng cùng trọng số, cấu hình và chuẩn hóa văn bản tự do.

G4 chỉ gồm `b8_lr`, `svm`, `phobert` seed 42 theo quyết định D19 ở #125.
Hybrid chuyển sang cuối kỳ; ensemble không thuộc danh sách G4. Trước khi chạy,
cần Phước duyệt điều kiện định lượng `B21-synth` ở #210 và Hiệp bàn giao
`test_lock.yaml` của #136 khớp `freeze_manifest.yaml`; không tự tạo marker.
Mỗi cặp mô hình–loại ảnh xác nhận dự đoán giảm khi ΔMacro F1 < 0 và cận trên
KTC 95% < 0; KTC chứa 0 thì chưa có bằng chứng khác biệt. So sánh mức giảm
giữa ảnh nhiễu và ảnh sạch chỉ là so sánh điểm theo đăng ký.

Dùng đúng tệp checkpoint có SHA-256 trong manifest G4, không fit lại để thay
checkpoint hoặc sửa hash cho khớp file khác. Backend `joblib` lấy các bước văn bản
đã fit từ pipeline DataFrame của G4 trong bộ nhớ, không đổi tệp trọng số.
PhoBERT bật tách từ theo cấu hình đã chốt. Chạy từ thư mục gốc repo:

```bash
for model in b8_lr svm; do
  python -m src.ocr.rq3_predict \
    --synthetic-dataset data/ocr_pairs/synthetic_test_v2 \
    --ocr-csv data/ocr_pairs/b7_runs/20261112T073342_094944Z/ocr_outputs.csv \
    --out-dir data/ocr_pairs/rq3_synthetic_preds \
    --model-id "$model" --backend joblib --model-path "checkpoints/$model.joblib" || exit 1
done

python -m src.ocr.rq3_predict \
  --synthetic-dataset data/ocr_pairs/synthetic_test_v2 \
  --ocr-csv data/ocr_pairs/b7_runs/20261112T073342_094944Z/ocr_outputs.csv \
  --out-dir data/ocr_pairs/rq3_synthetic_preds \
  --model-id phobert --backend hf-seqcls --model-path checkpoints/phobert_s42/model --segment

python -m src.ocr.rq3_synthetic \
  --dataset data/ocr_pairs/synthetic_test_v2 \
  --preds-dir data/ocr_pairs/rq3_synthetic_preds \
  --out reports/progress2/figures/B21_synthetic_delta.md
python -m qa.scripts.facts
```

Lệnh tính điểm lấy nhãn qua `lock.read_test_labels()` sau G4. Xác suất
`test.csv` từ G4 đo đầu vào có cấu trúc. Mốc của phép đo OCR là văn bản gốc
hiển thị trên chính các ảnh dựng, được chạy qua cùng pipeline với văn bản OCR.
Chỉ đưa bảng tổng hợp vào báo cáo. Dự đoán theo từng tin lưu ngoài Git.
