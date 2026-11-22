# B7 trên 300 ảnh thật (#47)

Bộ gộp D3 đã được kiểm định cục bộ và hồ sơ bàn giao ở #46, #119 và
PR #167. Phước cần xác nhận bộ tham chiếu trước lượt CER300. Kết quả B7/H13
cho bộ này vẫn đang chờ. Giả thuyết cho lượt mới được ghi ở hai dòng
`B7-300` và `H13` trong `reports/progress2/registry.csv`.

## Khóa đầu vào trước khi chấm

Tải đủ 300 ảnh gốc từ Drive vào `data/ocr_pairs/real/originals/`. Sau khi bộ gộp D3
được duyệt ở #46, giữ nguyên thư mục `data/ocr_pairs/real_300_merged/` cùng
`REFERENCE_PROVENANCE.json` và `TRANSCRIPTS_SHA256SUMS`. Xác minh checksum văn bản
và lập inventory cho đúng cặp ảnh gốc và văn bản đã duyệt:

```bash
(cd data/ocr_pairs/real_300_merged && sha256sum --check TRANSCRIPTS_SHA256SUMS)
```

```bash
python -m src.ocr.reference_preflight data/ocr_pairs/real/originals \
  data/ocr_pairs/real_300_merged/originals --expected 300 \
  --out data/ocr_pairs/b7_real_300_input_inventory.json
```

Lệnh dừng khi thiếu ảnh, trùng ID ảnh, thiếu tham chiếu, tham chiếu rỗng, có BOM hoặc chưa NFC. Lưu ý: `reference_preflight`, `reference_review` và `reference_merge` từ chối symlink ở thư mục/tệp đầu vào, nên cần truyền đường dẫn thư mục vật lý gốc (không dùng bản liên kết symlink). Đối chiếu SHA-256 của từng ảnh và văn bản trong inventory với mục `inventory` của `REFERENCE_PROVENANCE.json` và lưu cả hai trên Drive cùng đầu ra. Không tự coi nháp OCR đã sửa tự động là bản đã rà ảnh.

## Kiểm và gộp 3 gói bàn giao theo quyết định D3 (#46, #118, #119)

Theo quyết định D3, 270 bản chép mới được chia thành 3 gói bàn giao (`Dat`: `real_031`–`real_120`, `Khang`: `real_121`–`real_210`, `Phuc`: `real_211`–`real_300`), mỗi gói gồm `review_<ten>.csv` và các file `real_XXX.txt` (trong `.zip` hoặc thư mục đã giải nén).

Kiểm riêng từng gói bàn giao khi nhận:

```bash
python -m src.ocr.reference_merge \
  --verify-part Dat=data/ocr_pairs/handoffs/reviewed_dat.zip \
  --images data/ocr_pairs/real/originals \
  --candidates-zip data/ocr_pairs/review_candidates_20261115.zip \
  --report-out data/ocr_pairs/handoffs/verify_dat.json
```

Sau khi cả 3 gói đều hợp lệ, gộp cùng 30 bản gốc (`real_001`–`real_030`, sao nguyên byte) vào thư mục tham chiếu mới:

```bash
python -m src.ocr.reference_merge --merge \
  --base-refs data/ocr_pairs/real_v1/originals \
  --images data/ocr_pairs/real/originals \
  --part Dat=data/ocr_pairs/handoffs/reviewed_dat.zip \
  --part Khang=data/ocr_pairs/handoffs/reviewed_khang.zip \
  --part Phuc=data/ocr_pairs/handoffs/reviewed_phuc.zip \
  --candidates-zip data/ocr_pairs/review_candidates_20261115.zip \
  --out data/ocr_pairs/real_300_merged
```

Lệnh gộp kiểm tra cột CSV, khoảng ID từng người, dấu thời gian ISO-8601 có múi giờ, UTF-8 NFC không BOM và SHA-256 khớp cả văn bản lẫn ảnh gốc trước khi ghi `originals/`, `TRANSCRIPTS_SHA256SUMS` và `REFERENCE_PROVENANCE.json` (chỉ lưu hash và số đếm, không lưu nội dung văn bản).

## Lượt đánh giá cuối

1. Đủ 300 tham chiếu đã duyệt ở #46; giữ bản 30 ảnh và lượt B7 cũ.
2. Kiểm tra hai dòng `B7-300` và `H13` đã được commit trước khi chạy. Cố định PP-OCRv5_mobile_det + VietOCR vgg_transformer; không chọn cấu hình bằng CER test.
3. Chạy OCR trên đúng 300 ảnh với văn bản tham chiếu từ bộ gộp đã duyệt. Dùng lại lượt ảnh dựng `20261112T073342_094944Z`.

   ```bash
   python -m src.ocr.run_ocr --dataset data/ocr_pairs/real/originals --image-type real \
     --references data/ocr_pairs/real_300_merged/originals --output data/ocr_pairs/b7_runs
   ```
4. Tạo B7 với lượt ảnh thật mới (đặt `REAL_RUN_ID` bằng ID lượt ở bước 3), đối chiếu với `REFERENCE_PROVENANCE.json` và kiểm tra tái lập bằng `--data-root` ở đường dẫn khác:

   ```bash
   python -m src.ocr.cer_table data/ocr_pairs/b7_runs/20261112T073342_094944Z \
     "data/ocr_pairs/b7_runs/${REAL_RUN_ID}" \
     --reference-provenance data/ocr_pairs/real_300_merged/REFERENCE_PROVENANCE.json \
     --figures-dir reports/progress2/figures
   ```

5. Tạo H13 từ đúng hai lượt đã dùng cho B7:

   ```bash
   python -m src.ocr.confidence_cer data/ocr_pairs/b7_runs/20261112T073342_094944Z \
     "data/ocr_pairs/b7_runs/${REAL_RUN_ID}" \
     --reference-provenance data/ocr_pairs/real_300_merged/REFERENCE_PROVENANCE.json \
     --figures-dir reports/progress2/figures \
     --points-out "data/ocr_pairs/b7_runs/${REAL_RUN_ID}/h13_points.csv"
   ```

   H13 đối chiếu SHA-256 của ảnh và văn bản đã dùng để chấm từng ảnh thật với
   `REFERENCE_PROVENANCE.json`, xác minh các tệp hiện tại và kiểm tra số ký tự sau chuẩn hóa.
   Nếu lượt ảnh thật thiếu cột SHA-256, chạy lại bước 3. H13 ghi `H13_confidence_cer.md`, `H13_confidence_cer.png` vào
   `reports/progress2/figures/`. Độ tin cậy của ảnh là trung bình điểm các dòng; ảnh không có dòng nào có điểm
   được đếm riêng, không gán điểm. Spearman và KTC 95% lấy mẫu lại theo tin nguồn. H13 chỉ mô tả, không dùng để
   chọn ngưỡng rà soát của RQ3 (#129).
6. Rà ví dụ lỗi đã che thông tin cá nhân, tải đầu ra và inventory lên Drive, tải ngược kiểm tra checksum.
   Giữ `h13_points.csv` cùng lượt chạy riêng để dùng cho B21. Giữ nguyên B7 của BC1.

PR này chuẩn bị kiểm tra tính đầy đủ và công cụ H13, chưa đóng #47. Việc gán nhãn phân loại của #51 không thay thế tham chiếu ký tự của #46.
