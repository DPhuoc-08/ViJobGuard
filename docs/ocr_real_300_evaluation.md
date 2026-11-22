# B7 trên 300 ảnh thật (#47)

Chưa có B7 mới. Đã có bản chép ứng viên cho cả 300 ảnh: 30 bản cũ giữ nguyên và toàn bộ 270 bản mới đã được AI hỗ trợ đối chiếu. Lượt rà bổ sung ngày 15/11 kiểm tra định dạng/hash của 270 bản và đối chiếu lại 16 ảnh, sửa 8 bản; các vùng không đọc chắc vẫn giữ `[?]`.

Theo review #46 ngày 15/11, người phụ trách phải rà cả 270 bản mới (kể cả 031–120 đã bàn giao) trước khi tính là hoàn tất. Không dùng bản nháp hay xác nhận của AI thay cho lượt rà này. Bộ ứng viên và mọi nội dung riêng nằm ngoài Git.

Trang rà và checksum ứng viên đã đồng bộ; chưa có `review_dat.json` do Đạt xuất, chưa có xác nhận rà người hoặc phê duyệt bộ tham chiếu mới. Kiểm tra preflight trên bộ ứng viên chỉ xác nhận đủ cặp và định dạng, không thay cho các xác nhận này.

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

## Nhập kết quả người rà

Trang rà riêng hiển thị ảnh và bản chép, xuất `review_dat.json`. Người rà cần kiểm từng bản trước khi đánh dấu duyệt. Khi chữ hoặc ảnh nguồn thay đổi, phải duyệt lại; việc chỉ có một file JSON không tự chứng minh danh tính hay việc rà độc lập.

Giữ nguyên bộ ứng viên mà trang đã hiển thị. Sau khi người phụ trách xuất đủ 270 mục đã duyệt, nhập vào **thư mục mới**:

```bash
python -m src.ocr.reference_review review_dat.json \
  --images data/ocr_pairs/real/originals \
  --candidates data/ocr_pairs/review_candidates_20261115/originals \
  --reviewer Dat --out data/ocr_pairs/real_references_reviewed
```

Lệnh kiểm đủ ID, dấu duyệt, thời điểm rà, SHA-256 của ảnh và bản chép ứng viên; từ chối bản rỗng, BOM hoặc chưa NFC. Chỉ sau khi toàn bộ kiểm tra qua mới ghi bản tham chiếu mới, manifest và provenance. 30 bản cũ được sao nguyên byte, không ghi thành lượt duyệt mới. Không ghi đè thư mục có sẵn hay dữ liệu đầu vào. Quyền tác giả người rà là khai báo của người chạy, không phải điều công cụ tự xác minh.

Bàn giao `real_references_reviewed/originals/` để reviewer duyệt #46 và cập nhật
`TRANSCRIPTS.md` cùng manifest tổng trên Drive. Lượt đánh giá D3 dùng bộ gộp đã duyệt
ở bước dưới.

### Kiểm và gộp 3 gói bàn giao theo quyết định D3 (#46, #118, #119)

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
2. Ghi giả thuyết B7 trên 300 ảnh vào registry trước khi chạy. Cố định PP-OCRv5_mobile_det + VietOCR vgg_transformer; không chọn cấu hình bằng CER test.
3. Chạy OCR trên đúng 300 ảnh với văn bản tham chiếu từ bộ gộp đã duyệt. Dùng lại lượt ảnh dựng `20261112T073342_094944Z`.

   ```bash
   python -m src.ocr.run_ocr --dataset data/ocr_pairs/real/originals --image-type real \
     --references data/ocr_pairs/real_300_merged/originals --output data/ocr_pairs/b7_runs
   ```
4. Tạo B7 với lượt ảnh thật mới (đặt `REAL_RUN_ID` bằng ID lượt ở bước 3), đối chiếu với `REFERENCE_PROVENANCE.json` và kiểm tra tái lập bằng `--data-root` ở đường dẫn khác:

   ```bash
   python -m src.ocr.cer_table data/ocr_pairs/b7_runs/20261112T073342_094944Z \
     "data/ocr_pairs/b7_runs/${REAL_RUN_ID}" \
     --reference-provenance data/ocr_pairs/real_300_merged/REFERENCE_PROVENANCE.json
   ```

5. Tạo H13 từ đúng hai lượt đã dùng cho B7:

   ```bash
   python -m src.ocr.confidence_cer data/ocr_pairs/b7_runs/20261112T073342_094944Z \
     "data/ocr_pairs/b7_runs/${REAL_RUN_ID}" \
     --reference-provenance data/ocr_pairs/real_300_merged/REFERENCE_PROVENANCE.json
   ```

   H13 đối chiếu SHA-256 của ảnh và văn bản đã dùng để chấm từng ảnh thật với
   `REFERENCE_PROVENANCE.json`, xác minh các tệp hiện tại và kiểm tra số ký tự sau chuẩn hóa.
   Nếu lượt ảnh thật thiếu cột SHA-256, chạy lại bước 3. H13 ghi `H13_confidence_cer.md`, `H13_confidence_cer.png` vào
   `reports/progress2/figures/`. Độ tin cậy của ảnh là trung bình điểm các dòng; ảnh không có dòng nào có điểm
   được đếm riêng, không gán điểm. Spearman và KTC 95% lấy mẫu lại theo tin nguồn. H13 chỉ mô tả, không dùng để
   chọn ngưỡng rà soát của RQ3 (#129).
6. Rà ví dụ lỗi đã che thông tin cá nhân, tải đầu ra và inventory lên Drive, tải ngược kiểm tra checksum.

PR này chuẩn bị kiểm tra tính đầy đủ và công cụ H13, chưa đóng #47. Việc gán nhãn phân loại của #51 không thay thế tham chiếu ký tự của #46.
