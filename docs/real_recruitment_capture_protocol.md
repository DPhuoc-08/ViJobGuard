# Quy trình chụp và kiểm tra ảnh tuyển dụng thật

Quy trình này dùng khi thêm hoặc thay ảnh trong bộ `real_001`–`real_030` của
[#43](https://github.com/DPhuoc-08/ViJobGuard/issues/43). Mô tả bộ ảnh hiện hành nằm
ở [real_recruitment_images_collection.md](real_recruitment_images_collection.md).

## 1. Chọn tin và chụp

1. Mở một tin tuyển dụng cụ thể trên nhóm hoặc trang Facebook tuyển dụng công khai,
   trang tuyển dụng, hoặc mục tuyển dụng trên website của công ty. Bài báo hay ảnh
   minh họa viết về việc tuyển dụng không tính là tin tuyển dụng.
2. Chụp màn hình sao cho đọc được nội dung tin và thấy được giao diện của nguồn
   (tên nhóm/trang, ngày đăng nếu có). Không chụp phần bình luận.
3. Giữ nguyên file ảnh chụp: không cắt, không chỉnh sửa, không đổi tên. Tên mặc định
   của công cụ chụp (ví dụ `Screenshot From 2026-11-10 18-45-01.png`) chính là bằng
   chứng về thời điểm chụp.
4. Mỗi tin chụp một ảnh. Nếu một tin phải chụp nhiều khung thì các khung dùng chung
   `source_group_id` để không bị đếm thành nhiều tin độc lập.

## 2. Ghi link ngay khi chụp

- **Website:** ghi URL của trang tin.
- **Facebook:** bấm vào thời gian đăng của bài (hoặc Chia sẻ → Sao chép liên kết) để
  lấy link bài đăng, rồi ghi vào `links.txt` đặt cạnh ảnh, mỗi ảnh một dòng:

  ```text
  real_010 | Screenshot From 2026-11-10 18-45-01.png | https://web.facebook.com/share/p/…
  ```

  Ghi link ngay sau khi chụp từng ảnh. Sau khi chụp xong cả đợt, mở lại từng link và
  so tên nhóm/trang cùng dòng đầu bài đăng với ảnh; dòng nào lệch thì sửa trước khi
  điền `real_meta.csv`.

`links.txt` là một phần của bộ dữ liệu: khi gộp, đổi tên hoặc chuyển thư mục ảnh thì
chuyển cả file này và tạo lại `SHA256SUMS`.

## 3. Ngày đăng và ngày chụp

Ba mốc thời gian được ghi riêng; ảnh không có ngày chụp thực tế là chưa đạt yêu cầu.

| Mốc | Cột trong `real_meta.csv` | Cách ghi |
|---|---|---|
| Thời điểm chụp màn hình | `captured_at`, `capture_date` | Lúc thực sự mở nguồn và chụp, dạng ISO 8601 có múi giờ (`YYYY-MM-DDTHH:MM:SS+07:00`) |
| Ngày trên nguồn (ngày đăng, hạn nộp…) | `source_date_value`, `source_date_kind` | Lấy từ nội dung nhìn thấy trên nguồn; không rõ thì để trống |
| Ngày tải file có sẵn | không dùng | Ngày tải, ngày sửa file và ngày xuất bản không thay được ngày chụp |

Ví dụ: bài đăng ngày 27/10/2026 được chụp ngày 10/11/2026 thì
`source_date_value = 2026-10-27…` và `capture_date = 2026-11-10`. Facebook không
hiện năm với bài đăng trong năm hiện tại và có thể chỉ hiện mốc tương đối ("4 ngày
trước"); khi đó ghi rõ ở `source_date_kind` rằng ngày đăng là suy ra hoặc ước lượng.

## 4. Metadata

Các cột bắt buộc là hằng `REQUIRED` trong `src/ocr/real_dataset.py`:

| Nhóm | Cột | Ghi chú |
|---|---|---|
| Ảnh | `image_id`, `image_path`, `image_sha256` | ID liên tục `real_001`–`real_030`; SHA-256 của file ảnh gốc |
| Nguồn | `source_url`, `source_type`, `source_public` | `source_type` là `public_facebook_recruitment_group`, `public_facebook_recruitment_page` hoặc `recruitment_website`; `source_public` là `yes` |
| Chụp | `captured_at`, `capture_date`, `capture_method`, `capture_evidence_path` | `capture_method` là `browser_screenshot` hoặc `desktop_screenshot`; `capture_evidence_path` trỏ tới record JSON của ảnh |
| Đa dạng | `background`, `font_style` | Nhận xét ngắn về nền và font nhìn thấy trong ảnh |
| Emoji | `has_emoji`, `emoji_evidence` | `yes`/`no`; nếu `yes` thì chép các emoji thấy trong nội dung tin |
| Chữ che giấu | `has_obfuscated_text`, `obfuscation_evidence` | `yes`/`no`; nếu `yes` thì chép đúng đoạn chữ, ví dụ `z.a.l.o` |
| Rà soát | `review_status`, `legacy_pilot_relation` | `visually_checked` sau khi đã xem ảnh và nguồn; quan hệ với 10 ảnh pilot cũ |

Mỗi ảnh có một record `provenance/real_XXX.json` với `status: captured` và các trường
`image_id`, `source_url`, `captured_at`, `capture_method`, `image_sha256` khớp với
dòng tương ứng trong CSV. Các cột bổ sung (tiêu đề nguồn, ngày trên nguồn,
`source_permalink`, ghi chú riêng tư…) có thể thêm sau các cột bắt buộc.

Chỉ tính emoji nằm trong nội dung tin, không tính icon của giao diện. Chữ che giấu
là kiểu mô tả ở [#48](https://github.com/DPhuoc-08/ViJobGuard/issues/48): `z.a.l.o`,
`0 9 1 2…`, `T.U.Y.Ể.N`. Số điện thoại viết theo nhóm (`09xx.xxx.xxx`) và phần bị che
vì quyền riêng tư không tính.

## 5. Kiểm tra

```bash
.venv/bin/python -m src.ocr.real_dataset --dataset data/ocr_pairs/real
.venv/bin/python -m pytest tests/test_real_dataset.py -q
```

Công cụ báo `valid: true` khi đủ 30 ID, URL và loại nguồn hợp lệ, thời điểm chụp có
múi giờ, record chụp khớp CSV, SHA-256 đúng, ảnh đọc được và không trùng nhau, có ít
nhất một ảnh emoji và một ảnh chữ che giấu. Công cụ chỉ kiểm tra những gì đã ghi và
tính toàn vẹn của file; việc tin có thật, link đúng bài và quyền trên Drive phải do
người kiểm tra.

Sau khi sửa bất kỳ file nào trong thư mục, tạo lại và kiểm tra checksum (trên macOS
thay `sha256sum` bằng `shasum -a 256`):

```bash
cd data/ocr_pairs/real
find . -type f ! -name SHA256SUMS | LC_ALL=C sort | while IFS= read -r f; do sha256sum "$f"; done > SHA256SUMS
sha256sum -c SHA256SUMS --quiet && echo OK
```

## 6. Lưu trên Drive nhóm

1. Tải cả thư mục `real/` vào `data/ocr_pairs/` trên Drive nhóm, không nén ZIP. Nếu
   đã có thư mục `real/` cũ thì đổi tên thư mục cũ thành `real_old_YYYYMMDD` trước.
2. Đặt quyền **Restricted**, chỉ 5 thành viên của nhóm; kiểm tra cả quyền của các
   thư mục cha `data/` và `data/ocr_pairs/`.
3. Nhờ một thành viên khác mở ảnh, tải thư mục về và chạy `sha256sum -c SHA256SUMS`
   (macOS: `shasum -a 256 -c SHA256SUMS`) hoặc công cụ ở mục 5.
4. Comment kết quả vào #43 (ai kiểm tra, checksum đạt hay không), rồi mới tick ô
   Drive trên issue. Không dán link chia sẻ công khai, ảnh gốc hay thông tin liên hệ
   vào issue.

## 7. Quyền riêng tư

Ảnh gốc, `real_meta.csv`, `links.txt` và HTML nguồn không đưa vào repo, issue, báo
cáo hay slide. Ảnh dùng trong báo cáo lấy từ `redacted/` (đã che số điện thoại,
email, tên người, ảnh đại diện, địa chỉ cụ thể) và cần một người khác xem lại trước
khi dùng.
