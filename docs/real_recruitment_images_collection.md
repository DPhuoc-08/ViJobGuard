# Bộ 30 ảnh chụp tin tuyển dụng thật (#43)

Tài liệu mô tả bộ ảnh thật dùng để tính CER trên ảnh thật, theo yêu cầu của
[#43](https://github.com/DPhuoc-08/ViJobGuard/issues/43) và
[review PR #79](https://github.com/DPhuoc-08/ViJobGuard/issues/43#issuecomment-6759433993).
Ảnh gốc và `real_meta.csv` **không nằm trong repo**; repo chỉ chứa tài liệu, công cụ
kiểm tra và test.

## Tóm tắt

- Bộ hiện hành là **v2**: 30 ảnh `real_001`–`real_030`, đều là **ảnh chụp màn hình
  mới** chụp ngày **10/11/2026** (+07:00):
  - 23 ảnh từ **trang tuyển dụng** (11 website), chụp bằng trình duyệt;
  - 7 ảnh từ **Facebook** (5 nhóm tuyển dụng, 2 trang tuyển dụng), chụp màn hình
    trên máy tính ở chế độ tối.
- Mỗi ảnh có URL tin, thời điểm chụp có múi giờ, phương thức chụp, SHA-256 và một
  record JSON (`provenance/real_XXX.json`). Ảnh từ website có thêm bản HTML của trang
  lúc chụp.
- Ngày đăng / hạn nộp của tin được ghi **riêng** với ngày chụp
  (`source_date_value`, `source_date_kind`).
- **Không ảnh nào thuộc bộ pilot 10 ảnh Facebook cũ** (xem mục Pilot cũ).
- Kiểm tra tự động: `valid: true`, 30/30 dòng, không lỗi.

## Đối chiếu yêu cầu

| # | Yêu cầu | Trạng thái | Bằng chứng / việc còn lại |
|---|---|---|---|
| 1 | ~30 ảnh chụp tin tuyển dụng thật, từ nhóm Facebook tuyển dụng hoặc trang tuyển dụng | Đạt | 23 trang tuyển dụng + 7 Facebook; 30/30 là ảnh chụp màn hình, không có bài báo, trang trường hay ảnh tải lại |
| 2 | Đa dạng nền, font; có emoji; có chữ bị che giấu | Đạt | Nền sáng và nền tối (8 ảnh), 10 ảnh có emoji, 2 ảnh có chữ che giấu. Xem các bảng bên dưới |
| 3 | Lưu `data/ocr_pairs/real/` trên Drive, chỉ 5 thành viên truy cập | **Chưa** | Chưa tải lên; cần kiểm tra quyền trực tiếp trên Drive |
| 4 | Nguồn và ngày chụp từng ảnh trong `real_meta.csv` | Đạt | 30/30 có `source_url`, `captured_at`, `capture_date = 2026-11-10` |
| 5 | Đánh số 1–30 | Đạt | ID liên tục `real_001`–`real_030` |
| 6 | Quan hệ với 10 ảnh pilot | Đạt | `pilot_relation.json`: cả 30 là ảnh chụp mới |
| 7 | Tài liệu cho nhóm; code chạy được trên máy khác, đã merge | **Chưa merge** | Công cụ `src/ocr/real_dataset.py`, test `tests/test_real_dataset.py` |

## Ảnh đáp ứng từng tiêu chí

| Tiêu chí | ID | Nội dung nhìn thấy trong ảnh |
|---|---|---|
| Emoji | `real_003` | 📍 trước tiêu đề "THÔNG TIN CHI TIẾT VỊ TRÍ TUYỂN DỤNG" |
| Emoji | `real_010` | 🎊 🧧 ✨ 💰 🌸 📩 📌 ☎️ 🔗 đầu các mục |
| Emoji | `real_011` | 🌿 trong tiêu đề; 📍 ☎️ |
| Emoji | `real_012` | 📢 ⏰ 💰 ✅ ‼️ ☎️ |
| Emoji | `real_013` | 🔥 trong tiêu đề; ✨ 💰 🎁 ✅ ☎️ |
| Emoji | `real_017` | ⏰ ở dòng cuối |
| Emoji | `real_018` | 📍 ⏰ trong bài; poster kèm biểu tượng |
| Emoji | `real_021` | 🔥 trong tiêu đề tin |
| Emoji | `real_022` | 📣 🛒 📈 📦 ⏰ 💰 trong mô tả |
| Emoji | `real_023` | 🚛 📌 💰 🏠 ✅ 📍 đầu các dòng |
| Chữ che giấu (chèn dấu chấm giữa ký tự) | `real_002` | `z.a.l.o` |
| Chữ che giấu (chèn dấu chấm giữa ký tự) | `real_026` | `L.ư.ơ.n.g`, `h.ồ.n.g` |
| Nền tối | `real_010`–`real_013`, `real_016`–`real_018` | Facebook chế độ tối |
| Nền tối một phần | `real_028` | Banner ảnh tối phía trên thẻ nội dung trắng |
| Poster màu đậm | `real_005`–`real_008` | Poster nền xanh đậm, chữ trắng/vàng |
| Poster ảnh / poster màu sáng | `real_004`, `real_029`, `real_018` | Poster ảnh sáng; poster vàng–trắng chữ display |
| Font serif | `real_019`, `real_020`, `real_030` | Tiêu đề serif đậm |

Chỉ tính emoji nằm trong nội dung tin, không tính icon giao diện của website hay
Facebook. Che tên / số điện thoại vì quyền riêng tư không được tính là chữ che giấu.
Số điện thoại viết theo nhóm (`0348.590.035`) là cách viết thông thường, không tính
là chữ che giấu.

## Danh sách 30 ảnh

| ID | Nguồn | Ngày trên nguồn (loại) | Nền | Emoji | Chữ che giấu |
|---|---|---|---|---|---|
| real_001 | vn.joboko.com | 19/07/2026 (hạn nộp) | Trắng, xanh xám | | |
| real_002 | danangthanhkhe.aeonmall-vietnam.com | 04/06–31/07/2026 (thời gian tuyển) | Trắng, điểm hồng | | z.a.l.o |
| real_003 | skin365.vn | 09/04/2026 (ngày bài viết) | Trắng, tím, tiêu đề xanh lá | ✓ | |
| real_004 | pantio.vn | 17/03/2026 (datePublished) | Poster ảnh sáng | | |
| real_005 | tthgroup.vn | 11/04/2026 (ngày bài viết) | Poster xanh đậm | | |
| real_006 | tthgroup.vn | 22/06/2026 (ngày bài viết) | Poster xanh đậm | | |
| real_007 | tthgroup.vn | 24/07/2026 (ngày bài viết) | Poster xanh đậm | | |
| real_008 | tthgroup.vn | 24/10/2026 (ngày bài viết) | Poster xanh đậm | | |
| real_009 | aeonmall-haiphong-lechan.com.vn | 14/10, hạn 31/12/2026 | Trắng, bảng | | |
| real_010 | Facebook — trang Thiều Hoa Tuyển Dụng | 27/10 18:33 (ngày đăng) | Tối (Facebook) | ✓ | |
| real_011 | Facebook — nhóm việc làm Hà Nội | 08/10 (ngày đăng) | Tối (Facebook) | ✓ | |
| real_012 | Facebook — nhóm việc làm TPHCM | khoảng 06/11 ("4 ngày trước") | Tối (Facebook) | ✓ | |
| real_013 | Facebook — nhóm việc làm Night Life | 01/11 12:26 (ngày đăng) | Tối (Facebook) | ✓ | |
| real_014 | vn.joboko.com | 25/11/2026 (hạn nộp) | Trắng, xanh xám | | |
| real_015 | aeonmall-hadong.com.vn | 15/08/2026 (ngày hiển thị) | Trắng, bảng | | |
| real_016 | Facebook — nhóm bán hàng TPHCM | 13/10 14:22 (ngày đăng) | Tối (Facebook) | | |
| real_017 | Facebook — trang việc làm Bắc Giang | 26/09 (ngày đăng) | Tối (Facebook) | ✓ | |
| real_018 | Facebook — nhóm việc làm Quận 10 | 29/10 09:11 (ngày đăng) | Tối + poster vàng–trắng | ✓ | |
| real_019 | kimoanhgroup.vn | 20/11/2026 (hạn nộp) | Trắng, xám, điểm cam | | |
| real_020 | kimoanhgroup.vn | 20/11/2026 (hạn nộp) | Trắng, xám, điểm cam | | |
| real_021 | vieclam.net | 10/11/2026 (datePosted) | Trắng, header xanh | ✓ | |
| real_022 | vieclam.net | 10/11/2026 (datePosted) | Trắng, header xanh | ✓ | |
| real_023 | vieclam.net | 11/08/2026 (datePosted) | Trắng, header xanh | ✓ | |
| real_024 | vn.joboko.com | 02/12/2026 (hạn nộp) | Trắng, xanh xám | | |
| real_025 | vieclam.net | 27/10/2026 (datePosted) | Trắng, xanh nhạt | | |
| real_026 | vn.joboko.com | 28/06/2026 (hạn nộp) | Trắng, xanh xám | | L.ư.ơ.n.g; h.ồ.n.g |
| real_027 | tuyendung.vietcombank.com.vn | 15/11; 31/12/2026 (hạn nộp) | Trắng, tiêu đề xanh lá | | |
| real_028 | worklink.vn | 04/11/2026 (ngày đăng) | Banner ảnh tối + thẻ trắng | | |
| real_029 | pantio.vn | 17/03/2026 (datePublished) | Poster ảnh sáng | | |
| real_030 | kimoanhgroup.vn | 20/11/2026 (hạn nộp) | Trắng, xám, điểm cam | | |

Mỗi ảnh là một tin riêng (URL khác nhau), kể cả khi cùng nguồn.

Ngày đăng trên Facebook không ghi năm khi bài đăng trong năm hiện tại, nên các ngày
của `real_010`–`real_018` được hiểu là năm 2026; `real_012` chỉ có ngày tương đối nên
ngày đăng là ước lượng.

## Thay đổi so với v1

Vòng chụp đầu (v1) đạt kiểm tra nhưng có 23/30 ảnh từ bốn mẫu giao diện lặp
lại, chỉ 1 ảnh có emoji và gần như toàn nền sáng. v2 thay **10 ảnh trùng mẫu**, giữ
nguyên ID của 20 ảnh còn lại:

| ID | v1 (đã thay) | v2 |
|---|---|---|
| real_010–013 | AEON Mall Hải Phòng (4 tin) | 4 bài Facebook |
| real_016–018 | AEON Mall Hà Đông (3 tin) | 3 bài Facebook |
| real_021–023 | Kim Oanh Group (3 tin) | 3 tin vieclam.net có emoji |

Danh sách nguồn cũ và mới của từng ID nằm trong `replacements_v2.json`; các ảnh v1 bị
thay đã được xóa, bộ ảnh tải về trước đây (bị review từ chối) cũng đã xóa.

## Hạn chế

- **Chữ che giấu chỉ có 2 ảnh**, đều là kiểu chèn dấu chấm (`z.a.l.o`,
  `L.ư.ơ.n.g`). Chưa có kiểu số điện thoại chèn khoảng trắng (`0 9 1 2…`) hay chữ in
  hoa chèn dấu (`T.U.Y.Ể.N`). Khi rà khoảng 260 tin trên bốn trang tuyển dụng lớn,
  không tin nào có kiểu này.
- Vẫn còn mẫu lặp: 4 ảnh TTH Group, 4 ảnh Joboko, 4 ảnh vieclam.net, 3 ảnh Kim Oanh.
- Liên kết Facebook là liên kết chia sẻ (`/share/p/…`) do người chụp cung cấp và được
  ghép với ảnh theo thứ tự chụp. Mở liên kết cần đăng nhập Facebook.
- `real_013` và `real_018` có nhãn "AI content" của Facebook trên bài đăng.

## Pilot cũ

Cả 30 ảnh là ảnh chụp mới; **không ảnh nào là một trong 10 ảnh Facebook của pilot
cũ**, dù trùng dải ID `real_001`–`real_010`. Vì vậy:

- 10 đáp án đã gõ cho pilot không dùng được cho `real_001`–`real_010` của bộ này;
  [#46](https://github.com/DPhuoc-08/ViJobGuard/issues/46) cần gõ lại cả 30 ảnh.
- CER 20,66% (PaddleOCR) / 7,67% (Paddle + VietOCR) chỉ thuộc pilot cũ
  ([#41](https://github.com/DPhuoc-08/ViJobGuard/issues/41)), không áp dụng cho bộ này.

## Vị trí lưu trữ

| Nơi | Nội dung |
|---|---|
| Drive nhóm `data/ocr_pairs/real/` | Vị trí bàn giao: `originals/`, `provenance/`, `real_meta.csv`, `pilot_relation.json`, `replacements_v2.json`, `validation.json`. **Chưa tải lên** |
| Máy local `data/ocr_pairs/real/` | Bộ hiện hành (v2), kèm `SHA256SUMS` và `UPLOAD_CHECKLIST.md`; chính là thư mục cần tải lên Drive |

Khi tải lên Drive, giữ tên `data/ocr_pairs/real/`, chỉ chia sẻ cho
5 thành viên, nhờ một thành viên khác mở thử và đối chiếu SHA-256 với
`real_meta.csv`.

## Kiểm tra

```bash
.venv/bin/python -m src.ocr.real_dataset --dataset data/ocr_pairs/real
.venv/bin/python -m pytest tests/test_real_dataset.py -q
```

`src/ocr/real_dataset.py` kiểm tra: schema CSV, đủ 30 ID liên tục, URL và loại
nguồn hợp lệ (nhóm Facebook, trang Facebook, website tuyển dụng), `captured_at` có
múi giờ và khớp `capture_date`, record chụp khớp ID/URL/thời điểm/hash, SHA-256, ảnh
đọc được, không trùng ảnh, có ghi nền/font, và liệt kê ID có emoji / chữ che giấu.
Test dùng ảnh tự tạo, không chứa dữ liệu tuyển dụng.

Công cụ chỉ kiểm tra bằng chứng đã ghi và tính toàn vẹn file; nó không xác thực
website, độ thật của tin hay quyền Drive. Nội dung mỗi ảnh đã được xem trực tiếp
(`review_status = visually_checked`).

## Quyền riêng tư

Ảnh gốc chưa che thông tin (`privacy_status = private_original_not_cleared_for_publication`).
Nhiều ảnh có tên người đăng, số điện thoại, email; `real_012` và `real_016` còn có tên
của người chụp. Không đưa ảnh gốc, CSV hay HTML nguồn vào repo, issue, báo cáo hoặc
slide.

**Bản đã che** nằm trong `redacted/` (30 ảnh, cùng tên ID). Ảnh nào cần đưa vào báo
cáo/slide thì lấy từ đây.

| Che (ô đen) | Giữ nguyên |
|---|---|
| Số điện thoại (kể cả số đã bị website che một phần), email | Tên công ty, thương hiệu, tên nhóm/trang Facebook |
| Tên người: người đăng, người liên hệ ("Ms. …"), người sáng lập, tên và ảnh đại diện của người chụp | Quận/huyện, tỉnh/thành phố |
| Ảnh đại diện cá nhân | Nội dung công việc, mức lương, ngày đăng |
| Địa chỉ cụ thể (số nhà, đường, tòa nhà, tầng) | Emoji và chữ che giấu (`z.a.l.o`, `L.ư.ơ.n.g`, `h.ồ.n.g`) |

Có 63 ô che trên 22 ảnh; 8 ảnh không có thông tin cần che (`real_001`, `real_003`,
`real_015`, `real_019`, `real_020`, `real_026`, `real_027`, `real_030`). Vị trí từng
ô nằm trong `redaction_log.json`, kèm SHA-256 của ảnh gốc và ảnh đã che.

Vị trí ô che được xác định bằng OCR (tìm số điện thoại, email) rồi rà lại bằng mắt
từng ảnh để thêm tên người, địa chỉ và chỉnh ô bị lệch. Trước khi đưa một ảnh vào
báo cáo, vẫn cần một người khác xem lại ảnh đó.
