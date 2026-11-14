# Bộ 300 ảnh chụp tin tuyển dụng thật (#43)

Tài liệu mô tả bộ ảnh thật dùng cho CER trên ảnh thật và EDA ảnh, theo
[#43](https://github.com/DPhuoc-08/ViJobGuard/issues/43). Ngày 13/11/2026 yêu cầu được
[nâng từ 30 lên 300 ảnh](https://github.com/DPhuoc-08/ViJobGuard/issues/43#issuecomment-6846363883).
Ảnh gốc, `real_meta.csv`, `links.txt` và URL nguồn **không nằm trong repo**; repo chỉ chứa
tài liệu, công cụ kiểm tra và test. Quy trình chụp:
[real_recruitment_capture_protocol.md](real_recruitment_capture_protocol.md).

## Tóm tắt

- **300 ảnh `real_001`–`real_300`, 300 tin khác nhau** (không trùng `source_url`), đều là
  ảnh chụp màn hình mới có thời điểm chụp thật (+07:00):
  - `real_001`–`real_030`: bộ đã duyệt ở PR #83, chụp ngày 10/11/2026, **giữ nguyên** file,
    ID và dòng metadata (chi tiết ở mục "Bộ 30 ảnh đầu");
  - `real_031`–`real_300`: 270 ảnh chụp ngày 14/11/2026, 10:00–10:41, đánh số theo thời điểm
    chụp: `real_031`–`real_235` là 205 tin trên website, `real_236`–`real_300` là 65 bài Facebook.
- Mỗi ảnh có URL tin, `captured_at` có múi giờ, phương thức chụp, SHA-256 và record
  `provenance/real_XXX.json`; ảnh mới có thêm HTML của trang lúc chụp
  (`provenance/real_XXX.source.html`). Link bài Facebook nằm trong `links.txt`.
- Ngày đăng / hạn nộp ghi **riêng** với ngày chụp (`source_date_value`, `source_date_kind`).
- Không ảnh nào thuộc bộ pilot 10 ảnh cũ (`pilot_relation.json`, 300 dòng).
- Kiểm tra tự động trên bản tải ngược từ Drive: `valid: true`, 300/300 dòng, 0 URL trùng, 926/926 checksum.

## Đối chiếu yêu cầu (bộ 300 ảnh)

| # | Yêu cầu | Trạng thái | Bằng chứng / việc còn lại |
|---|---|---|---|
| 1 | Ảnh chụp tin từ nhóm/trang Facebook tuyển dụng công khai, trang tuyển dụng hoặc mục tuyển dụng trên website công ty | Đạt | 228 website, 65 trang Facebook, 7 nhóm Facebook; không có bài báo hay ảnh tải lại |
| 2 | Giữ nguyên 30 ảnh cũ; thêm `real_031`–`real_300` liên tục | Đạt | 30 dòng đầu, 30 ảnh và 30 record không đổi (SHA-256 như bản PR #83) |
| 3 | 300 ảnh = 300 tin khác nhau | Đạt | 0 `source_url` trùng (validator); đã bỏ 2 tin trùng tiêu đề dưới URL khác và 5 bài Facebook đăng lại |
| 4 | Đa dạng nền, font; có emoji; có chữ che giấu; ghi đủ ID | Đạt, có hạn chế | 97 ảnh có emoji, 2 ảnh có chữ che giấu (`real_002`, `real_026`); 22 mô tả nền, 28 mô tả font. Xem mục Hạn chế |
| 5 | `captured_at` thật, có múi giờ; ngày đăng ghi riêng | Đạt | 270 ảnh mới: 14/11/2026 10:00–10:41 +07:00 |
| 6 | Ảnh và metadata trên Drive nhóm, Restricted 4 tài khoản | Đạt phần dữ liệu; quyền chưa xem lại | Bản tải ngược từ Drive: 926/926 checksum, validator 300 `valid: true`. Không đổi quyền chia sẻ; danh sách tài khoản chưa mở lại để xem |
| 7 | Tài liệu, công cụ kiểm tra và test cho 300 ảnh | Đạt | `src/ocr/real_dataset.py` mặc định 300 ảnh, kiểm tra URL trùng; `tests/test_real_dataset.py` |

## Phân bố nguồn

| `source_type` | Số ảnh | Số nguồn khác nhau |
|---|---:|---:|
| `recruitment_website` | 228 | 19 website |
| `public_facebook_recruitment_page` | 65 | 19 trang |
| `public_facebook_recruitment_group` | 7 | 5 nhóm |
| **Tổng** | **300** | 43 |

Website (số ảnh): vieclam.net 42, joboko.com 32, timviec365.vn 31, careerviet.vn 24,
vieclam24h.vn 23, 123job.vn 21, tuyencongnhan.vn 21, kimoanhgroup.vn 5, vietnamworks.com 5,
AEON Mall Tân Phú Celadon 5, AEON Mall Bình Dương Canary 5, pantio.vn 4, tthgroup.vn 4, và 6 website
một ảnh (AEON Mall Đà Nẵng Thanh Khê, AEON Mall Hải Phòng Lê Chân, AEON Mall Hà Đông,
skin365.vn, tuyendung.vietcombank.com.vn, worklink.vn). Mục tuyển dụng trên website công ty
(AEON Mall, Kim Oanh, Pantio, TTH, Skin365, Vietcombank) được tính theo quyết định của Phước.

Facebook (24 nhóm/trang): 7 ảnh cũ từ 7 nhóm/trang; 65 ảnh mới từ 19 nhóm/trang (2 trong số đó đã có ở bộ cũ), nhiều nhất
6 ảnh mỗi nơi (ví dụ trang việc làm xây dựng Hà Nội, việc làm Đồng Nai, Bình Dương, Đà Nẵng,
Cần Thơ, trang tuyển dụng của doanh nghiệp như Di Động Việt, TH, SGC, Con Cưng).

## Nền, font và kích thước

- **Nền:** 7 ảnh nền tối (trung vị mức xám < 128, cùng ngưỡng với B16): đều là 7 ảnh Facebook
  chế độ tối của bộ cũ (`real_010`–`real_013`, `real_016`–`real_018`). 293 ảnh nền sáng.
  `background` có 22 mô tả khác nhau (12 mẫu giao diện của bộ mới).
- **Font:** 28 mô tả `font_style` khác nhau; bộ mới có sans-serif của từng trang, tiêu đề
  serif (Kim Oanh), chữ poster (AEON Mall, Pantio, ảnh poster trong bài Facebook) và chữ kiểu
  Unicode trong tiêu đề hai bài Facebook.
- **Kích thước:** ảnh mới rộng 1.280 px; cao 1.600 px (website), 1.400 px hoặc ngắn hơn
  (Facebook, khung dừng trên phần bình luận, thấp nhất 763 px). Ảnh cũ 817–1.101 × 743–937 px.

## Ảnh có emoji và chữ che giấu

- **Emoji (97 ảnh):** `real_003`, `real_010`–`real_013`, `real_017`, `real_018`,
  `real_021`–`real_023`, `real_031`, `real_036`, `real_041`, `real_044`, `real_046`, `real_052`,
  `real_055`, `real_064`, `real_067`, `real_076`, `real_077`, `real_079`, `real_095`, `real_100`,
  `real_104`, `real_105`, `real_108`, `real_116`, `real_119`, `real_130`, `real_143`, `real_151`,
  `real_156`, `real_167`, `real_173`, `real_175`, `real_179`, `real_185`, `real_188`, `real_191`,
  `real_193`, `real_201`, `real_204`, `real_206`, `real_211`, `real_215`, `real_219`, `real_226`,
  `real_227`, `real_230`, `real_237`–`real_249`, `real_251`, `real_253`, `real_259`, `real_266`,
  `real_267`, `real_269`–`real_286`, `real_288`, `real_291`–`real_300`.
  Emoji được chép vào `emoji_evidence`. Với website: emoji trong phần chữ của tin nằm trong khung
  chụp; với Facebook: emoji dạng ảnh (`alt`) trong bài, tính đến dòng cuối cùng còn thấy trong
  khung. Không tính icon giao diện.
- **Chữ che giấu (2 ảnh):** `real_002` (`z.a.l.o`), `real_026` (`L.ư.ơ.n.g`, `h.ồ.n.g`).
  270 ảnh mới không có kiểu chèn dấu giữa chữ hay số điện thoại chèn khoảng trắng. Các trường hợp
  gần giống đã xem và **không tính**: tên công ty viết tắt có dấu chấm (`V.T.E.C.H` ở `real_150`,
  `B.M.T` ở `real_176`), chữ kiểu Unicode trong tiêu đề Facebook (`real_239`, `real_256`, ghi ở
  `review_notes`), số điện thoại viết theo nhóm.

## Cách chụp 270 ảnh mới

1. **Chọn tin.** Lấy link tin chi tiết từ trang danh sách của các trang tuyển dụng và mục tuyển
   dụng của công ty, chọn ngẫu nhiên theo từng nguồn, bỏ link đã có trong 30 ảnh cũ. Bỏ hai trang
   (careerlink.vn, vieclamtot.com) vì hiện trang xác minh chống bot; không vượt captcha. Với
   Facebook, lấy link bài từ 28 nhóm/trang tuyển dụng công khai, tối đa 8 bài mỗi nơi.
2. **Chụp.** Firefox 160 headless điều khiển bằng Selenium mở từng link, đợi trang tải, nhấn Esc
   để đóng popup, rồi chụp đúng khung đang hiển thị (không cắt, không sửa ảnh). Website: khung
   1.280 × 1.600 px. Facebook: chưa đăng nhập, khung rộng 1.280 px, chiều cao thu lại để dừng
   ngay trên phần bình luận. Record ghi thời điểm bắt đầu và lúc chụp, công cụ, kích thước
   khung, URL sau chuyển hướng, SHA-256 của ảnh và của HTML lúc chụp.
3. **Duyệt.** Xem mọi ảnh (ảnh ghép theo nhóm 8–12 ảnh, phóng to ảnh cần xem kỹ):
   - website: chụp 309 tin, cả 309 là trang tin cụ thể đọc được; bỏ 2 tin trùng tiêu đề, giữ 205
     tin, ưu tiên tin có emoji, giữ mọi ảnh của nguồn nhỏ;
   - Facebook: chụp 148 bài (1 lỗi tải), giữ 65. Bỏ 82: trang bắt đăng nhập hoặc trống, bài không
     phải tin tuyển dụng (người tìm việc, quảng cáo, sự kiện, lời chúc), bài đăng lại cùng nội dung,
     hoặc khung còn lộ phần bình luận.
4. **Ghi metadata** (`review_status = visually_checked`, `legacy_pilot_relation =
   new_capture_no_pilot_reference`), chạy validator, kiểm tra URL trùng, tạo lại `SHA256SUMS`.

`source_original_filename` là mã chụp tạm (`cap_XXX.png`, `fb_XXX.png`).

## Hạn chế

- **Mẫu giao diện lặp nhiều:** 205 tin web đến từ 12 nguồn; 7 trang tuyển dụng lớn chiếm 186 ảnh
  (mỗi trang 21–38 ảnh), nên ảnh cùng một trang có cùng bố cục và font. Nội dung tin khác nhau.
- **Nền tối chỉ có 7 ảnh**, đều từ bộ cũ. Facebook khi chưa đăng nhập không theo chế độ tối của
  trình duyệt, nên 65 bài mới đều nền sáng và có thanh mời đăng nhập ở đáy khung.
- **Chữ che giấu vẫn chỉ 2 ảnh** (`real_002`, `real_026`); kết quả OCR riêng cho chữ che giấu vẫn
  dựa trên 2 ảnh.
- **Chưa có ảnh chụp từ điện thoại:** mọi ảnh là ảnh chụp trên máy tính.
- **Ngày đăng không đều:** 53/65 bài Facebook đăng năm 2026 (ngày tương đối hoặc không ghi năm), 12
  bài ghi năm 2018–2025; 162/205 tin web có `datePosted` (151 tin tháng 10–11/2026).
- **Emoji Facebook** được xác định từ HTML lúc chụp đến dòng cuối còn thấy trong khung và đã xem lại
  trên ảnh; ảnh có bài dài có thể sót emoji ở dòng bị cắt sát mép.
- `redacted/` mới có bản che cho 30 ảnh cũ. Ảnh mới nào đưa vào báo cáo phải che trước và được
  người khác xem lại.

## Bộ 30 ảnh đầu (`real_001`–`real_030`, PR #83)

Các mục dưới đây giữ nguyên nội dung đã duyệt ở PR #83, chỉ áp dụng cho 30 ảnh đầu.

### Ảnh đáp ứng từng tiêu chí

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
Số điện thoại viết theo nhóm (`09xx.xxx.xxx`) là cách viết thông thường, không tính
là chữ che giấu.

### Danh sách 30 ảnh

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

### Nguồn của 7 ảnh Facebook

Link của từng ảnh do người chụp ghi trong `links.txt` (mã ảnh, tên file ảnh chụp
gốc, link chia sẻ `/share/p/…`). Ngày 11/11/2026 đã mở cả 7 link và so tên nhóm/trang
cùng dòng đầu bài đăng mà link trả về với nội dung trong ảnh: **7/7 khớp, không dòng
nào trong `real_meta.csv` phải sửa**.

| ID | Link mở ra nhóm / trang | Dòng đầu bài đăng | Khớp ảnh |
|---|---|---|---|
| real_010 | Trang "Thiều Hoa - Tuyển Dụng" | THIỀU HOA TUYỂN DỤNG THỜI VỤ TẾT \| VIỆC LÀM LINH HOẠT – LƯƠNG THEO GIỜ | ✓ |
| real_011 | Nhóm "Tìm việc làm thêm Part-time và Full-time Hà Nội" | TUYỂN DỤNG LỄ TÂN ( part time sáng hoặc chiều tối)– LÁ PILATES | ✓ |
| real_012 | Nhóm "Tuyển Dụng - Việc Làm TPHCM" | CHÍNH CHỦ TUYỂN THẲNG | ✓ |
| real_013 | Nhóm "Tuyển dụng, việc làm NIGHT LIFE" | QUÁN MỚI SẮP KHAI TRƯƠNG – TUYỂN DỤNG NHÂN SỰ | ✓ |
| real_016 | Nhóm "Tuyển dụng - Tìm việc nhân viên bán hàng ở TPHCM" | [QUẬN TÂN PHÚ] GUVIA TUYỂN DỤNG NHÂN VIÊN KHO PART-TIME | ✓ |
| real_017 | Trang "Tuyển Dụng Việc Làm TP. Bắc Giang" | Do nhu cầu công việc cần tuyển dụng thêm nhân sự gắn bó cho các vị trí | ✓ |
| real_018 | Nhóm "TUYỂN DỤNG VIỆC LÀM QUẬN 10" | BALABALA … cần 2 đồng đội PART TIME - 30k/1h | ✓ |

Link chia sẻ được giữ ở cột `source_url`; đường dẫn cố định của bài (permalink) mà
link chia sẻ chuyển tới được ghi ở cột `source_permalink`, ngày đối chiếu ở cột
`source_url_checked_on`. Xem bài trên Facebook bằng trình duyệt có thể cần đăng nhập.

### Thay đổi so với v1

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

### Hạn chế của bộ 30 ảnh

- **Chữ che giấu chỉ có 2 ảnh**, đều là kiểu chèn dấu chấm (`z.a.l.o`,
  `L.ư.ơ.n.g`). Chưa có kiểu số điện thoại chèn khoảng trắng (`0 9 1 2…`) hay chữ in
  hoa chèn dấu (`T.U.Y.Ể.N`). Khi rà khoảng 260 tin trên bốn trang tuyển dụng lớn,
  không tin nào có kiểu này. Review PR #83 chốt 2 ảnh hiện có là đủ, nhưng kết quả
  OCR trên chữ che giấu của bộ này chỉ dựa trên 2 ảnh.
- Vẫn còn mẫu lặp: 4 ảnh TTH Group, 4 ảnh Joboko, 4 ảnh vieclam.net, 3 ảnh Kim Oanh.
- `real_013` và `real_018` có nhãn "AI content" của Facebook trên bài đăng.

### Pilot cũ

Cả 30 ảnh là ảnh chụp mới; **không ảnh nào là một trong 10 ảnh Facebook của pilot
cũ**, dù trùng dải ID `real_001`–`real_010`. Vì vậy:

- 10 đáp án đã gõ cho pilot không dùng được cho `real_001`–`real_010` của bộ này;
  [#46](https://github.com/DPhuoc-08/ViJobGuard/issues/46) cần gõ lại cả 30 ảnh.
- CER 20,66% (PaddleOCR) / 7,67% (Paddle + VietOCR) chỉ thuộc pilot cũ
  ([#41](https://github.com/DPhuoc-08/ViJobGuard/issues/41)), không áp dụng cho bộ này.


## Vị trí lưu trữ

| Nơi | Nội dung |
|---|---|
| Drive nhóm `images_data/data/ocr_pairs/real/` | Thư mục hiện có, giữ nguyên ID; bổ sung ảnh và record mới, thay phiên bản các file chung. Quyền Restricted với 4 tài khoản, giữ nguyên theo quyết định người phụ trách ngày 11/11/2026 |

Nội dung thư mục:

| File / thư mục | Nội dung |
|---|---|
| `originals/` | 300 ảnh gốc `real_001`–`real_300`; 30 file `real_001.txt`–`real_030.txt` của #46 |
| `redacted/` | 30 ảnh đã che thông tin cá nhân của `real_001`–`real_030` |
| `real_meta.csv` | Metadata 300 dòng |
| `links.txt` | Link bài của 72 ảnh Facebook (7 cũ + 65 mới) |
| `provenance/` | Record chụp của từng ảnh; HTML của trang lúc chụp (18 ảnh cũ, 270 ảnh mới) |
| `pilot_relation.json`, `replacements_v2.json` | Quan hệ với pilot cũ (300 dòng); ảnh thay giữa v1 và v2 của bộ 30 |
| `redaction_log.json` | Vị trí các ô che trong `redacted/` |
| `validation.json`, `SHA256SUMS` | Kết quả validator; checksum của mọi file trừ file của #46 |
| `TRANSCRIPTS.md`, `TRANSCRIPTS_SHA256SUMS` | Văn bản chuẩn của #46, có checksum riêng |
| `README.md`, `UPLOAD_CHECKLIST.md` | Ghi chú thư mục; các bước bổ sung lên Drive |

`SHA256SUMS` không gồm `originals/real_XXX.txt`, `TRANSCRIPTS.md`, `TRANSCRIPTS_SHA256SUMS`:
các file này của #46 có checksum riêng và sẽ được cập nhật khi gõ văn bản chuẩn cho 270 ảnh mới,
nên tách riêng để `sha256sum -c SHA256SUMS` vẫn đúng sau các lần cập nhật đó.

## Bàn giao Drive và kiểm tra bản tải về ngày 14/11/2026

- Bổ sung vào **chính thư mục hiện có** `images_data/data/ocr_pairs/real/` (giữ ID thư mục): 270 ảnh vào
  `originals/`, 540 file (`real_XXX.json`, `real_XXX.source.html`) vào `provenance/`. Thay bằng phiên bản
  mới (giữ ID file): `real_meta.csv`, `links.txt`, `README.md`, `validation.json`, `pilot_relation.json`,
  `UPLOAD_CHECKLIST.md`, `SHA256SUMS`. Không sửa hay xóa file của #46 và các file khác của bộ 30 ảnh.
- Trong lúc tải, 7 record JSON (`real_031`, `032`, `034`, `035`, `036`, `039`, `040`) bị tải hai lần (cùng nội
  dung); bản thừa đã chuyển vào thùng rác. 80 file `provenance` của `real_121`–`real_160` bị lỗi tải ở lượt
  đầu, đã tải bù. Các lỗi này được phát hiện nhờ tải ngược và đối chiếu checksum.
- **Bản tải ngược cuối cùng** (cả thư mục `real/`, giải nén vào thư mục trống): 959 file, không có file trùng
  tên; `shasum -a 256 -c SHA256SUMS` 926 OK, 0 FAILED; `shasum -a 256 -c TRANSCRIPTS_SHA256SUMS` 30 OK, 0
  FAILED; validator `--expected-count 300`: `valid: true`, 300 dòng, 97 ảnh có emoji, 2 ảnh có chữ che giấu,
  0 URL trùng; danh sách file trùng khớp bản đã dựng local.
- Quyền chia sẻ không bị thay đổi (tải lên và thay phiên bản không đổi quyền). Danh sách 4 tài khoản chưa
  được mở lại để xem trong lần bàn giao này.


## Kiểm tra

```bash
.venv/bin/python -m src.ocr.real_dataset --dataset data/ocr_pairs/real
.venv/bin/python -m pytest tests/test_real_dataset.py -q
.venv/bin/python -c "import pandas as pd; m=pd.read_csv('data/ocr_pairs/real/real_meta.csv', encoding='utf-8-sig'); print('rows', len(m), 'duplicate urls', int(m.source_url.duplicated().sum()))"
cd data/ocr_pairs/real && sha256sum -c SHA256SUMS --quiet && sha256sum -c TRANSCRIPTS_SHA256SUMS --quiet && echo OK
```

`src/ocr/real_dataset.py` mặc định kiểm tra đúng 300 ảnh: schema CSV, đủ ID liên tục, URL và loại
nguồn hợp lệ, không trùng `source_url`, `captured_at` có múi giờ và khớp `capture_date`, record chụp
khớp ID/URL/thời điểm/hash, SHA-256, ảnh đọc được, không trùng ảnh, có ghi nền/font, có ít nhất một
ảnh emoji và một ảnh chữ che giấu. Báo cáo JSON có thêm `duplicate_source_urls`,
`source_type_counts`, `captured_at_range`. Test dùng ảnh tự tạo, không chứa dữ liệu tuyển dụng.

Công cụ chỉ kiểm tra bằng chứng đã ghi và tính toàn vẹn file; nó không xác thực website, độ thật
của tin hay quyền Drive. Nội dung mỗi ảnh đã được xem trực tiếp (`review_status = visually_checked`).

## Quyền riêng tư

Ảnh gốc chưa che thông tin (`privacy_status = private_original_not_cleared_for_publication`).
Nhiều ảnh có tên người đăng, số điện thoại, email, tên và ảnh đại diện trên Facebook. Không đưa ảnh
gốc, CSV, `links.txt` hay HTML nguồn vào repo, issue, báo cáo hoặc slide. Bản đã che chỉ có cho 30 ảnh
đầu (`redacted/`, 63 ô che trên 22 ảnh, vị trí ở `redaction_log.json`); ảnh mới nào cần đưa vào báo
cáo phải che số điện thoại, email, tên người, ảnh đại diện, địa chỉ cụ thể và nhờ người khác xem lại.
