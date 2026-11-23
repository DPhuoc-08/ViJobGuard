# Đặc tả đặc trưng rủi ro, v1 (#34, #37)

Tài liệu này là "hợp đồng" cho `src/features/risk.py` (#35): mỗi đặc trưng có tên cột, định nghĩa, kiểu giá trị,
regex hoặc từ khóa, ví dụ khớp và không khớp, và nguồn gốc. #35 cài đặt đúng theo đây. #37 (B6) đo precision và
recall trên 50 tin train; #38 (H5) tính tỉ lệ theo nhãn. Từ khóa chỉ được bổ sung dựa trên train (#37), mỗi lần sửa
thì tăng phiên bản và ghi ở mục 13. Bản hiện tại là **v1**: từ khóa bổ sung sau khi đo B6 (#37). Phiên bản của `risk.py` (`SPEC_VERSION`) trùng với phiên bản của spec mà nó cài đặt, nên "risk.py v0" luôn là bộ từ khóa của spec v0 và "risk.py v1" là bộ của spec v1.

Mọi ví dụ trong tài liệu là **câu tự soạn**, không chép từ ViReCAX (dữ liệu không được phát tán, `docs/data_card.md`).

---

## 1. Quyết định 1 (chốt): trích từ `text_base`, một cách cho cả huấn luyện và app

- **Đầu vào duy nhất** là văn bản đã ghép, cột `text_base`: `build_text()` (`src/data/text.py`) ghép 19 trường theo
  thứ tự TITLE → DESC → COMPANY → OTHER, mỗi trường có tên đứng trước (`Công ty: ...`), phân cách `" | "`, trường
  thiếu ghi `(trống)`. `text_base` mới qua làm sạch nền, **còn chữ hoa, emoji và chữ kiểu**, khác `text` (P0, chữ
  thường, bỏ emoji) mà mô hình dùng.
- **Một hàm, một đường đi:** lúc huấn luyện, `risk.py` đọc cột `text_base` của `train.csv`; lúc chạy app, tin của
  người dùng đi qua đúng `clean.py` (làm sạch nền) → `build_text()` → `risk.py`. Không có bản trích thứ hai cho app.
  Nhờ vậy đặc trưng lúc huấn luyện và lúc dùng thật giống nhau.
- **Không học gì từ nhãn:** v0 chỉ gồm luật và từ khóa viết tay. Nếu sau này có bước học từ dữ liệu (ví dụ chọn từ
  khóa theo tần suất) thì phải học trên train, và trong CV phải học lại trong từng fold (#4, #39).
- **Đầu vào là ảnh (OCR):** văn bản OCR không có tên trường. App đưa toàn bộ văn bản OCR vào trường `body`, các trường
  khác để trống, rồi gọi cùng `build_text()` → `risk.py`. Các đặc trưng từ khóa (mục 4–9) vẫn dùng được. Riêng cờ
  thiếu trường (mục 3) **không áp dụng** cho tin từ ảnh, vì mọi trường ngoài `body` đều trống do cách nhập chứ không
  phải do tin thiếu thông tin. **Quyết định (14/11/2026, theo review PR #104):** `risk.py` không có tham số riêng
  cho tin từ ảnh; `extract_risk` luôn trả đủ 19 cờ thiếu trường và `n_missing`. Nơi dùng cho tin OCR (app, #29) tự
  bỏ các cột này, chỉ lấy 6 cột từ khóa. Nếu sau này cần một giao diện riêng cho tin từ ảnh thì thêm khi có người
  dùng và hai người phụ trách đã đồng ý, rồi ghi ở mục 13.

## 2. Chuẩn hóa trước khi so khớp

Từ khóa được so trên một bản **gấp** (fold) của `text_base`, tạo bằng cách xử lý **từng ký tự** của văn bản gốc:

1. `đ`, `Đ` → `d`; `_` → dấu cách (v1: `_` là ký tự từ trong regex, nên `_Nhận việc ngay` không có ranh giới `\b`);
2. tách dấu (NFKD) và **bỏ mọi dấu ghép** (`ế` → `e`, `𝐊` → `K`, `𝐞̂̉` → `e`);
3. **sau đó** mới viết thường (`K` → `k`). Thứ tự này bắt buộc: chữ kiểu viết hoa như `𝐓` không có dạng chữ thường,
   nên nếu viết thường trước thì NFKD trả về `T` hoa và `𝐓𝐮𝐲𝐞̂̉𝐧` không khớp `tuyen`;
4. ghi lại, với mỗi ký tự của bản gấp, vị trí của ký tự gốc sinh ra nó (bảng ánh xạ `pos`).

Bản gấp có thể ngắn hơn văn bản gốc (dấu ghép rời bị bỏ), nên vị trí một lần khớp được đổi về văn bản gốc qua `pos`:
`start = pos[m.start()]`, `end = pos[m.end() - 1] + 1`, rồi nới `end` qua các dấu ghép đứng ngay sau. Vị trí này cần
cho `risk_sentences` (mục 10) và #29. Nhờ bước này, một mẫu bắt được cả dạng có dấu, không dấu, chữ hoa và chữ kiểu:
`TUYỂN GẤP`, `tuyen gap`, `𝐓𝐮𝐲𝐞̂̉𝐧 𝐠𝐚̂́𝐩` đều thành `tuyen gap` (đã thử ngày 13/11). Mọi regex dưới đây viết ở **dạng
gấp** (không dấu, chữ thường) và dùng ranh giới từ `\b`. Viết tắt được liệt kê trực tiếp trong mẫu (`cccd`, `cmnd`,
`gplx`, `zl`, `ib`).

**Cách đọc các regex nhiều dòng ở mục 4–9:** ghép các dòng bằng cách bỏ ký tự xuống dòng và khoảng trắng thụt lề ở
đầu mỗi dòng; mọi khoảng trắng còn lại **bên trong** một cụm là một dấu cách thật (`tuyen gap` khớp "tuyen gap"). Không
biên dịch nguyên văn bằng `re.X`/`re.VERBOSE`, vì cờ này bỏ cả dấu cách trong cụm (`tuyen gap` thành `tuyengap`).
`risk.py` viết mẫu ở dạng `re.VERBOSE` nhưng thoát mọi dấu cách trong cụm (`tuyen\ gap`), nên cho cùng kết quả.

Chữ bị che giấu cố ý (`z.a.l.o`, `0 9 1 2…`, `T.U.Y.Ể.N`) **không** thuộc `risk.py`; chúng do `obfuscation.py` (#48)
đếm riêng (mục 11).

## 3. Cờ thiếu trường: `missing_<field>`, `n_missing`

| | |
|---|---|
| **Cột** | 19 cột `missing_<field>`, mỗi trường đầu vào một cột (ví dụ `missing_company_name`, `missing_min_salary`), và `n_missing` |
| **Định nghĩa** | `missing_<field>` = 1 nếu `text_base` chứa đúng đoạn `<Tên trường>: (trống)` (tên trường lấy từ `MARKERS` trong `src/data/text.py`); `n_missing` = tổng 19 cờ |
| **Kiểu** | `missing_<field>`: 0/1; `n_missing`: số đếm 0–19. Tin từ ảnh: không dùng (mục 1) |
| **Regex** (trên `text_base` gốc, không gấp) | `(?:^\| \\| )<Tên trường>: \(trống\)(?= \\| \|$)`, ví dụ `(?:^\| \\| )Công ty: \(trống\)(?= \\| \|$)` |
| **Khớp** | `… \| Công ty: (trống) \| Địa điểm: Quận 3, TP.HCM \| …` → `missing_company_name = 1`; `… \| Tuổi tối đa: (trống)` (trường cuối) → `missing_max_age = 1` |
| **Không khớp** | `… \| Mô tả: Ứng viên ghi (trống) nếu chưa có kinh nghiệm \| …` → `missing_body = 0` ("(trống)" nằm giữa nội dung, không đứng ngay sau tên trường) |
| **Nguồn gốc** | Định nghĩa nhãn WARNING của ViReCAX (tin thiếu thông tin); nhóm đo ở H2 (#36): WARNING trống nhiều hơn CLEAN 17–30 điểm phần trăm ở lương, tuổi, tên công ty, học vấn |

Ghi chú: trên train, 19 cờ khớp đúng 100% với việc cột tương ứng rỗng (kiểm tra ngày 13/11). "Không yêu cầu", "Khác"
tính là có điền, giống H2.

## 4. Yêu cầu đóng phí hoặc đặt cọc: `fee_request`

| | |
|---|---|
| **Định nghĩa** | Tin yêu cầu người xin việc trả tiền: phí hồ sơ, phí đồng phục, phí đào tạo, lệ phí, đặt cọc, ký quỹ, chuyển khoản trước |
| **Kiểu** | Số đếm (số lần khớp không bị phủ định) |
| **Từ khóa (dạng gấp)** | xem regex |
| **Khớp** | "Ứng viên **đóng phí** hồ sơ 200k khi nhận việc."; "Cần **ĐẶT CỌC** đồng phục trước khi đi làm." |
| **Không khớp** | "Công ty không thu phí, hỗ trợ chi phí đi lại." |
| **Nguồn gốc** | Nhóm tự đề xuất (dấu hiệu lừa đảo việc làm thường gặp: thu tiền trước khi nhận việc), liệt kê sẵn trong #35 |

```
\b(?:(?:dong|nop|thu|mat|tra)\s+(?:tien\s+)?phi
    |phi\s+(?:ho so|dong phuc|dao tao|giu cho|tham gia|xu ly|moi gioi|gioi thieu)
    |le phi
    |(?:dat|tien|nop|dong)\s+coc|coc\s+truoc|ky quy
    |(?:chuyen khoan|nop tien|dong tien)\s+truoc)\b
```

**Phủ định:** một lần khớp **không tính** nếu đứng trước nó là một từ phủ định (`khong`, `mien`, `free`, `chua`,
`0d`, `0 d`, `0 dong`) cách không quá 12 ký tự, và giữa hai chỗ không có `.`, `!`, `?`, xuống dòng hay `|`. Regex kiểm
tra trên đoạn bản gấp đứng trước lần khớp: `\b(?:khong|mien|free|chua|0 ?d|0 dong)\b[^|.!?\n]{0,12}$`. Ví dụ "không thu phí", "miễn phí hồ sơ", "không cần đặt cọc" đều không tính.
"Chi phí" một mình không khớp vì mẫu cần động từ (`dong`, `nop`, …) hoặc loại phí cụ thể đứng sau.

## 5. Đòi giấy tờ tùy thân: `doc_request`

| | |
|---|---|
| **Định nghĩa** | Tin nhắc đến giấy tờ tùy thân: CCCD/CMND, căn cước, hộ chiếu, sổ hộ khẩu, giấy khai sinh, bằng lái |
| **Kiểu** | Số đếm |
| **Khớp** | "Gửi ảnh **CCCD** 2 mặt qua tin nhắn để duyệt."; "Mang theo **can cuoc cong dan** khi phỏng vấn." |
| **Không khớp** | "Hồ sơ gồm đơn xin việc và sơ yếu lý lịch." ("hồ sơ" chung chung không tính) |
| **Nguồn gốc** | Nhóm tự đề xuất, liệt kê sẵn trong #35 ("đòi giấy tờ (CCCD…)") |

```
\b(?:cccd|cmnd|cmt|can cuoc(?: cong dan)?|chung minh (?:nhan dan|thu)|ho chieu
    |so ho khau|giay khai sinh|bang lai(?: xe)?|gplx)\b
```

Ghi chú: nhiều tin hợp lệ cũng yêu cầu bản sao CCCD trong hồ sơ, nên đặc trưng này dự kiến **precision thấp nếu coi
là dấu hiệu rủi ro**; tín hiệu rõ hơn là giữ bản gốc (mục 6). #37 đo cả hai.

## 6. Giữ giấy tờ gốc: `doc_original`

| | |
|---|---|
| **Định nghĩa** | Tin đòi nộp hoặc giữ **bản gốc** giấy tờ, hoặc thế chấp giấy tờ |
| **Kiểu** | Số đếm |
| **Khớp** | "Nộp bằng lái **bản gốc** cho quản lý giữ."; "Công ty **giữ lại giấy tờ** trong thời gian thử việc."; "Chỉ cần **CMND gốc** là nhận việc." (v1) |
| **Không khớp** | "Nộp bản sao công chứng, không cần mang giấy tờ khác." |
| **Nguồn gốc** | Nhóm tự đề xuất (tách từ `doc_request` để có một tín hiệu hẹp hơn). v1: thêm "<giấy tờ> gốc" sau B6 (#37) |

```
\b(?:ban goc|giu (?:lai )?(?:giay to|cccd|cmnd|bang)|the chap
    |(?:cccd|cmnd|cmt|can cuoc(?: cong dan)?|chung minh (?:nhan dan|thu)|ho chieu
       |so ho khau|giay khai sinh|bang lai(?: xe)?|gplx|giay to) goc)\b
```

## 7. Liên hệ ngoài nền tảng: `offplatform_contact`

| | |
|---|---|
| **Định nghĩa** | Tin đưa người xin việc sang kênh nhắn tin riêng: Zalo, Telegram, Viber, WhatsApp, Messenger, inbox, kết bạn |
| **Kiểu** | Số đếm |
| **Khớp** | "Liên hệ **Zalo** để nhận việc."; "Ứng viên **inbox** hoặc **kết bạn** **Telegram** với quản lý." (3 lần khớp) |
| **Không khớp** | "Tuyển nhân viên telesale làm tại văn phòng." (`tele` chỉ khớp khi đứng riêng, không khớp trong `telesale`) |
| **Nguồn gốc** | Nhóm tự đề xuất, liệt kê sẵn trong #35 ("liên hệ ngoài nền tảng (Zalo, Telegram…)") |

```
\b(?:zalo|zl|telegram|tele|viber|whatsapp|messenger|inbox|ib|nhan tin (?:rieng|qua)|ket ban)\b
```

Ghi chú: Zalo rất phổ biến trên muaban.net, kể cả ở tin hợp lệ, nên đây là tín hiệu yếu khi đứng một mình. Cách viết
lách bộ lọc (`z.a.l.o`, `Z@lo`) thuộc `obfuscation.py`.

## 8. Từ thúc ép, nhóm gấp gáp: `urgency`

| | |
|---|---|
| **Định nghĩa** | Cụm từ tạo áp lực thời gian: tuyển gấp, đi làm ngay, hôm nay, chỉ còn, nhanh tay |
| **Kiểu** | Số đếm |
| **Khớp** | "**TUYỂN GẤP** 5 bạn, **đi làm ngay** trong tuần." (2 lần); "**Chỉ còn** 2 suất, **nhanh tay** đăng ký." (2 lần) |
| **Không khớp** | "Công việc ổn định lâu dài, có lộ trình thăng tiến." |
| **Nguồn gốc** | "tuyển nhanh", "đi làm ngay": **phần phân tích lỗi của ViReCAX** (mục 6 của paper; các dấu hiệu tinh tế mà mô hình bỏ sót, xem `reports/progress1/figures/B10_novelty_signals.md` của #50, hiện chỉ có trên nhánh `feature/b10-signals`). "hôm nay", "chỉ còn", "nhanh tay", "tuyển gấp": danh sách trong #35. "cần gấp", "vào làm ngay", "nhận việc ngay", "số lượng có hạn": nhóm tự đề xuất, cùng loại. v1, sau B6 (#37): "đi làm luôn", "vào làm luôn", "nhận việc luôn", "nhận gấp" (trừ "nhận gấp đôi") |

```
\b(?:tuyen gap|can gap|gap gap|tuyen nhanh|di lam ngay|vao lam ngay|nhan viec ngay|lam ngay
    |hom nay|chi con|nhanh tay|so luong co han
    |di lam luon|vao lam luon|nhan viec luon|nhan gap(?! doi))\b
```

## 9. Từ thúc ép, nhóm hứa hẹn: `promise`

| | |
|---|---|
| **Định nghĩa** | Cụm từ hứa thu nhập dễ dàng hoặc không cần bỏ vốn |
| **Kiểu** | Số đếm |
| **Khớp** | "**Việc nhẹ lương cao**, **không cần vốn**." (2 lần); "Tạo **thu nhập thụ động** mỗi tháng." |
| **Không khớp** | "Lương cạnh tranh theo năng lực, xét tăng lương mỗi năm." ("lương cao" một mình không tính, vì quá phổ biến) |
| **Nguồn gốc** | "thu nhập thụ động", "không cần vốn", "việc nhẹ lương cao": danh sách trong #35. "lương khủng", "thu nhập khủng", "kiếm tiền online", "làm giàu", "thu nhập không giới hạn": nhóm tự đề xuất, cùng loại |

```
\b(?:thu nhap thu dong|khong (?:can|mat) (?:bo )?von|viec nhe luong cao|luong khung
    |thu nhap khung|kiem tien online|lam giau|thu nhap (?:khong gioi han|vo han))\b
```

Ghi chú: v0 có cụm `viec nhe`; v1 bỏ cụm này (#37). Sau khi gấp, "việc nhé" (trợ từ) và "việc nhẹ" cùng thành `viec nhe`; trên train v2 có 54 lần "việc nhẹ" (đa số là "việc nhẹ nhàng", không phải lời hứa thu nhập) và 31 lần "việc nhé".

## 10. `risk_sentences(text)`

Trả về danh sách các câu có ít nhất một tín hiệu từ khóa (mục 4–9), mỗi câu kèm `(start, end, sentence, features)`:
vị trí ký tự bắt đầu và kết thúc trên `text_base` gốc, nội dung câu, và tên các đặc trưng khớp trong câu.

- **Tách câu:** cắt tại `.`, `!`, `?`, xuống dòng, và tại dấu phân cách trường `" | "`. Một câu không bao giờ vượt qua
  ranh giới hai trường. `.`, `!`, `?` chỉ là ranh giới khi đứng trước khoảng trắng hoặc cuối văn bản, để
  `15.000.000`, `TP.HCM`, `zalo.me` không bị cắt giữa chừng; dấu kết câu thuộc về câu đứng trước nó.
- Một lần khớp thuộc câu chứa ký tự đầu của nó. Trên train v2, cả 6.401 lần khớp (v0) đều nằm trọn trong một câu.
- Cờ thiếu trường không tạo câu (chúng không nằm trong một câu nội dung).
- #29 đổi `(start, end)` sang vị trí token PhoBERT để biết câu có nằm sau token thứ 256 không.

## 11. Đặc trưng liên quan ở module khác (không nằm trong `risk.py`)

| Đặc trưng | Module | Issue |
|---|---|---|
| Chữ bị che giấu cố ý: 6 loại (`contact_spelling`, `inserted_chars`, `split_digits`, `number_words`, `homoglyph`, `styled`) | `src/features/obfuscation.py` | #48 |
| Không đọc được lương (trạng thái khác `ok`), lương trung điểm | `src/features/salary.py` | #17 |
| Lương lệch: lương trung điểm > 2 × trung vị lương của ngành (học trên train) | `src/features/salary_deviation.py` | #22 |

Các module này cũng nhận đầu vào theo quyết định 1 (`text_base` hoặc các trường mà `build_text()` dùng).

## 12. Số tin khớp trên train (train v2, không tách nhãn)

Mục đích: bắt mẫu khớp nhầm hàng loạt, **không** dùng để chọn từ khóa theo nhãn (việc đó thuộc #37, #38).

Mẫu số: 8.437 tin train. v0 đếm ngày 13/11 khi chốt v0; v1 đếm sau khi bổ sung từ khóa ở #37.

| Đặc trưng | v0 | v1 |
|---|---|---|
| `fee_request` | 123 (1,5%) | 120 (1,4%) |
| `doc_request` | 1.085 (12,9%) | 1.092 (12,9%) |
| `doc_original` | 38 (0,5%) | 232 (2,7%) |
| `offplatform_contact` | 1.262 (15,0%) | 1.263 (15,0%) |
| `urgency` | 2.116 (25,1%) | 2.213 (26,2%) |
| `promise` | 193 (2,3%) | 103 (1,2%) |

Thay đổi v0 → v1 đến từ: `_` → dấu cách (`fee_request` −3 vì phủ định viết bằng `_` như "không_môi_giới,thu_phí" giờ
được nhận ra; `doc_request` +7, `offplatform_contact` +1, `urgency` +5); "<giấy tờ> gốc" (`doc_original`); 4 cụm
gấp gáp mới; bỏ `viec nhe` (`promise`).

- Cả 21 ví dụ ở mục 3–9 cho đúng kết quả (khớp / không khớp) với các mẫu trên; 19 cờ thiếu trường khớp đúng với cột
  rỗng ở mọi tin train.
- Không từ khóa nào trùng với giá trị của các trường phân loại (`experience`, `education`, `contact_type`,
  `salary_type`, `gender`), nên giá trị như "Làm tại nhà" trong `Hình thức: …` không bị đếm nhầm.
- `urgency` khớp ở 26,2% tin (v1), cao nhất. B6 (#37) đo precision theo từng cụm trên 50 tin
  (`reports/progress1/figures/B6_extractor_accuracy.md`); "hôm nay" không xuất hiện trong mẫu nên chưa đo được.

## 13. Lịch sử phiên bản

| Phiên bản | Ngày | Thay đổi |
|---|---|---|
| v0 | 13/11/2026 | Bản đầu: 19 cờ thiếu trường + `n_missing`, 6 nhóm từ khóa, quy tắc phủ định cho `fee_request`, chuẩn hóa bỏ dấu kèm bảng ánh xạ vị trí, quyết định 1 |
| v0 | 13/11/2026 | Khi cài đặt `risk.py` (#35): ghi rõ quy tắc tách câu ở mục 10 (dấu chấm giữa số, "TP.HCM" không cắt câu). Từ khóa không đổi |
| v0 | 13/11/2026 | Sửa theo review #34: thứ tự chuẩn hóa ở mục 2 (NFKD, bỏ dấu ghép, rồi mới viết thường); cách ghép regex nhiều dòng; `structured=False` ghi là đề xuất; nguồn B10 ghi rõ nhánh. Từ khóa và số liệu mục 12 không đổi |
| v0 | 14/11/2026 | Theo review PR #104: bỏ tham số `structured` (đề xuất chưa được hai người phụ trách đồng ý, chưa có nơi dùng); mục 1 và mục 3 ghi lại; đặt tên `risk.py` theo phiên bản spec. Từ khóa và số liệu không đổi |
| v1 | 13/11/2026 | Sau B6 (#37), chỉ dựa trên train: `_` → dấu cách khi gấp; `doc_original` thêm "<giấy tờ> gốc"; `urgency` thêm "đi làm luôn", "vào làm luôn", "nhận việc luôn", "nhận gấp" (trừ "nhận gấp đôi"); `promise` bỏ `viec nhe`. Số liệu mục 12 cập nhật |
