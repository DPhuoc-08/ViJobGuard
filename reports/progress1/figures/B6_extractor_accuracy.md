# B6: Precision và recall của bộ trích xuất `risk.py` v1 (#37)

**Người gán (cập nhật theo review ngày 14/11):** hiện cả ba bảng gán (B6a, B6d, B6e) do trợ lý AI Claude gán, chưa có nhãn của người; B6a và B6d sẽ được tính lại từ nhãn của người (Claude là người gán thứ hai). Mẫu đầu (B6e) do Claude gán, chỉ dùng để chọn từ khóa và không gán lại. Chỉ phần do người làm mới được gọi là "gán tay" hoặc "đọc tay".

Giá trị đúng được gán theo định nghĩa ở `docs/feature_spec.md` (mục 4–9), theo nghĩa của tin, **trước khi** chạy `risk.py` trên mẫu; bảng gán nhãn không có đầu ra của `risk.py` và không có nhãn tin. Bảng gán nằm ở `data/interim/` (không lên repo). Đặc trưng được nhị phân hóa: `risk.py` có ít nhất 1 lần khớp thì tính là 1. Precision = TP/(TP+FP), recall = TP/(TP+FN), trong ngoặc là KTC Wilson 95% (%). Mẫu số của precision là số tin `risk.py` bắt, của recall là số tin được gán 1.

## B6a. `risk.py` v1 trên mẫu mới 50 tin (tạm thời: Claude gán, chờ nhãn của người)

Từ khóa v1 đã chốt trước khi lấy mẫu này. Mẫu: `train.sample(n=50, random_state=7)` trên các tin train **không** cùng `cluster_id` với 50 tin của mẫu đầu, nên mẫu không chứa lại một tin đăng lại của mẫu đầu. Mẫu này chưa được dùng để chọn từ khóa. Người gán: Claude (chờ nhãn của người, xem Nhận xét).

| Đặc trưng | Gán 1 | `risk.py` bắt | TP | FP | FN | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|---|
| `fee_request` | 0 | 1 | 0 | 1 | 0 | 0/1 = 0,0 [0,0; 79,3] | – |
| `doc_request` | 9 | 6 | 6 | 0 | 3 | 6/6 = 100,0 [61,0; 100,0] | 6/9 = 66,7 [35,4; 87,9] |
| `doc_original` | 1 | 1 | 1 | 0 | 0 | 1/1 = 100,0 [20,7; 100,0] | 1/1 = 100,0 [20,7; 100,0] |
| `offplatform_contact` | 11 | 12 | 11 | 1 | 0 | 11/12 = 91,7 [64,6; 98,5] | 11/11 = 100,0 [74,1; 100,0] |
| `urgency` | 10 | 9 | 9 | 0 | 1 | 9/9 = 100,0 [70,1; 100,0] | 9/10 = 90,0 [59,6; 98,2] |
| `promise` | 1 | 0 | 0 | 0 | 1 | – | 0/1 = 0,0 [0,0; 79,3] |

## B6b. Precision theo từng cụm từ khớp (mẫu mới)

Mỗi dòng: số tin mẫu có cụm đó (dạng gấp, không dấu) và trong số đó bao nhiêu tin được gán 1 cho đặc trưng của cụm. Một tin có thể có nhiều cụm.

| Đặc trưng | Cụm | Số tin có cụm | Gán 1 |
|---|---|---|---|
| `fee_request` | `dat coc` | 1 | 0 |
| `doc_request` | `cccd` | 3 | 3 |
| `doc_request` | `cmnd` | 2 | 2 |
| `doc_request` | `bang lai` | 1 | 1 |
| `doc_request` | `can cuoc cong dan` | 1 | 1 |
| `doc_original` | `cccd goc` | 1 | 1 |
| `offplatform_contact` | `zalo` | 10 | 9 |
| `offplatform_contact` | `inbox` | 2 | 2 |
| `offplatform_contact` | `ib` | 1 | 1 |
| `offplatform_contact` | `ket ban` | 1 | 1 |
| `urgency` | `di lam ngay` | 7 | 7 |
| `urgency` | `can gap` | 2 | 2 |
| `urgency` | `nhan viec ngay` | 2 | 2 |
| `urgency` | `tuyen gap` | 2 | 2 |

## B6c. Cờ thiếu trường so với nhãn khía cạnh, toàn bộ train

Giá trị đúng: nhãn khía cạnh của ViReCAX bằng `not_mentioned`. Cờ: mọi trường trong cột "Cờ" đều trống (`missing_<field>` = 1). Hai định nghĩa cho mỗi khía cạnh được chọn trước khi chạy. Cột cụm: số cụm tin gần trùng (`cluster_id`) của các tin FP / FN.

| Cờ | Khía cạnh | Số tin `not_mentioned` | Số tin có cờ | TP | FP (cụm) | FN (cụm) | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|---|---|
| company_name empty | `company_aspect` | 1.085 | 1.119 | 1.066 | 53 (47) | 19 (19) | 1066/1119 = 95,3 [93,9; 96,4] | 1066/1085 = 98,2 [97,3; 98,9] |
| all COMPANY fields empty | `company_aspect` | 1.085 | 0 | 0 | 0 (0) | 1.085 (937) | – | 0/1085 = 0,0 [0,0; 0,4] |
| min_salary and max_salary empty | `other_aspect` | 308 | 933 | 302 | 631 (583) | 6 (6) | 302/933 = 32,4 [29,4; 35,4] | 302/308 = 98,1 [95,8; 99,1] |
| all OTHER fields empty | `other_aspect` | 308 | 44 | 8 | 36 (35) | 300 (258) | 8/44 = 18,2 [9,5; 32,0] | 8/308 = 2,6 [1,3; 5,0] |

## B6d. Precision của đặc trưng hiếm (đọc các tin `risk.py` v1 bắt; hiện do Claude đọc, chờ người đọc)

Với mỗi đặc trưng: 30 tin train ngẫu nhiên (seed 42) trong số các tin `risk.py` v1 bắt (lấy hết nếu ít hơn), đọc câu quanh lần khớp đầu tiên và quyết định đó có đúng là tín hiệu của đặc trưng hay không. Recall của ba đặc trưng này **chưa đo được**: tin thật sự có đặc trưng là rất ít (tỉ lệ khớp trên train từ 1,2% đến 2,7%), nên một mẫu 50 tin ngẫu nhiên chỉ chứa vài tin và đo recall cần đọc cả tập train.

| Đặc trưng | Số tin train bị bắt | Số tin đã đọc | Đúng | Precision (%) |
|---|---|---|---|---|
| `fee_request` | 120 | 30 | 2 | 2/30 = 6,7 [1,8; 21,3] |
| `doc_original` | 232 | 30 | 29 | 29/30 = 96,7 [83,3; 99,4] |
| `promise` | 103 | 30 | 26 | 26/30 = 86,7 [70,3; 94,7] |

## B6e. Lần đo dùng để sửa từ khóa: mẫu đầu 50 tin (v1 chạy lại, lạc quan)

Mẫu `train.sample(n=50, random_state=42)`. Từ khóa v1 được chọn từ chính các lỗi của mẫu này, nên bảng dưới **không phải ước lượng độc lập**; chỉ giữ lại để so với số v0 ở phần Nhận xét.

| Đặc trưng | Gán 1 | `risk.py` bắt | TP | FP | FN | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|---|
| `fee_request` | 0 | 0 | 0 | 0 | 0 | – | – |
| `doc_request` | 7 | 7 | 6 | 1 | 1 | 6/7 = 85,7 [48,7; 97,4] | 6/7 = 85,7 [48,7; 97,4] |
| `doc_original` | 2 | 1 | 1 | 0 | 1 | 1/1 = 100,0 [20,7; 100,0] | 1/2 = 50,0 [9,5; 90,5] |
| `offplatform_contact` | 8 | 8 | 8 | 0 | 0 | 8/8 = 100,0 [67,6; 100,0] | 8/8 = 100,0 [67,6; 100,0] |
| `urgency` | 20 | 19 | 19 | 0 | 1 | 19/19 = 100,0 [83,2; 100,0] | 19/20 = 95,0 [76,4; 99,1] |
| `promise` | 2 | 2 | 2 | 0 | 0 | 2/2 = 100,0 [34,2; 100,0] | 2/2 = 100,0 [34,2; 100,0] |

Cờ thiếu trường trên mẫu: 950/950 ô (50 tin × 19 trường) khớp với cột rỗng. Giá trị đúng của cờ này là "trường rỗng", nên đây chỉ là kiểm tra cơ học; so sánh có ý nghĩa ở B6c.

| Đặc trưng | Cụm | Số tin có cụm | Gán 1 |
|---|---|---|---|
| `doc_request` | `cmnd` | 4 | 4 |
| `doc_request` | `cccd` | 2 | 2 |
| `doc_request` | `so ho khau` | 2 | 2 |
| `doc_request` | `bang lai xe` | 1 | 0 |
| `doc_original` | `ban goc` | 1 | 1 |
| `offplatform_contact` | `zalo` | 8 | 8 |
| `offplatform_contact` | `inbox` | 2 | 2 |
| `urgency` | `tuyen gap` | 7 | 7 |
| `urgency` | `nhan viec ngay` | 6 | 6 |
| `urgency` | `di lam ngay` | 5 | 5 |
| `urgency` | `can gap` | 3 | 3 |
| `urgency` | `lam ngay` | 2 | 2 |
| `urgency` | `di lam luon` | 1 | 1 |
| `urgency` | `nhan gap` | 1 | 1 |
| `promise` | `thu nhap khong gioi han` | 1 | 1 |
| `promise` | `thu nhap thu dong` | 1 | 1 |

## Nhận xét

- **B6a là số tạm thời của v1 trên mẫu mới, 50 tin, do Claude gán; số chính thức sẽ tính từ nhãn của người.** Từ khóa v1 đã chốt trước khi lấy mẫu và không đổi sau khi
  gán. Kết quả: `urgency` precision 9/9, recall 9/10; `doc_request` precision 6/6, recall 6/9; `offplatform_contact`
  precision 11/12, recall 11/11; `doc_original` 1/1 và 1/1; `fee_request` và `promise` chưa đo được (xem dưới). Mẫu 50
  tin chỉ có 1 đến 11 tin được gán 1 cho mỗi đặc trưng nên KTC rất rộng (ví dụ `urgency` recall 9/10 có cận dưới
  59,6%); các số này cho biết không có lỗi hàng loạt, chưa đủ để so sánh các đặc trưng với nhau.
- **Lỗi ở mẫu mới (7 ô trên 300):**
  - 3 tin `doc_request` bị sót vì tên giấy tờ bị tác giả dữ liệu che thành `<XXX>` ("có <XXX> nhận việc đi làm
    trước, hồ sơ bổ sung sau"). Giá trị đúng được gán theo nghĩa của câu mẫu; từ khóa không thể bắt các tin này, đây
    là giới hạn của dữ liệu, không phải lỗi từ khóa.
  - 1 tin `urgency` bị sót: "Tuyển nhân viên kinh doanh Làm Việc Ngay" (v1 có "làm ngay" nhưng không có "làm việc
    ngay").
  - 1 tin `offplatform_contact` khớp nhầm: "biết sử dụng zalo" là yêu cầu kỹ năng của người giúp việc, không phải
    kênh liên hệ.
  - 1 tin `fee_request` khớp nhầm: "đặt cọc" là tiền đặt cọc của ca trước trong bàn giao ca lễ tân.
- **`fee_request` precision rất thấp: 2/30 = 6,7% [1,8; 21,3] (B6d).** 28 tin khớp nhầm, đếm tay theo nguyên nhân:
  - 17 tin là câu phủ định mà bộ phủ định của spec mục 4 không bắt: "ko thu phí" ("ko" không có trong danh sách phủ
    định `khong|mien|free|chua|0d`), "không qua trung gian thu phí", "không nhận bất kỳ lệ phí nào" (từ phủ định cách
    cụm hơn 12 ký tự), "ko mất phí".
  - 11 tin là tiền của người khác hoặc không phải khoản người xin việc phải trả: "đặt cọc" của khách mua nhà hoặc thưởng khi khách đặt cọc (6),
    "thu phí bảo hiểm" và "nộp tiền phí sửa chữa" là việc của nhân viên (2), "lệ phí hải quan", "phí đào tạo" (phụ
    cấp cho nhân viên), "trả phí nhanh" (hoa hồng).
  - 2 tin đúng: ký quỹ 1 triệu để vào làm, và nộp phí tuyển dụng của kỳ thi tuyển công chức.
  Đề xuất (chưa áp dụng, chờ Phước quyết định vì đổi từ khóa thì phải đo lại trên một mẫu mới và chạy lại H5, #39):
  thêm "ko" và "kg" vào danh sách phủ định, nới khoảng cách phủ định lên khoảng 25 ký tự, bỏ "đặt cọc" khi đứng sau
  "khách hàng"/"hoàn tất thủ tục"/"thưởng". Cho đến khi đó, các kết luận về `fee_request` trong H5 (không khác biệt
  giữa các nhãn, V = 0,03) mô tả một đặc trưng phần lớn là nhiễu.
- **`doc_original` precision 29/30 = 96,7% [83,3; 99,4], nhưng chỉ đúng với nghĩa "đòi có bản gốc".** 29 tin viết "có
  CMND/CCCD gốc" như một điều kiện nhận việc; 1 tin chỉ xin ảnh chụp bản gốc. Không tin nào trong 30 tin nói công ty
  giữ lại giấy tờ gốc (tín hiệu rủi ro thật sự, spec mục 6). Vì vậy kết luận "doc_original gần như chỉ ở WARNING" của
  H5 nên được hiểu là "yêu cầu mang giấy tờ gốc", không phải "giữ giấy tờ".
- **`promise` precision 26/30 = 86,7% [70,3; 94,7].** 4 tin sai: "đam mê làm giàu" và "làm giàu bằng đôi chân" là yêu
  cầu ứng viên, không phải lời hứa; hai tin "thu nhập không giới hạn" có điều kiện rõ ràng ("khi vượt KPI", "nếu chào
  được shop"). Cụm "thu nhập không giới hạn" chiếm 21 trong 30 tin.
  Mẫu mới có 1 tin gán 1 mà `risk.py` không bắt ("thêm doanh số ko giới hạn", ca giáp ranh), nên recall chỉ ghi
  1 tin bị sót trên 1 tin, không có ý nghĩa.
- **Recall của `fee_request`, `doc_original`, `promise` chưa đo được:** mẫu mới có 0, 1 và 1 tin được gán 1. Muốn đo cần
  đọc cả tập train để tìm tin có đặc trưng mà `risk.py` không bắt, ngoài phạm vi issue này.
- **Người gán:** cả ba bảng (mẫu đầu, mẫu mới, B6d) hiện do trợ lý AI Claude gán, theo yêu cầu của Hiệp, trước khi xem đầu
  ra của `risk.py` và nhãn tin (bảng gán không chứa hai thứ đó). Theo review ngày 14/11 của Phước, người sẽ gán lại mẫu mới (50 tin) và đọc lại 90 tin của B6d mà không xem nhãn của Claude; B6a và B6d được tính lại từ nhãn đó, kèm độ đồng thuận với Claude. Việc này chưa xong. Cách gán các ca khó: "đi làm
  ngay", "nhận việc ngay", "cần gấp" tính `urgency`; lời kêu gọi "gọi ngay", "đăng ký ngay" không tính; yêu cầu bằng lái
  trong tin tuyển lái xe là điều kiện nghề nên `doc_request` = 0; tên giấy tờ bị che `<XXX>` đọc theo nghĩa câu; hoa hồng
  bằng số cụ thể (ví dụ "40 đến 60 triệu/giao dịch") không tính `promise`, nhưng "thu nhập không giới hạn" tính, trừ khi
  có điều kiện rõ ràng; link Google Form không tính `offplatform_contact` (spec chỉ liệt kê kênh nhắn tin).
- **Lần đo dùng để sửa từ khóa (B6e).** Số v0 đo độc lập trên mẫu đầu với spec v0 (commit `6d27cf2`): `urgency` recall
  16/20 = 80,0%, `promise` precision 2/3, các đặc trưng khác như bảng B6e. Từ khóa v1 được chọn từ các lỗi của mẫu này
  (và ngữ cảnh trên train, không xem nhãn tin), nên bảng B6e không phải ước lượng độc lập.
  - Lỗi v0 và cách sửa ở v1 (`docs/feature_spec.md`, mục 13): 4 tin `urgency` bị sót ("\_Nhận việc ngay" vì `_` làm
    gạch đầu dòng nên v1 gấp `_` thành dấu cách; "đi làm luôn", "nhận gấp"; cụm "nhận ngay" trong tiêu đề, không thêm
    vì 6 trong 8 ngữ cảnh ngẫu nhiên của 48 tin là "nhận ngay hoa hồng / tiền"); 1 tin `promise` khớp nhầm "làm việc
    nhé" (v1 bỏ `viec nhe`).
  - `fee_request` không đo được trên mẫu đầu: 0 tin gán 1 và `risk.py` cũng không bắt tin nào.
- **Cờ thiếu tên công ty gần như trùng nhãn `company_aspect = not_mentioned` (B6c):** precision 95,3%, recall 98,2% trên
  8.437 tin train. Định nghĩa "cả nhóm COMPANY trống" không dùng được: trên train `location` và `phone` không tin nào
  trống, `contact_name` chỉ 1 tin, nên cờ này không bao giờ bật.
- **Trống lương không tương ứng với `other_aspect = not_mentioned`:** trong 933 tin trống cả hai trường lương, 600 tin
  được gán `other_aspect = negative`, 302 tin `not_mentioned`, 31 tin `positive`. Vì vậy cờ thiếu lương nên dùng như một
  đặc trưng riêng, không coi là thay thế cho nhãn khía cạnh.
