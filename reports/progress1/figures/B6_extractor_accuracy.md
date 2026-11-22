# B6: Precision và recall của bộ trích xuất `risk.py` v1 (#37)

**Người gán (cập nhật theo review ngày 14/11):** hiện cả ba bảng gán (B6a, B6d, B6e) do trợ lý AI Claude gán, chưa có nhãn của người; B6a và B6d sẽ được tính lại từ nhãn của người (Claude là người gán thứ hai). Mẫu đầu (B6e) do Claude gán, chỉ dùng để chọn từ khóa và không gán lại. Chỉ phần do người làm mới được gọi là "gán tay" hoặc "đọc tay".

**Kiểm lại bởi người (cập nhật 22/11):** B6a và B6d dưới đây là nhãn của Claude lượt 2 đã được Hiệp đọc lại toàn bộ (mục B6g). Hiệp có nhãn Claude trước mắt nên đây không phải gán mù và không phải độ đồng thuận độc lập giữa hai người; chờ Phước quyết định có dùng làm số chính thức không.

**Lượt gán thứ hai (cập nhật 20/11):** B6a và B6d dưới đây là số của lượt gán thứ hai, do Claude làm theo yêu cầu của Hiệp (Hiệp cho biết đã hỏi chủ issue), không xem lượt đầu và không xem đầu ra của `risk.py` trên mẫu. Đây vẫn chưa phải nhãn của người; B6f so hai lượt. Nếu người gán lại sau này thì thay các số này.

Giá trị đúng được gán theo định nghĩa ở `docs/feature_spec.md` (mục 4–9), theo nghĩa của tin, **trước khi** chạy `risk.py` trên mẫu; bảng gán nhãn không có đầu ra của `risk.py` và không có nhãn tin. Bảng gán nằm ở `data/interim/` (không lên repo). Đặc trưng được nhị phân hóa: `risk.py` có ít nhất 1 lần khớp thì tính là 1. Precision = TP/(TP+FP), recall = TP/(TP+FN), trong ngoặc là KTC Wilson 95% (%). Mẫu số của precision là số tin `risk.py` bắt, của recall là số tin được gán 1.

## B6a. `risk.py` v1 trên mẫu mới 50 tin (Claude gán lần 2, Hiệp kiểm lại 22/11; không phải gán mù)

Từ khóa v1 đã chốt trước khi lấy mẫu này. Mẫu: `train.sample(n=50, random_state=7)` trên các tin train **không** cùng `cluster_id` với 50 tin của mẫu đầu, nên mẫu không chứa lại một tin đăng lại của mẫu đầu. Mẫu này chưa được dùng để chọn từ khóa. Người gán: Claude lần 2, Hiệp kiểm lại (không gán mù, xem Nhận xét).

| Đặc trưng | Gán 1 | `risk.py` bắt | TP | FP | FN | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|---|
| `fee_request` | 0 | 1 | 0 | 1 | 0 | 0/1 = 0,0 [0,0; 79,3] | – |
| `doc_request` | 6 | 6 | 6 | 0 | 0 | 6/6 = 100,0 [61,0; 100,0] | 6/6 = 100,0 [61,0; 100,0] |
| `doc_original` | 1 | 1 | 1 | 0 | 0 | 1/1 = 100,0 [20,7; 100,0] | 1/1 = 100,0 [20,7; 100,0] |
| `offplatform_contact` | 11 | 12 | 11 | 1 | 0 | 11/12 = 91,7 [64,6; 98,5] | 11/11 = 100,0 [74,1; 100,0] |
| `urgency` | 9 | 9 | 8 | 1 | 1 | 8/9 = 88,9 [56,5; 98,0] | 8/9 = 88,9 [56,5; 98,0] |
| `promise` | 4 | 0 | 0 | 0 | 4 | – | 0/4 = 0,0 [0,0; 49,0] |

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
| `urgency` | `nhan viec ngay` | 2 | 1 |
| `urgency` | `tuyen gap` | 2 | 2 |

## B6c. Cờ thiếu trường so với nhãn khía cạnh, toàn bộ train

Giá trị đúng: nhãn khía cạnh của ViReCAX bằng `not_mentioned`. Cờ: mọi trường trong cột "Cờ" đều trống (`missing_<field>` = 1). Hai định nghĩa cho mỗi khía cạnh được chọn trước khi chạy. Cột cụm: số cụm tin gần trùng (`cluster_id`) của các tin FP / FN.

| Cờ | Khía cạnh | Số tin `not_mentioned` | Số tin có cờ | TP | FP (cụm) | FN (cụm) | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|---|---|
| company_name empty | `company_aspect` | 1.085 | 1.119 | 1.066 | 53 (47) | 19 (19) | 1066/1119 = 95,3 [93,9; 96,4] | 1066/1085 = 98,2 [97,3; 98,9] |
| all COMPANY fields empty | `company_aspect` | 1.085 | 0 | 0 | 0 (0) | 1.085 (937) | – | 0/1085 = 0,0 [0,0; 0,4] |
| min_salary and max_salary empty | `other_aspect` | 308 | 933 | 302 | 631 (583) | 6 (6) | 302/933 = 32,4 [29,4; 35,4] | 302/308 = 98,1 [95,8; 99,1] |
| all OTHER fields empty | `other_aspect` | 308 | 44 | 8 | 36 (35) | 300 (258) | 8/44 = 18,2 [9,5; 32,0] | 8/308 = 2,6 [1,3; 5,0] |

## B6d. Precision của đặc trưng hiếm (đọc các tin `risk.py` v1 bắt; Claude gán lần 2, Hiệp kiểm lại 22/11; không phải gán mù)

Với mỗi đặc trưng: 30 tin train ngẫu nhiên (seed 42) trong số các tin `risk.py` v1 bắt (lấy hết nếu ít hơn), đọc câu quanh lần khớp đầu tiên và quyết định đó có đúng là tín hiệu của đặc trưng hay không. Recall của ba đặc trưng này **chưa đo được**: tin thật sự có đặc trưng là rất ít (tỉ lệ khớp trên train từ 1,2% đến 2,7%), nên một mẫu 50 tin ngẫu nhiên chỉ chứa vài tin và đo recall cần đọc cả tập train.

| Đặc trưng | Số tin train bị bắt | Số tin đã đọc | Đúng | Precision (%) |
|---|---|---|---|---|
| `fee_request` | 120 | 30 | 3 | 3/30 = 10,0 [3,5; 25,6] |
| `doc_original` | 232 | 30 | 29 | 29/30 = 96,7 [83,3; 99,4] |
| `promise` | 103 | 30 | 28 | 28/30 = 93,3 [78,7; 98,2] |

## B6f. Độ đồng thuận giữa hai lượt gán của Claude

Lượt 1 và lượt 2 do cùng một mô hình gán, lượt 2 không xem lượt 1, nên đây chỉ cho biết cách gán có ổn định không, không thay được độ đồng thuận giữa hai người. Kappa là Cohen's kappa ("–" khi cả hai lượt gán toàn một giá trị). Cột "Tin lệch" là số thứ tự trong bảng.

| Mẫu mới | Giống nhau | Kappa | Tin lệch |
|---|---|---|---|
| `fee_request` | 50/50 | – | – |
| `doc_request` | 47/50 | 0,77 | 1, 8, 16 |
| `doc_original` | 50/50 | 1,00 | – |
| `offplatform_contact` | 50/50 | 1,00 | – |
| `urgency` | 49/50 | 0,94 | 3 |
| `promise` | 47/50 | 0,38 | 22, 44, 45 |

| B6d | Lượt 1 đúng | Lượt 2 đúng | Giống nhau | Dòng lệch (số thứ tự từ 0) |
|---|---|---|---|---|
| `fee_request` | 2/30 | 2/30 | 30/30 | – |
| `doc_original` | 29/30 | 29/30 | 30/30 | – |
| `promise` | 26/30 | 28/30 | 28/30 | 67, 80 |

## B6g. Hiệp kiểm lại nhãn của Claude lượt 2 (22/11)

Hiệp đọc lại nhãn Claude lượt 2 của mẫu mới (50 tin × 6 đặc trưng) và của B6d (90 tin), có nhãn Claude trước mắt, không gán mù. Bảng dưới là số nhãn bị sửa; B6a và B6d ở trên đã tính sau khi sửa.

- Mẫu mới: sửa 0/300 nhãn.
- B6d `fee_request`: sửa 1/30 (dòng số thứ tự từ 0: 1).
- B6d `doc_original`: sửa 0/30 (dòng số thứ tự từ 0: –).
- B6d `promise`: sửa 0/30 (dòng số thứ tự từ 0: –).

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

- **B6a là số của v1 trên mẫu mới, 50 tin, do Claude gán lần 2 (không xem lần 1); chưa phải nhãn của người.** Từ khóa v1 đã chốt trước khi lấy mẫu và không đổi sau khi
  gán. Kết quả: `urgency` precision 8/9, recall 8/9; `doc_request` precision 6/6, recall 6/6; `offplatform_contact`
  precision 11/12, recall 11/11; `doc_original` 1/1 và 1/1; `fee_request` chưa đo được (0 tin gán 1); `promise` recall 0/4
  (xem dưới). Mẫu 50 tin chỉ có 1 đến 11 tin được gán 1 cho mỗi đặc trưng nên KTC rất rộng (ví dụ `urgency` precision
  8/9 có cận dưới 56,5%); các số này cho biết không có lỗi hàng loạt ở ba đặc trưng có nhiều tin, chưa đủ để so sánh các đặc trưng với nhau.
- **Lỗi ở mẫu mới (8 ô trên 300):**
  - 4 tin `promise` bị sót vì không có từ khóa nào bắt lời hứa thu nhập cao dạng khác: "Hoa Hồng 3% (40-60 triệu) + Thưởng
    nóng (2-4 chỉ vàng)", "thêm doanh số ko giới hạn", "chế độ đãi ngộ hậu hĩnh" kèm lương 50 đến 70 triệu, "hoa hồng 40-80
    triệu/giao dịch" kèm "không yêu cầu kinh nghiệm". Lượt gán đầu chỉ gán 1 cho tin thứ hai trong bốn tin này; xem B6f.
  - 1 tin `urgency` bị sót: "Tuyển nhân viên kinh doanh Làm Việc Ngay" (v1 có "làm ngay" nhưng không có "làm việc
    ngay").
  - 1 tin `urgency` khớp nhầm: "Ưu tiên những bạn có thể nhận việc ngay" là điều kiện sẵn sàng đi làm, không ép người
    xin việc (lượt gán đầu gán 1 cho tin này).
  - 1 tin `offplatform_contact` khớp nhầm: "biết sử dụng zalo" là yêu cầu kỹ năng của người giúp việc, không phải
    kênh liên hệ.
  - 1 tin `fee_request` khớp nhầm: "đặt cọc" là tiền đặt cọc của ca trước trong bàn giao ca lễ tân.
  - `doc_request` không có lỗi ở lượt này. Lượt đầu gán 1 cho 3 tin chỉ có "có <XXX> nhận việc" (tên giấy tờ bị che); lượt
    này không gán vì không xác định được giấy tờ nào.
- **`fee_request` precision rất thấp: 3/30 = 10,0% [3,5; 25,6] (B6d, sau khi Hiệp kiểm lại).** 27 tin khớp nhầm, đếm tay theo nguyên nhân:
  - 16 tin là câu phủ định mà bộ phủ định của spec mục 4 không bắt: "ko thu phí" ("ko" không có trong danh sách phủ
    định `khong|mien|free|chua|0d`), "không qua trung gian thu phí", "không nhận bất kỳ lệ phí nào" (từ phủ định cách
    cụm hơn 12 ký tự), "ko mất phí".
  - 11 tin là tiền của người khác hoặc không phải khoản người xin việc phải trả: "đặt cọc" của khách mua nhà hoặc thưởng khi khách đặt cọc (6),
    "thu phí bảo hiểm" và "nộp tiền phí sửa chữa" là việc của nhân viên (2), "lệ phí hải quan", "phí đào tạo" (phụ
    cấp cho nhân viên), "trả phí nhanh" (hoa hồng).
  - 3 tin đúng: ký quỹ 1 triệu để vào làm, nộp phí tuyển dụng của kỳ thi tuyển công chức, và 1 tin "Tuyển dụng ko thu phí" mà Hiệp đánh là đúng khi kiểm lại (Claude đánh 0 vì đây là câu phủ định); đây là nhãn Hiệp sửa duy nhất, xem B6g.
  Đề xuất (chưa áp dụng, chờ Phước quyết định vì đổi từ khóa thì phải đo lại trên một mẫu mới và chạy lại H5, #39):
  thêm "ko" và "kg" vào danh sách phủ định, nới khoảng cách phủ định lên khoảng 25 ký tự, bỏ "đặt cọc" khi đứng sau
  "khách hàng"/"hoàn tất thủ tục"/"thưởng". Cho đến khi đó, các kết luận về `fee_request` trong H5 (không khác biệt
  giữa các nhãn, V = 0,03) mô tả một đặc trưng phần lớn là nhiễu.
- **`doc_original` precision 29/30 = 96,7% [83,3; 99,4], nhưng chỉ đúng với nghĩa "đòi có bản gốc".** 29 tin viết "có
  CMND/CCCD gốc" như một điều kiện nhận việc; 1 tin chỉ xin ảnh chụp bản gốc. Không tin nào trong 30 tin nói công ty
  giữ lại giấy tờ gốc (tín hiệu rủi ro thật sự, spec mục 6). Vì vậy kết luận "doc_original gần như chỉ ở WARNING" của
  H5 nên được hiểu là "yêu cầu mang giấy tờ gốc", không phải "giữ giấy tờ".
- **`promise` precision 28/30 = 93,3% [78,7; 98,2].** 2 tin sai: "đam mê làm giàu" và "làm giàu bằng đôi chân" là yêu
  cầu ứng viên, không phải lời hứa. Hai tin có "thu nhập không giới hạn" kèm điều kiện ("khi vượt KPI", "nếu chào được
  shop") lượt này tính đúng (cụm vẫn là lời quảng cáo thu nhập); lượt đầu tính sai, nên số lượt đầu là 26/30. Cụm
  "thu nhập không giới hạn" chiếm 21 trong 30 tin.
  Mẫu mới có 4 tin gán 1 mà `risk.py` không bắt (xem lỗi ở mẫu mới), nên recall là 0/4 [0,0; 49,0]; chỉ 4 tin nên
  chưa kết luận được, nhưng cho thấy nhóm này bắt hẹp: lời hứa chủ yếu thông qua hoa hồng và thưởng bằng số.
- **Recall của `fee_request`, `doc_original`, `promise` chưa đo được:** mẫu mới có 0, 1 và 4 tin được gán 1 (với `promise` đã đo được 0/4, xem trên). Muốn đo cần
  đọc cả tập train để tìm tin có đặc trưng mà `risk.py` không bắt, ngoài phạm vi issue này.
- **Người gán:** cả ba bảng (mẫu đầu, mẫu mới, B6d) đều do trợ lý AI Claude gán, trước khi xem đầu ra của `risk.py` và nhãn tin (bảng
  gán không chứa hai thứ đó). Mẫu đầu gán một lần. Mẫu mới (50 tin) và B6d (90 tin) gán hai lượt: lượt 1 ngày 13–14/11;
  lượt 2 ngày 20/11, theo yêu cầu của Hiệp (Hiệp cho biết đã hỏi chủ issue), Claude gán lại mà không xem lượt 1.
  Ngày 22/11 Hiệp đọc lại toàn bộ nhãn lượt 2 (50 tin mẫu mới và 90 tin B6d) khi có nhãn Claude trước mắt, nên không mù, và sửa 1/140 nhãn (B6g); B6a và B6d hiện là số sau khi kiểm. Chờ Phước quyết định có nhận làm số chính thức không. Theo review ngày 14/11 của Phước thì người gán lại; việc này **chưa xong**, nên
  chưa có nhãn của người và không được gọi các số này là "gán tay". Nếu người gán sau này thì thay B6a, B6d.
- **Độ đồng thuận giữa hai lượt (B6f).** Mẫu mới: `fee_request`, `doc_original`, `offplatform_contact` đồng ý 50/50;
  `urgency` 49/50 (kappa 0,94); `doc_request` 47/50 (kappa 0,77); `promise` 47/50 nhưng kappa chỉ 0,38 vì cả hai lượt
  chỉ gán 1 cho vài tin. B6d: `fee_request` và `doc_original` đồng ý 30/30, `promise` 28/30. Nguyên nhân các tin lệch:
  - `doc_request` (3 tin): tên giấy tờ bị che `<XXX>`; lượt 1 đọc theo nghĩa câu, lượt 2 không gán vì không biết giấy tờ nào.
  - `urgency` (1 tin): "Ưu tiên những bạn có thể nhận việc ngay"; lượt 1 gán 1, lượt 2 gán 0 (điều kiện sẵn sàng).
  - `promise` (3 tin mẫu mới, 2 tin B6d): hoa hồng, thưởng bằng số cụ thể và "thu nhập không giới hạn" kèm điều kiện.
    Lượt 1 không tính hoa hồng bằng số; lượt 2 tính khi tin dùng giọng quảng cáo thu nhập cao. Spec mục 9 chưa chốt
    ranh giới này; nếu đưa các tin loại này vào `promise` thì phải bổ sung từ khóa v2 và đo lại trên mẫu mới.
  Cách gán các ca khó: "đi làm
  ngay", "nhận việc ngay" (lời kêu gọi đi làm) và "cần gấp" tính `urgency`; lời kêu gọi "gọi ngay", "đăng ký ngay" không tính; yêu cầu bằng lái
  trong tin tuyển lái xe là điều kiện nghề nên `doc_request` = 0; tên giấy tờ bị che `<XXX>` ở lượt 2 không tính; link Google Form
  không tính `offplatform_contact` (spec chỉ liệt kê kênh nhắn tin).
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
