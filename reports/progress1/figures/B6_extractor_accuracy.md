# B6: Precision và recall của bộ trích xuất `risk.py` (#37)

Mẫu: 50 tin train v2, `train.sample(n=50, random_state=42)`. Giá trị đúng được gán tay theo định nghĩa ở `docs/feature_spec.md` (mục 4–9), theo nghĩa của tin, **trước khi** chạy `risk.py` trên mẫu; bảng gán nhãn không có đầu ra của `risk.py` và không có nhãn tin. Một người gán. Bảng gán nằm ở `data/interim/b6_annotation.csv` (không lên repo).

Đặc trưng được nhị phân hóa: `risk.py` có ít nhất 1 lần khớp thì tính là 1. Precision = TP/(TP+FP), recall = TP/(TP+FN), trong ngoặc là KTC Wilson 95% (%). Mẫu số của precision là số tin `risk.py` bắt, của recall là số tin được gán 1.

## B6a. Đặc trưng từ khóa trên 50 tin

| Đặc trưng | Gán 1 | `risk.py` bắt | TP | FP | FN | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|---|
| `fee_request` | 0 | 0 | 0 | 0 | 0 | – | – |
| `doc_request` | 7 | 7 | 6 | 1 | 1 | 6/7 = 85,7 [48,7; 97,4] | 6/7 = 85,7 [48,7; 97,4] |
| `doc_original` | 2 | 1 | 1 | 0 | 1 | 1/1 = 100,0 [20,7; 100,0] | 1/2 = 50,0 [9,5; 90,5] |
| `offplatform_contact` | 8 | 8 | 8 | 0 | 0 | 8/8 = 100,0 [67,6; 100,0] | 8/8 = 100,0 [67,6; 100,0] |
| `urgency` | 20 | 19 | 19 | 0 | 1 | 19/19 = 100,0 [83,2; 100,0] | 19/20 = 95,0 [76,4; 99,1] |
| `promise` | 2 | 2 | 2 | 0 | 0 | 2/2 = 100,0 [34,2; 100,0] | 2/2 = 100,0 [34,2; 100,0] |

Cờ thiếu trường trên mẫu: 950/950 ô (50 tin × 19 trường) khớp với cột rỗng. Giá trị đúng của cờ này là "trường rỗng", nên đây chỉ là kiểm tra cơ học; so sánh có ý nghĩa ở B6c.

## B6b. Precision theo từng cụm từ khớp (trên mẫu)

Mỗi dòng: số tin mẫu có cụm đó (dạng gấp, không dấu) và trong số đó bao nhiêu tin được gán 1 cho đặc trưng của cụm. Một tin có thể có nhiều cụm.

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

## B6c. Cờ thiếu trường so với nhãn khía cạnh, toàn bộ train

Giá trị đúng: nhãn khía cạnh của ViReCAX bằng `not_mentioned`. Cờ: mọi trường trong cột "Cờ" đều trống (`missing_<field>` = 1). Hai định nghĩa cho mỗi khía cạnh được chọn trước khi chạy. Cột cụm: số cụm tin gần trùng (`cluster_id`) của các tin FP / FN.

| Cờ | Khía cạnh | Số tin `not_mentioned` | Số tin có cờ | TP | FP (cụm) | FN (cụm) | Precision (%) | Recall (%) |
|---|---|---|---|---|---|---|---|---|
| company_name empty | `company_aspect` | 1.085 | 1.119 | 1.066 | 53 (47) | 19 (19) | 1066/1119 = 95,3 [93,9; 96,4] | 1066/1085 = 98,2 [97,3; 98,9] |
| all COMPANY fields empty | `company_aspect` | 1.085 | 0 | 0 | 0 (0) | 1.085 (937) | – | 0/1085 = 0,0 [0,0; 0,4] |
| min_salary and max_salary empty | `other_aspect` | 308 | 933 | 302 | 631 (583) | 6 (6) | 302/933 = 32,4 [29,4; 35,4] | 302/308 = 98,1 [95,8; 99,1] |
| all OTHER fields empty | `other_aspect` | 308 | 44 | 8 | 36 (35) | 300 (258) | 8/44 = 18,2 [9,5; 32,0] | 8/308 = 2,6 [1,3; 5,0] |

## Nhận xét

- **Bảng trên là v1, sau khi bổ sung từ khóa nên lạc quan.** Lần đo đầu với spec v0 (commit `6d27cf2`) trên cùng 50 tin:
  `urgency` recall 16/20 = 80,0%, `promise` precision 2/3, các đặc trưng khác như bảng. Từ khóa v1 được chọn từ chính
  các lỗi của mẫu này (và ngữ cảnh trên train, không xem nhãn tin), nên số v1 trên cùng mẫu không phải ước lượng độc
  lập. Muốn đo v1 công bằng thì cần một mẫu train mới (seed khác), gán tay lại.
- **Các lỗi v0 và cách sửa ở v1** (`docs/feature_spec.md`, mục 13):
  - 4 tin `urgency` bị sót: "\_Nhận việc ngay" (`_` làm gạch đầu dòng nên `\b` không khớp; v1 gấp `_` thành dấu cách),
    "đi làm luôn", "nhận gấp" (v1 thêm) và cụm "nhận ngay" đứng trong một tiêu đề. "nhận ngay" **không** được thêm: trong 8 ngữ cảnh ngẫu
    nhiên của 48 tin train có cụm này, 6 là "nhận ngay hoa hồng / tiền", không phải gấp gáp.
  - 1 tin `promise` khớp nhầm: "làm việc nhé" gấp thành `viec nhe`. v1 bỏ cụm `viec nhe` (giữ `viec nhe luong cao`).
- **Lỗi còn lại ở v1:** `doc_request` khớp "bằng lái xe B2" ở tin tuyển lái xe, nơi bằng lái là điều kiện nghề chứ không
  phải đòi giấy tờ (1 tin); `doc_request` và `doc_original` sót 1 tin ghi "<XXX> gốc", vì tên giấy tờ đã bị tác giả dữ
  liệu che nên không bắt được bằng từ khóa.
- **`fee_request` chưa đo được:** không tin nào trong 50 tin có yêu cầu đóng phí, và `risk.py` cũng không bắt tin nào.
  Với tỉ lệ khớp 1,4% trên train, kỳ vọng chỉ 0,7 tin trong 50 tin. Muốn đo cần đọc riêng các tin `risk.py` bắt
  (120 tin train) để tính precision.
- **Mẫu nhỏ nên KTC rộng:** ví dụ `urgency` precision 19/19 nhưng cận dưới 83,2%; `doc_original`, `promise` chỉ có 2 tin
  được gán 1. Các con số này chỉ cho biết không có lỗi khớp nhầm hàng loạt, chưa đủ để so sánh các đặc trưng với nhau.
- **Cờ thiếu tên công ty gần như trùng nhãn `company_aspect = not_mentioned`:** precision 95,3%, recall 98,2% trên 8.437
  tin train. Định nghĩa "cả nhóm COMPANY trống" không dùng được: trên train `location` và `phone` không tin nào trống,
  `contact_name` chỉ 1 tin, nên cờ này không bao giờ bật.
- **Trống lương không tương ứng với `other_aspect = not_mentioned`:** trong 933 tin trống cả hai trường lương, 600 tin
  được gán `other_aspect = negative`, 302 tin `not_mentioned`, 31 tin `positive`. Vì vậy cờ thiếu lương nên dùng như một
  đặc trưng riêng, không coi là thay thế cho nhãn khía cạnh.
- **Cách gán các ca khó** (để người gán thứ hai kiểm tra): lời kêu gọi "gọi ngay" không tính `urgency`; "đi làm luôn",
  "nhận việc ngay" có tính; mức thu nhập cao kèm điều kiện "nếu làm giỏi" không tính `promise`; "không cọc",
  "không thu phí" là 0 cho `fee_request`.
