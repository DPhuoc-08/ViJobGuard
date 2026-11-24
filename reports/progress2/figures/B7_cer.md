# B7: CER by image type

CER (%) after content normalization on both sides (NFC; decorative symbols and leading bullets removed; dash variants and whitespace normalized). Mean and median are over images; corpus CER is total edits / total reference characters of the group. Order-free char error compares the multisets of characters (spaces ignored), so line or column order does not count.

| image type | pipeline | images | reference chars | mean CER % | median CER % | corpus CER % | corpus CER without diacritics % | order-free char error % |
|---|---|---|---|---|---|---|---|---|
| synthetic_clean | vietocr:vgg_transformer | 141 | 99016 | 7.36 | 6.77 | 7.48 | 7.17 | 6.32 |
| synthetic_noisy | vietocr:vgg_transformer | 141 | 99016 | 15.56 | 8.5 | 16.99 | 16.56 | 15.79 |
| real | vietocr:vgg_transformer | 300 | 594010 | 32.36 | 31.22 | 37.4 | 36.47 | 4.57 |

Registered comparisons, corpus CER difference with a 95% bootstrap CI (1,000 resamples, seed 42; all pages of a source post are resampled together):

| registry code | comparison | difference (CER points) | 95% CI | resampling |
|---|---|---|---|---|
| B7-a | synthetic_noisy − synthetic_clean | 9.51 | [+6.11; +13.24] | paired by source post |
| B7-b | real − synthetic_clean | 29.92 | [+27.42; +32.25] | independent, by source post / image |

| noisy pages by rotation angle | pages | corpus CER % | median CER % | pages with CER > 30% |
|---|---|---|---|---|
| 1.0–1.5° | 30 | 8.23 | 8.35 | 0 |
| 1.5–2.0° | 34 | 7.67 | 7.0 | 0 |
| 2.0–2.5° | 35 | 9.16 | 6.66 | 0 |
| 2.5–3.0° | 42 | 35.87 | 25.78 | 20 |

Runs:
- `20261112T073342_094944Z`: 282 images, 0 without reference text; paddleocr 3.7.0, vietocr 0.3.13
- `20261123T134033_006383Z`: 300 images, 0 without reference text; paddleocr 3.7.0, vietocr 0.3.13

Registration commit: `33efd46` (`B7-300`).

Image types per run:
- `20261112T073342_094944Z`: `synthetic_clean` (141), `synthetic_noisy` (141)
- `20261123T134033_006383Z`: `real` (300)

## Ví dụ lỗi tiêu biểu

| Loại lỗi | Ảnh | Văn bản chuẩn | OCR đọc | Số lần |
|---|---|---|---|---:|
| Mất dấu thanh (hỏi) | ảnh thật (`real_010`, `real_011`, `real_013`) | `TUYỂN DỤNG` | `TUYÊN DỤNG` | 4 trên ảnh thật |
| Sai dấu thanh (hỏi thành huyền) | ảnh thật (`real_181`) | `Lương tối thiểu` | `Lương tối thiều` | 1 trên ảnh thật |
| Đọc sai thành số | ảnh thật (`real_003`, banner khuyến mãi) | `Áp code #500EXTRA` | `Áp code 4500EXTRA` | 1 trên ảnh thật |
| Ký tự ngoài từ điển (`₫`) | ảnh thật (`real_172` và 4 ảnh khác) | `20m-28m ₫/month` | `20m-28m đ/month` | 9 trên ảnh thật |

Ví dụ chỉ chép đoạn ngắn có lỗi; các dòng này không chứa tên người hay số điện thoại.

## Nhận xét

- Kết quả chấm theo **CER sau chuẩn hóa nội dung (NFC + bỏ ký hiệu/marker + chuẩn hóa gạch và khoảng trắng)** cố định cấu hình `PP-OCRv5_mobile_det + VietOCR vgg_transformer` (#41), không chỉnh pipeline hay ngưỡng dựa trên kết quả test.
- Giả thuyết đăng ký trước (`B7-300`, commit `33efd46`) được xác nhận: CER trên `300` ảnh thật (trung bình `32,36%`, trung vị `31,22%`, corpus `37,40%`, bỏ dấu `36,47%`) cao hơn rõ rệt so với ảnh dựng sạch từ lượt `20261112T073342_094944Z` (trung bình `7,36%`, trung vị `6,77%`, corpus `7,48%`; hiệu `B7-b`: `+29,92` điểm CER, KTC 95% bootstrap `[+27,42; +32,25]`, không chứa `0`) và ảnh dựng nhiễu (corpus `16,99%`; hiệu `B7-a`: `+9,51` điểm `[+6,11; +13,24]`). Ảnh dựng "sạch" hơn ảnh chụp thật (một cột chữ, font chuẩn, không có giao diện xung quanh), nên CER trên ảnh dựng chỉ là **cận dưới** của lỗi trên ảnh thật.
- Phần lớn CER trên ảnh thật đến từ **thứ tự đọc nhiều cột**, không phải đọc sai chữ: nếu bỏ qua thứ tự ký tự (`order-free char error`), sai số trên cả `300` ảnh thật chỉ còn **`4,57%`** (thấp hơn ảnh dựng sạch `6,32%` và ảnh dựng nhiễu `15,79%`). Phân tách theo nguồn ảnh: `228` ảnh website tuyển dụng (thường có nhiều cột) cho corpus CER `42,34%` (trung bình `39,66%`, trung vị `40,75%`) nhưng sai số không tính thứ tự chỉ là `4,03%` và chiếm `117/118` ảnh thật có CER trên `40%`; ngược lại, `72` ảnh Facebook một cột chỉ có corpus CER `12,00%` (trung bình `9,22%`, trung vị `5,95%`, không tính thứ tự `7,36%`). Khối `30` ảnh đầu (`real_001`–`real_030`) khớp lượt BC1 (`24,81%` corpus CER), còn `270` ảnh sau (`real_031`–`real_300`) có `205/270` ảnh website nên kéo corpus CER chung lên `37,40%`.
- Dòng ảnh dựng dùng lại lượt `20261112T073342_094944Z` (`141` trang sạch + `141` trang nhiễu từ `100` tin v2): cả `20` trang nhiễu có CER trên `30%` đều nghiêng `2,5–3,0°` (corpus `35,87%`), còn dưới `2,5°` chỉ `7,67–9,16%`.
- Giới hạn tham chiếu và từ điển: `403` dấu `[?]` trên `174/300` tệp văn bản chuẩn (`1.209` trong `594.010` ký tự đã chấm) vẫn bị chấm như ký tự thường theo quy tắc hiện hành. Lỗi dấu thanh chỉ đóng góp `0,93` điểm CER trên ảnh thật (`37,40%` → `36,47%`). Hai ký tự ngoài từ điển VietOCR là `₫` (`9` vị trí trên `5` ảnh thật `real_028`, `048`, `159`, `172`, `231`, hay bị đọc thành `đ` hoặc `g`) và gạch ngang `–` (`317` lần trong tham chiếu thật, thường ra `?` trước chuẩn hóa), còn dấu phân cách `|` của `text_base` ảnh hưởng `1.800` vị trí trên ảnh dựng.
