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

Real images by source type (`real_meta.csv`):

| real source type | images | reference chars | mean CER % | median CER % | corpus CER % | corpus CER without diacritics % | order-free char error % | images with CER > 40% |
|---|---|---|---|---|---|---|---|---|
| recruitment_website | 228 | 497299 | 39.66 | 40.75 | 42.34 | 41.32 | 4.03 | 116 |
| public_facebook_recruitment_page | 65 | 90326 | 9.18 | 5.71 | 12.13 | 11.68 | 7.51 | 2 |
| public_facebook_recruitment_group | 7 | 6385 | 9.62 | 10.38 | 10.15 | 9.55 | 5.33 | 0 |
| facebook (all) | 72 | 96711 | 9.22 | 5.95 | 12.0 | 11.54 | 7.36 | 2 |

Real images by collection block:

| real image block | images | website images | reference chars | mean CER % | median CER % | corpus CER % | corpus CER without diacritics % | order-free char error % | images with CER > 40% |
|---|---|---|---|---|---|---|---|---|---|
| real_001–030 | 30 | 23 | 27855 | 25.24 | 26.52 | 24.81 | 23.95 | 6.1 | 6 |
| real_031–300 | 270 | 205 | 566155 | 33.15 | 31.54 | 38.02 | 37.09 | 4.5 | 112 |

Reference and vocabulary diagnostics (`occurrences`: count of the token or extra diacritic edits; `affected images`: images with at least one occurrence; `item chars`: scored characters belonging to that token after normalization, blank where not applicable; `total scored chars`: total scored reference characters of the scope; `CER gap (points)`: corpus CER minus diacritic-free corpus CER, blank where not measured):

| diagnostic item | scope | occurrences | affected images | item chars | total scored chars | CER gap (points) |
|---|---|---|---|---|---|---|
| illegible marker [?] in transcripts | real | 403 | 174 | 1209 | 594010 |  |
| diacritic error contribution | real | 5531 | 299 |  | 594010 | 0.93 |
| out-of-vocabulary currency sign ₫ | real | 9 | 5 | 9 | 594010 |  |
| en-dash before normalization | real | 317 | 124 | 317 | 594010 |  |
| pipe field separator in text_base | synthetic_clean | 1800 | 139 | 1800 | 99016 |  |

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
- Giả thuyết đăng ký trước (`B7-300`, commit `33efd46`) được xác nhận: CER trên `300` ảnh thật (trung bình `32,36%`, trung vị `31,22%`, corpus `37,40%`, bỏ dấu `36,47%`) cao hơn rõ rệt so với ảnh dựng sạch (trung bình `7,36%`, trung vị `6,77%`, corpus `7,48%`; hiệu `B7-b`: `+29,92` điểm CER, KTC 95% bootstrap `[+27,42; +32,25]`, không chứa `0`). Ảnh dựng nhiễu có CER cao hơn ảnh dựng sạch (corpus `16,99%` so với `7,48%`; hiệu `B7-a`: `+9,51` điểm, KTC 95% bootstrap `[+6,11; +13,24]`, không chứa `0`). Ảnh dựng "sạch" hơn ảnh chụp thật (một cột chữ, font chuẩn, không có giao diện xung quanh), nên CER trên ảnh dựng (cả sạch lẫn nhiễu) chỉ là **cận dưới** của lỗi trên ảnh thật.
- Phần lớn CER trên ảnh thật đến từ **thứ tự đọc nhiều cột**, không phải đọc sai chữ: sai số không tính thứ tự ký tự trên toàn bộ ảnh thật chỉ là **`4,57%`**: trên bảng phân tách theo nguồn ảnh, `recruitment_website` (`228` ảnh) có corpus CER `42,34%` nhưng sai số không tính thứ tự chỉ `4,03%`, trong khi nhóm `facebook (all)` (`72` ảnh) có corpus CER `12,00%` và sai số không tính thứ tự `7,36%` (chi tiết theo khối ảnh xem bảng trên).
- Trên ảnh dựng nhiễu, sai số tăng tập trung ở nhóm góc nghiêng lớn nhất trong khi các mức nghiêng nhỏ có CER gần ảnh dựng sạch (xem bảng phân tách theo góc nghiêng ở trên).
- Giới hạn tham chiếu và từ điển: các dấu `[?]` trong văn bản chuẩn vẫn được chấm như ký tự thường theo quy tắc hiện hành; lỗi dấu thanh chỉ đóng góp một phần nhỏ vào corpus CER ảnh thật, còn một số ký tự ngoài từ điển VietOCR (`₫`, gạch ngang dài) và dấu phân cách trường của `text_base` trên ảnh dựng được thống kê chi tiết ở bảng chẩn đoán phía trên.
