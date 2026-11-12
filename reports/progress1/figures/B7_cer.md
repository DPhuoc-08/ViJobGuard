# B7: CER by image type

CER (%) after content normalization on both sides (NFC; decorative symbols and leading bullets removed; dash variants and whitespace normalized). Mean and median are over images; corpus CER is total edits / total reference characters of the group. Order-free char error compares the multisets of characters (spaces ignored), so line or column order does not count.

| image type | pipeline | images | reference chars | mean CER % | median CER % | corpus CER % | corpus CER without diacritics % | order-free char error % |
|---|---|---|---|---|---|---|---|---|
| synthetic_clean | vietocr:vgg_transformer | 141 | 99016 | 7.36 | 6.77 | 7.48 | 7.17 | 6.32 |
| synthetic_noisy | vietocr:vgg_transformer | 141 | 99016 | 15.56 | 8.5 | 16.99 | 16.56 | 15.79 |
| real | vietocr:vgg_transformer | 30 | 27855 | 25.24 | 26.52 | 24.81 | 23.95 | 6.1 |

Registered comparisons, corpus CER difference with a 95% bootstrap CI (1,000 resamples, seed 42; all pages of a source post are resampled together):

| registry code | comparison | difference (CER points) | 95% CI | resampling |
|---|---|---|---|---|
| B7-a | synthetic_noisy − synthetic_clean | 9.51 | [+6.11; +13.24] | paired by source post |
| B7-b | real − synthetic_clean | 17.33 | [+11.24; +23.82] | independent, by source post / image |

| noisy pages by rotation angle | pages | corpus CER % | median CER % | pages with CER > 30% |
|---|---|---|---|---|
| 1.0–1.5° | 30 | 8.23 | 8.35 | 0 |
| 1.5–2.0° | 34 | 7.67 | 7.0 | 0 |
| 2.0–2.5° | 35 | 9.16 | 6.66 | 0 |
| 2.5–3.0° | 42 | 35.87 | 25.78 | 20 |

Runs:
- `20261112T073342_094944Z`: 282 images, 0 without reference text; paddleocr 3.7.0, vietocr 0.3.13
- `20261112T075136_991862Z`: 30 images, 0 without reference text; paddleocr 3.7.0, vietocr 0.3.13

## Ví dụ lỗi tiêu biểu

| Loại lỗi | Ảnh | Văn bản chuẩn | OCR đọc | Số lần |
|---|---|---|---|---:|
| Mất dấu thanh (hỏi) | ảnh thật (`real_010` và 6 ảnh khác) | `TUYỂN DỤNG` | `TUYÊN DỤNG` | 9 trên ảnh thật |
| Sai dấu thanh (hỏi thành sắc) | ảnh dựng sạch | `Lương tối thiểu:` | `Lương tối thiếu:` | 72 trên ảnh dựng sạch |
| Đọc sai thành số | ảnh thật (`real_003`, banner khuyến mãi) | `Áp code #500EXTRA` | `Áp code 4500EXTRA` | 1 |

Ví dụ chỉ chép đoạn ngắn có lỗi; các dòng này không chứa tên người hay số điện thoại.

## Nhận xét

- Hai giả thuyết đăng ký trước trong tab `registry` đều đúng: CER tăng từ ảnh dựng sạch (7,48%) sang ảnh dựng nhiễu (16,99%; hiệu +9,51 điểm, KTC 95% [+6,11; +13,24]), và ảnh thật (24,81%) cao hơn ảnh dựng sạch (hiệu +17,33 điểm, KTC 95% [+11,24; +23,82]); cả hai KTC không chứa 0. Ảnh dựng "sạch" hơn ảnh chụp thật (font chuẩn, không có giao diện xung quanh, một cột chữ), nên CER trên ảnh dựng chỉ là **cận dưới** của lỗi trên ảnh thật.
- Phần lớn CER của ảnh thật đến từ **thứ tự đọc**, không phải từ đọc sai chữ: nếu bỏ qua thứ tự ký tự, sai số chỉ còn 6,10% (ảnh dựng sạch 6,32%). `run_ocr.py` ghép các dòng theo hàng ngang trên cả trang, còn văn bản chuẩn đọc hết cột trái rồi sang cột phải; 6 ảnh có CER trên 40% đều là trang web nhiều cột. CER ảnh thật vì vậy đo cả khả năng đọc đúng bố cục, và cần nêu rõ khi so với ảnh dựng một cột.
- CER ảnh nhiễu tăng chủ yếu do **nghiêng**: với góc dưới 2,5° CER chỉ 7,7–9,2%, gần ảnh sạch; cả 20 trang có CER trên 30% đều nghiêng 2,5–3,0°. Khung dòng chữ phát hiện được trên ảnh nhiễu cao hơn bản sạch (trung vị gấp 2,24 lần ở 20 trang này, 1,77 lần ở các trang nhiễu còn lại) và mô hình nhận dạng bỏ sót phần lớn chữ (ảnh nhiễu có 11.166 ký tự bị bỏ sót, ảnh sạch 2.163). Trung vị CER ảnh nhiễu (8,50%) vì vậy thấp hơn nhiều so với trung bình (15,56%). Pipeline hiện chưa có bước chỉnh nghiêng; không thêm bước này dựa trên kết quả test.
- Lỗi dấu chỉ chiếm phần nhỏ: CER sau khi bỏ dấu giảm 0,3–0,9 điểm ở cả ba loại ảnh. Trên ảnh dựng sạch, 250 trong 17.240 chữ có dấu được đọc đúng chữ gốc nhưng mất hoặc sai dấu (không tính chữ bị bỏ sót).
- Dấu phân cách trường `|` (do `text_base` ghép các trường) bị đọc thành `[`, `]` hoặc `/` ở cả 1.800 vị trí, góp 1,82 điểm CER cho mỗi loại ảnh dựng; ảnh thật gần như không có ký tự này. `₫` không có trong từ điển VietOCR, nên 2 chữ `₫` của `real_028` luôn bị tính lỗi.
- 24 chỗ `[?]` trong văn bản chuẩn ảnh thật được chấm như ký tự thường (hàm chấm không coi là ký tự đại diện). Ảnh sạch và ảnh nhiễu là hai biến thể của cùng 100 tin; 141 trang không phải 141 tin độc lập.
