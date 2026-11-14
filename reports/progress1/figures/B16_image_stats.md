# B16: image statistics of the OCR pair set (300 real, 141 synthetic_clean, 141 synthetic_noisy)

Brightness = mean grey level (0–255), contrast = standard deviation of grey level, sharpness = variance of the 4-neighbour Laplacian, file size in KB. Dark background = median grey level below 128.

| metric | real | synthetic_clean | synthetic_noisy |
|---|---|---|---|
| images | 300 | 141 | 141 |
| width mean | 1255 | 679 | 714 |
| width median | 1280 | 640 | 690 |
| height mean | 1473 | 960 | 985 |
| height median | 1600 | 960 | 984 |
| megapixels mean | 1.86 | 0.65 | 0.7 |
| megapixels median | 2.05 | 0.61 | 0.68 |
| file_kb mean | 424.8 | 70.2 | 308.5 |
| file_kb median | 405.7 | 75.5 | 312.3 |
| brightness mean | 231.1 | 150 | 148.1 |
| brightness median | 238.7 | 235.4 | 223.8 |
| contrast mean | 45.9 | 35.8 | 32.4 |
| contrast median | 45 | 37 | 30.7 |
| sharpness mean | 3052.3 | 3684.8 | 836.8 |
| sharpness median | 3076.6 | 3816.8 | 768.6 |
| dark background % | 2.3 | 47.5 | 47.5 |

| image group | width min–max | height min–max | sharpness min–max | formats |
|---|---|---|---|---|
| real | 817–1280 | 743–1600 | 579–7720 | JPEG 20, PNG 280 |
| synthetic_clean | 640–720 | 960–960 | 114–7928 | PNG 141 |
| synthetic_noisy | 660–770 | 974–998 | 29–2455 | PNG 141 |

## Diversity

| real images | count |
|---|---|
| images | 300 |
| source type: public_facebook_recruitment_group | 7 |
| source type: public_facebook_recruitment_page | 65 |
| source type: recruitment_website | 228 |
| distinct sources (website domain or Facebook group/page) | 43 |
| with emoji | 97 |
| with obfuscated text | 2 |
| font style: Bold rounded sans-serif heading; lighter sans-serif table text | 2 |
| font style: Bold sans-serif heading; italic posting status and regular body | 1 |
| font style: Bold sans-serif heading; regular sans-serif body | 28 |
| font style: Bold sans-serif title; regular sans-serif English body | 5 |
| font style: Bold sans-serif title; regular sans-serif body | 23 |
| font style: Bold sans-serif title; regular sans-serif body with dash lists | 21 |
| font style: Bold sans-serif title; small regular sans-serif body | 21 |
| font style: Bold serif job title; sans-serif body text | 5 |
| font style: Bold uppercase sans-serif section labels; regular sans-serif body | 24 |
| font style: Bold uppercase sans-serif title; regular sans-serif body | 41 |
| font style: Bold uppercase sans-serif title; regular sans-serif bullet-list body | 31 |
| font style: Condensed bold sans-serif title; regular sans-serif body | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body | 65 |
| font style: Facebook UI sans-serif; bold group/page name, regular body above a yellow/white poster with bold display and handwritten-style fonts | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; bold labels and grey uppercase section headings, bullet list | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; bullet list body | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; large bold title "CHÍNH CHỦ TUYỂN THẲNG" | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; plain body with dash/bullet lists | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; uppercase emoji-led headings | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; uppercase section headings | 1 |
| font style: Green sans-serif heading and regular/italic sans-serif body | 1 |
| font style: Heavy sans-serif poster text; italic introduction and bold labels | 1 |
| font style: Large uppercase sans-serif heading; regular sans-serif body | 10 |
| font style: Red bold page heading; white and yellow display sans-serif poster text | 4 |
| font style: Rounded bold sans-serif labels and regular sans-serif body | 1 |
| font style: Sans-serif body with bold sans-serif heading | 4 |
| font style: Sans-serif heading; display poster text; regular sans-serif body | 2 |
| font style: Thin uppercase heading; red and black heavy sans-serif poster text | 2 |

| rendered images | value |
|---|---|
| source posts | 100 |
| pages (one clean + one noisy image each) | 141 |
| layout | facebook 43, notes 48, recruitment 50 |
| font family | DejaVu Sans 47, Liberation Sans 48, Liberation Serif 46 |
| font size (px) | 18 43, 20 50, 22 48 |
| dark background pages | 67 |
| pages with emoji | 39 |
| pages with styled Unicode letters | 3 |
| pages with obfuscated text (heuristic) | 33 |
| source posts with obfuscated text (heuristic) | 31 |

Real font styles are recorded descriptions in real_meta.csv, not verified font families. Synthetic obfuscation counts read each clean page's displayed reference text once; the noisy partner shares that reference. Heuristics flag dotted/interleaved letters, z@lo/za lo, 8–11 spaced phone digits starting at 0, three or more number words, and styled mathematical/Cyrillic letters. Masked phones and ordinary grouped phone/salary numbers are excluded. Patterns indicate text form, not author intent; these counts are not the validated detector/precision required by #48.

## Nhận xét

- Độ nét tách ba nhóm rõ nhất: trung vị phương sai Laplacian là 3.817 (dựng sạch), 3.077 (thật) và 769 (dựng nhiễu). 270 ảnh thật mới chụp bằng trình duyệt, lưu PNG không nén mất dữ liệu, nét hơn 30 ảnh cũ (trung vị 3.121 so với 1.594). Có 52/141 ảnh dựng nhiễu (36,9%) mờ hơn cả ảnh thật mờ nhất (579), nên xét độ nét thì ảnh thật gần nhóm dựng sạch, còn nhóm dựng nhiễu khắt khe hơn bộ ảnh thật hiện có.
- Ảnh thật gần như toàn nền sáng: chỉ 7/300 ảnh (2,3%) nền tối, đều là ảnh Facebook chế độ tối của bộ cũ, trung vị độ sáng 238,7; ảnh dựng có 47,5% trang nền tối (67/141). Khi báo cáo CER ở B7 cần tách theo nền sáng/tối, nếu không chênh lệch giữa ảnh thật và ảnh dựng sẽ lẫn với chênh lệch do nền; CER ảnh thật nền tối chỉ dựa trên 7 ảnh.
- Ảnh thật đều chụp trên máy tính: 270 ảnh mới rộng 1.280 px, cao 763–1.600 px (264/300 ảnh dọc, 202 ảnh cùng cỡ 1.280 × 1.600), 30 ảnh cũ nằm ngang (817–1.101 × 743–937 px); ảnh dựng 640–770 × 960–998 px như màn hình điện thoại. Ảnh thật có trung vị 2,05 megapixel, gấp khoảng 3 lần ảnh dựng, nên OCR trên ảnh thật xử lý nhiều chữ hơn trên mỗi ảnh. Bộ ảnh thật chưa có ảnh chụp từ điện thoại.
- Hạn chế về độ đa dạng: 300 ảnh thật đến từ 43 nguồn (19 website, 24 nhóm/trang Facebook) nhưng 7 trang tuyển dụng lớn chiếm 186 ảnh với bố cục lặp lại; 97 ảnh có emoji, chữ che giấu chỉ có 2 ảnh; ảnh dựng chỉ có 3 mẫu giao diện và 3 font. Số trang có dấu hiệu chữ che giấu được đếm bằng luật mô tả bên dưới, chưa phải kết quả gán nhãn người hay ước lượng precision.
