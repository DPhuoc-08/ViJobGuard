# B16: image statistics of the OCR pair set (30 real, 141 synthetic_clean, 141 synthetic_noisy)

Brightness = mean grey level (0–255), contrast = standard deviation of grey level, sharpness = variance of the 4-neighbour Laplacian, file size in KB. Dark background = median grey level below 128.

| metric | real | synthetic_clean | synthetic_noisy |
|---|---|---|---|
| images | 30 | 141 | 141 |
| width mean | 1029 | 679 | 714 |
| width median | 1086 | 640 | 690 |
| height mean | 890 | 960 | 985 |
| height median | 919 | 960 | 984 |
| megapixels mean | 0.92 | 0.65 | 0.7 |
| megapixels median | 1 | 0.61 | 0.68 |
| file_kb mean | 130.4 | 70.2 | 308.5 |
| file_kb median | 110.8 | 75.5 | 312.3 |
| brightness mean | 188.7 | 150 | 148.1 |
| brightness median | 230.1 | 235.4 | 223.8 |
| contrast mean | 50.4 | 35.8 | 32.4 |
| contrast median | 44 | 37 | 30.7 |
| sharpness mean | 2079.7 | 3684.8 | 836.8 |
| sharpness median | 1593.8 | 3816.8 | 768.6 |
| dark background % | 23.3 | 47.5 | 47.5 |

| image group | width min–max | height min–max | sharpness min–max | formats |
|---|---|---|---|---|
| real | 817–1101 | 743–937 | 579–4931 | JPEG 20, PNG 10 |
| synthetic_clean | 640–720 | 960–960 | 114–7928 | PNG 141 |
| synthetic_noisy | 660–770 | 974–998 | 29–2455 | PNG 141 |

## Diversity

| real images | count |
|---|---|
| images | 30 |
| source type: public_facebook_recruitment_group | 5 |
| source type: public_facebook_recruitment_page | 2 |
| source type: recruitment_website | 23 |
| distinct sources (website domain or Facebook group/page) | 18 |
| with emoji | 10 |
| with obfuscated text | 2 |
| font style: Bold rounded sans-serif heading; lighter sans-serif table text | 2 |
| font style: Bold sans-serif heading; italic posting status and regular body | 1 |
| font style: Bold serif job title; sans-serif body text | 3 |
| font style: Bold uppercase sans-serif title; regular sans-serif body | 3 |
| font style: Condensed bold sans-serif title; regular sans-serif body | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body above a yellow/white poster with bold display and handwritten-style fonts | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; bold labels and grey uppercase section headings, bullet list | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; bullet list body | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; large bold title "CHÍNH CHỦ TUYỂN THẲNG" | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; plain body with dash/bullet lists | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; uppercase emoji-led headings | 1 |
| font style: Facebook UI sans-serif; bold group/page name, regular body; uppercase section headings | 1 |
| font style: Green sans-serif heading and regular/italic sans-serif body | 1 |
| font style: Heavy sans-serif poster text; italic introduction and bold labels | 1 |
| font style: Red bold page heading; white and yellow display sans-serif poster text | 4 |
| font style: Rounded bold sans-serif labels and regular sans-serif body | 1 |
| font style: Sans-serif body with bold sans-serif heading | 4 |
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

- Độ nét tách ba nhóm rõ nhất: trung vị phương sai Laplacian là 3.817 (dựng sạch), 1.594 (thật) và 769 (dựng nhiễu). Có 52/141 ảnh dựng nhiễu (36,9%) mờ hơn cả ảnh thật mờ nhất (579), nên nếu chỉ xét độ nét thì ảnh thật nằm giữa hai nhóm ảnh dựng, và nhóm dựng nhiễu khắt khe hơn bộ ảnh thật hiện có.
- Độ sáng có hai cụm ở cả ba nhóm: nền tối quanh 48 và nền sáng quanh 235–241, nên trung bình độ sáng (189 so với 150) chỉ phản ánh tỉ lệ nền tối: 23,3% ảnh thật (7/30, đều là Facebook chế độ tối) so với 47,5% ảnh dựng (67/141 trang). Khi báo cáo CER ở B7 cần tách theo nền sáng/tối, nếu không chênh lệch giữa ảnh thật và ảnh dựng sẽ lẫn với chênh lệch do nền.
- Ảnh thật đều chụp trên máy tính nên rộng hơn cao (817–1.101 × 743–937 px, 22/30 ảnh cùng cỡ 1.086 × 919), còn ảnh dựng cao hơn rộng như màn hình điện thoại (640–720 × 960 px; bản nhiễu lớn hơn một chút do xoay). Bộ ảnh thật chưa có ảnh chụp từ điện thoại, nên kết quả OCR trên ảnh thật chưa nói được gì về loại ảnh đó.
- Hạn chế về độ đa dạng: ảnh thật chỉ có 30 ảnh từ 18 nguồn, 23 ảnh là trang web nền sáng, chữ che giấu chỉ có 2 ảnh; ảnh dựng chỉ có 3 mẫu giao diện và 3 font. Số trang có dấu hiệu chữ che giấu được đếm bằng luật mô tả bên dưới, chưa phải kết quả gán nhãn người hay ước lượng precision.
