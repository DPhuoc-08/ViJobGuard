# B14: most common keywords by document frequency (train, v2)

Fields: title, body, benefit. Words from VnCoreNLP segmentation after P0, counted once per post. Kept: words with letters only, at least 2 characters, not the phone mask `xxx`. Stopwords removed for this table only (40): bị, cho, các, còn, có, cũng, của, hoặc, khi, không, là, lên, mà, một, nhiều, như, những, này, nên, qua, ra, rất, sau, sẽ, theo, thêm, thì, trong, trên, tại, từ, và, vào, về, với, đang, đã, được, đến, để.

## Top 30 unigrams, all labels (n = 8437)

| term | posts | % |
|---|---|---|
| tuyển | 5726 | 67.9 |
| lương | 5636 | 66.8 |
| làm_việc | 5047 | 59.8 |
| cần | 4696 | 55.7 |
| công_việc | 4598 | 54.5 |
| yêu_cầu | 4546 | 53.9 |
| tháng | 4487 | 53.2 |
| nhân_viên | 4401 | 52.2 |
| hàng | 4131 | 49.0 |
| làm | 4116 | 48.8 |
| thời_gian | 3861 | 45.8 |
| liên_hệ | 3715 | 44.0 |
| kinh_nghiệm | 3378 | 40.0 |
| ngày | 3309 | 39.2 |
| thưởng | 3275 | 38.8 |
| tuổi | 3147 | 37.3 |
| ca | 2757 | 32.7 |
| bán | 2732 | 32.4 |
| nghỉ | 2650 | 31.4 |
| việc | 2592 | 30.7 |
| trực_tiếp | 2399 | 28.4 |
| sđt | 2348 | 27.8 |
| nhận | 2308 | 27.4 |
| quyền_lợi | 2289 | 27.1 |
| công_ty | 2203 | 26.1 |
| nam | 2159 | 25.6 |
| tốt | 2138 | 25.3 |
| hỗ_trợ | 2109 | 25.0 |
| đi | 2106 | 25.0 |
| sáng | 2035 | 24.1 |

## Top 30 bigrams, all labels

| term | posts | % |
|---|---|---|
| cần tuyển | 2766 | 32.8 |
| bán hàng | 2164 | 25.6 |
| thời_gian làm_việc | 2027 | 24.0 |
| tuyển nhân_viên | 1623 | 19.2 |
| lương tháng | 1170 | 13.9 |
| đi làm | 1132 | 13.4 |
| mô_tả công_việc | 1019 | 12.1 |
| mức lương | 949 | 11.2 |
| nhân_viên bán | 940 | 11.1 |
| nhận việc | 914 | 10.8 |
| tăng lương | 896 | 10.6 |
| tuyển gấp | 894 | 10.6 |
| xoay ca | 871 | 10.3 |
| giao hàng | 751 | 8.9 |
| làm ngay | 749 | 8.9 |
| yêu_cầu kinh_nghiệm | 724 | 8.6 |
| liên_hệ trực_tiếp | 692 | 8.2 |
| môi_trường làm_việc | 650 | 7.7 |
| cần kinh_nghiệm | 632 | 7.5 |
| độ tuổi | 578 | 6.9 |
| thử việc | 578 | 6.9 |
| sức_khoẻ tốt | 546 | 6.5 |
| nghỉ trưa | 544 | 6.4 |
| sắp_xếp hàng_hoá | 542 | 6.4 |
| hưởng đầy_đủ | 531 | 6.3 |
| phụ kho | 522 | 6.2 |
| thu phí | 515 | 6.1 |
| lương cơ_bản | 502 | 5.9 |
| xin việc | 499 | 5.9 |
| nơi làm_việc | 478 | 5.7 |

## Top 15 unigrams per label (posts and % of posts in that label)

| # | clean | clean posts | clean % | warning | warning posts | warning % | seeding | seeding posts | seeding % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | tuyển | 2579 | 70.6 | lương | 1766 | 63.8 | lương | 1591 | 78.9 |
| 2 | lương | 2279 | 62.4 | tuyển | 1697 | 61.3 | tuyển | 1450 | 71.9 |
| 3 | làm_việc | 2111 | 57.8 | làm_việc | 1566 | 56.6 | tháng | 1372 | 68.1 |
| 4 | cần | 2027 | 55.5 | cần | 1537 | 55.5 | làm_việc | 1370 | 68.0 |
| 5 | yêu_cầu | 1995 | 54.6 | làm | 1442 | 52.1 | công_việc | 1323 | 65.6 |
| 6 | nhân_viên | 1945 | 53.2 | công_việc | 1391 | 50.3 | yêu_cầu | 1284 | 63.7 |
| 7 | công_việc | 1884 | 51.6 | tháng | 1362 | 49.2 | hàng | 1173 | 58.2 |
| 8 | tháng | 1753 | 48.0 | hàng | 1344 | 48.6 | nhân_viên | 1168 | 57.9 |
| 9 | làm | 1669 | 45.7 | liên_hệ | 1326 | 47.9 | cần | 1132 | 56.2 |
| 10 | thời_gian | 1637 | 44.8 | nhân_viên | 1288 | 46.5 | thời_gian | 1131 | 56.1 |
| 11 | hàng | 1614 | 44.2 | yêu_cầu | 1267 | 45.8 | thưởng | 1042 | 51.7 |
| 12 | liên_hệ | 1397 | 38.2 | kinh_nghiệm | 1116 | 40.3 | làm | 1005 | 49.9 |
| 13 | kinh_nghiệm | 1348 | 36.9 | thời_gian | 1093 | 39.5 | liên_hệ | 992 | 49.2 |
| 14 | tuổi | 1302 | 35.6 | ngày | 1072 | 38.7 | ngày | 978 | 48.5 |
| 15 | thưởng | 1279 | 35.0 | việc | 1017 | 36.8 | bhxh | 952 | 47.2 |

## Top 15 bigrams per label (posts and % of posts in that label)

| # | clean | clean posts | clean % | warning | warning posts | warning % | seeding | seeding posts | seeding % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cần tuyển | 1228 | 33.6 | cần tuyển | 825 | 29.8 | cần tuyển | 713 | 35.4 |
| 2 | bán hàng | 889 | 24.3 | bán hàng | 650 | 23.5 | thời_gian làm_việc | 646 | 32.0 |
| 3 | thời_gian làm_việc | 836 | 22.9 | thời_gian làm_việc | 545 | 19.7 | bán hàng | 625 | 31.0 |
| 4 | tuyển nhân_viên | 817 | 22.4 | đi làm | 483 | 17.5 | lương tháng | 491 | 24.4 |
| 5 | mô_tả công_việc | 471 | 12.9 | tuyển nhân_viên | 405 | 14.6 | tuyển nhân_viên | 401 | 19.9 |
| 6 | nhân_viên bán | 422 | 11.5 | nhận việc | 403 | 14.6 | tuyển gấp | 364 | 18.1 |
| 7 | xoay ca | 385 | 10.5 | mức lương | 360 | 13.0 | mô_tả công_việc | 342 | 17.0 |
| 8 | lương tháng | 371 | 10.2 | giao hàng | 335 | 12.1 | đi làm | 315 | 15.6 |
| 9 | đi làm | 334 | 9.1 | tuyển gấp | 325 | 11.7 | tăng lương | 312 | 15.5 |
| 10 | tăng lương | 333 | 9.1 | làm ngay | 319 | 11.5 | mức lương | 288 | 14.3 |
| 11 | mức lương | 301 | 8.2 | lương tháng | 308 | 11.1 | sắp_xếp hàng_hoá | 263 | 13.0 |
| 12 | độ tuổi | 292 | 8.0 | xoay ca | 295 | 10.7 | nhận việc | 255 | 12.6 |
| 13 | yêu_cầu kinh_nghiệm | 288 | 7.9 | nhân_viên bán | 274 | 9.9 | nhân_viên bán | 244 | 12.1 |
| 14 | môi_trường làm_việc | 274 | 7.5 | phụ kho | 269 | 9.7 | làm ngay | 240 | 11.9 |
| 15 | thử việc | 261 | 7.1 | nơi làm_việc | 261 | 9.4 | liên_hệ trực_tiếp | 240 | 11.9 |

## Nhận xét

- Từ phổ biến gần như giống nhau ở cả ba nhãn: tuyển, lương, làm_việc, cần, công_việc đều nằm trong top 15 của mọi nhãn (toàn train: tuyển 67,9%, lương 66,8% số tin), nên đây là phần khung chung của tin tuyển dụng; ngược lại, từ đặc trưng ở B5 là các từ ít gặp hơn như lơ xe, tìm việc (WARNING) hay bhxh, bhyt (SEEDING).
- Khác biệt giữa các nhãn nằm ở tỉ lệ: các cụm giục giã như tuyển gấp (CLEAN 5,6%, WARNING 11,7%, SEEDING 18,1%), làm ngay (5,2% / 11,5% / 11,9%) và nhận việc (7,0% / 14,6% / 12,6%) gặp ở WARNING và SEEDING nhiều gần gấp đôi đến hơn gấp ba CLEAN, còn bhxh có mặt ở 47,2% tin SEEDING so với 8,1% tin CLEAN, khớp với vị trí số 1 của nó ở B5; một phần chênh lệch đến từ việc tin SEEDING dài hơn (H3).
- Bỏ stopword chỉ dùng cho bảng này và có giá phải trả: bigram cần kinh_nghiệm (632 tin) có ít nhất 595 tin thật ra là "không cần kinh_nghiệm", nghĩa ngược lại; vì vậy pipeline P0 giữ stopword, và mô hình cần học cụm từ cùng ngữ cảnh chứ không chỉ sự có mặt của từ phổ biến.
