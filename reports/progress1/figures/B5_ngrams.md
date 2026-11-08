# B5: most distinctive n-grams per label (train, v2)

Column `text` (P0). Syllable unigrams + bigrams, kept if in >= 20 posts. Log-odds with informative Dirichlet prior (Monroe, Colaresi & Quinn 2008), each label vs the other two; prior from train counts (alpha0 = total n-gram count, i.e. alpha_w = train count of w). Ranked by z-score. `docs` = posts of that label containing the n-gram (share of the label's posts); `docs_all` = posts of any label. `marker`: field = part of a field name / separator, or a bigram across a field name and its value (first word = last word of a field name, e.g. `ty xxx` from "công ty: <xxx>"; or second word = first word of a field name, e.g. `xxx địa` from "<xxx> | địa điểm"); empty = involves "(trống)". Flagged n-grams are kept on purpose (possible missing-field / template shortcut, see H2). The boundary rule can also flag a meaningful n-gram (e.g. `lương tháng`, `tuyển nhân`, `chỉ cần`, since "lương", "tuyển", "chỉ" end the field names "loại lương", "số lượng tuyển", "chứng chỉ"); read flagged rows before counting them as template.

Posts: clean 3,654, warning 2,767, seeding 2,016.


## clean

| # | n-gram | z | delta | docs (share) | docs_all | marker |
|---|---|---|---|---|---|---|
| 1 | 000 | 12.1 | 0.09 | 3,295 (90%) | 7,190 |  |
| 2 | 000 000 | 10.4 | 0.12 | 2,739 (75%) | 5,801 |  |
| 3 | tối | 8.5 | 0.05 | 3,654 (100%) | 8,437 | field |
| 4 | quán | 8.2 | 0.27 | 433 (12%) | 738 |  |
| 5 | xxx địa | 8.0 | 0.11 | 3,420 (94%) | 7,162 | field |
| 6 | 000 giới | 7.8 | 0.11 | 2,997 (82%) | 6,243 | field |
| 7 | ty xxx | 7.6 | 0.10 | 3,424 (94%) | 7,184 | field |
| 8 | khách | 7.4 | 0.11 | 1,449 (40%) | 3,085 |  |
| 9 | 000 lương | 7.0 | 0.10 | 3,201 (88%) | 6,833 | field |
| 10 | xxx | 6.8 | 0.06 | 3,534 (97%) | 7,836 |  |
| 11 | nhà hàng | 6.8 | 0.28 | 353 (10%) | 604 |  |
| 12 | bán | 6.6 | 0.08 | 1,491 (41%) | 3,422 |  |
| 13 | theo | 6.4 | 0.06 | 3,601 (99%) | 8,221 |  |
| 14 | pha | 6.3 | 0.30 | 219 (6%) | 370 |  |
| 15 | thiểu 3 | 6.3 | 0.36 | 273 (7%) | 408 | field |

## warning

| # | n-gram | z | delta | docs (share) | docs_all | marker |
|---|---|---|---|---|---|---|
| 1 | trống | 20.2 | 0.14 | 2,516 (91%) | 7,597 | empty |
| 2 | thiểu trống | 19.2 | 0.41 | 1,320 (48%) | 2,185 | empty |
| 3 | đa trống | 17.9 | 0.32 | 1,435 (52%) | 2,767 | empty |
| 4 | xe | 17.8 | 0.26 | 755 (27%) | 1,793 |  |
| 5 | trống lương | 15.8 | 0.51 | 800 (29%) | 1,138 | empty |
| 6 | trống giới | 14.7 | 0.40 | 1,160 (42%) | 1,817 | empty |
| 7 | trống địa | 14.6 | 0.51 | 804 (29%) | 1,119 | empty |
| 8 | ty trống | 14.6 | 0.51 | 804 (29%) | 1,119 | empty |
| 9 | tìm việc | 14.3 | 0.74 | 305 (11%) | 362 |  |
| 10 | bánh kẹo | 14.1 | 0.63 | 224 (8%) | 283 |  |
| 11 | kẹo | 14.1 | 0.62 | 225 (8%) | 286 |  |
| 12 | lơ | 14.1 | 0.68 | 213 (8%) | 253 |  |
| 13 | lơ xe | 14.0 | 0.69 | 213 (8%) | 252 |  |
| 14 | trống tuổi | 13.8 | 0.37 | 1,111 (40%) | 1,819 | empty |
| 15 | xế | 13.7 | 0.48 | 291 (11%) | 450 |  |

## seeding

| # | n-gram | z | delta | docs (share) | docs_all | marker |
|---|---|---|---|---|---|---|
| 1 | bhxh | 13.5 | 0.34 | 969 (48%) | 1,833 |  |
| 2 | bhyt | 11.0 | 0.32 | 712 (35%) | 1,353 |  |
| 3 | tham | 9.5 | 0.32 | 479 (24%) | 948 |  |
| 4 | tham gia | 9.3 | 0.33 | 461 (23%) | 891 |  |
| 5 | được | 9.2 | 0.11 | 1,406 (70%) | 4,523 |  |
| 6 | bhxh bhyt | 8.8 | 0.36 | 395 (20%) | 733 |  |
| 7 | bảo hiểm | 7.5 | 0.23 | 521 (26%) | 1,182 |  |
| 8 | hiểm | 7.4 | 0.23 | 523 (26%) | 1,188 |  |
| 9 | được tham | 7.1 | 0.41 | 210 (10%) | 365 |  |
| 10 | đầy | 7.0 | 0.17 | 736 (37%) | 1,892 |  |
| 11 | đầy đủ | 6.9 | 0.17 | 725 (36%) | 1,867 |  |
| 12 | chế độ | 6.6 | 0.16 | 720 (36%) | 1,921 |  |
| 13 | lương tháng | 6.4 | 0.21 | 492 (24%) | 1,181 | field |
| 14 | tháng 13 | 6.4 | 0.19 | 571 (28%) | 1,406 |  |
| 15 | thưởng | 6.1 | 0.10 | 1,087 (54%) | 3,397 |  |

## Field-name / (trống) n-grams in the top lists

clean: 6/15, warning: 8/15, seeding: 1/15.


## Nhận xét

WARNING bị chi phối bởi trường trống: 8/15 n-gram đầu dính tới "(trống)" (`trống`, `thiểu trống`, `đa trống`, `trống lương`...), chỉ xen vài từ nội dung như `tìm việc`, `lơ xe`, `bánh kẹo`, nên mô hình dễ học WARNING qua đường tắt "thiếu trường" (khớp với H2) hơn là qua nội dung tin. CLEAN chủ yếu là dấu vết khung văn bản và chữ số lương: 6/15 n-gram được đánh dấu là tên trường (`tối`, `ty xxx`, `xxx địa`, `000 giới`...), cộng thêm `000`, `000 000`, tức tin CLEAN thường điền đủ trường và ghi lương bằng số; chỉ vài từ như `quán`, `nhà hàng`, `khách`, `pha` cho biết ngành. SEEDING nổi bật nhất ở từ về chế độ đãi ngộ (`bhxh`, `bhyt`, `bảo hiểm`, `chế độ`, `tháng 13`, `thưởng`); chỉ 1/15 n-gram được đánh dấu (`lương tháng`, dương tính giả của luật biên trường).
