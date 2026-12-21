# P1-mix: giao thức chọn T và ngưỡng rà soát τ cho `b8_lr_mix` (#217)

**Trạng thái:** Phước duyệt ngày 19/12/2026. Dòng đăng ký ở mục 4 được commit trước khi chọn T, τ.

## 1. Vì sao cần

App chỉ khuyến nghị rà soát khi đúng `model_id` đang chạy có T, τ trong `p1_thresholds.yaml`. `b8_lr_mix` chưa có, nên app không hiện khuyến nghị. Không mượn T, τ của `b8_lr`, vì hai mô hình cho xác suất khác nhau.

## 2. Chốt trước khi chạy

| Mục | Quyết định |
|---|---|
| Dữ liệu chọn | `preds/b8_lr_mix/oof_page.csv` và `oof_post.csv`, có sẵn, commit f51b044 (A2). 8.437 tin train, 5 fold theo `cluster_id`. Không chạy lại mô hình. |
| Dạng đầu vào | Gộp page + post, mỗi tin góp một dòng ở mỗi dạng. Chỉ ra một cặp T, τ, vì app không biết văn bản thuộc dạng nào. |
| T | Một tham số, tối thiểu NLL trên dữ liệu gộp. |
| τ | Phân vị 20% của độ chắc (xác suất lớn nhất sau hiệu chuẩn) trên dữ liệu gộp. Ngân sách 20% giữ như P1, P1b, P1c. |
| Khi bằng nhau | Độ chắc < τ thì khuyến nghị rà soát, bằng τ thì không. T, τ làm tròn 6 chữ số. |
| Không làm | Không thử ngân sách khác, không thử chỉ page hay chỉ post, không đổi T, τ sau khi thấy kết quả. Kết quả xấu vẫn ghi lại. |

**Vì sao page + post.** P1 chọn trên dạng có cấu trúc vì ba mô hình kia học và được đánh giá chính ở dạng đó. `b8_lr_mix` phục vụ văn bản tự do, và luật A2 đã chọn mô hình này theo đúng hai dạng page, post. P1 cũng cho thấy τ chọn trên dạng có cấu trúc chuyển rà nhiều hơn ngân sách khi gặp post (`b8_lr`: 33,8% thay vì 20%). Chỉ chọn trên post thì thiên về tin ngắn, thiếu thông tin. Tỉ lệ 1:1 là giả định, nhóm chưa có số liệu người dùng dán dạng nào nhiều hơn.

## 3. Đánh giá, val và test

- **Page, post (OOF):** T, τ cuối đã học trên chính các dòng này, nên phần đánh giá chọn lại T, τ trên 4 fold rồi áp lên fold còn lại. Số này đo quy trình chọn, không đo đúng cặp T, τ app dùng.
- **Có cấu trúc (OOF):** áp T, τ đã commit. Dạng này không tham gia chọn T, τ.
- **Val:** đã chạy một lần ở A2-val. Không chạy mô hình trên val lần nữa; chỉ đọc lại `val.csv` đã có (dạng có cấu trúc) để báo cáo, như P1b và P1c. Không chọn gì trên val.
- **Test:** không dùng. Test đã mở một lần ở G4 cho mô hình đóng băng, `b8_lr_mix` không nằm trong số đó.

**Các kết quả sẽ không có:**

- Số test của `b8_lr_mix`, cả Macro F1 lẫn tác dụng của T, τ.
- Số val ở dạng page và post (kế hoạch v4 không đo dạng phụ trên val).
- Số trên văn bản người dùng thật dán vào, hay trên văn bản OCR từ ảnh thật. Page và post ở đây được dựng từ cùng các tin có cấu trúc. Ngưỡng theo điểm OCR là việc riêng (O4-mix).
- Hình H14, H15 cho `b8_lr_mix`. Hai hình của BC2 giữ nguyên.

## 4. Dòng thêm vào cuối `registry.csv` (commit trước khi chạy)

Cột cuối (`phan_tich`) để trống tới khi có kết quả.

```csv
2026-12-19,Phước,P1-mix,"Giống P1, áp dụng cho mô hình của app b8_lr_mix: MSP sau temperature scaling xếp hạng được độ đúng của dự đoán trên văn bản dạng page và post; giữ lại khoảng 80% tin có MSP cao nhất cho Macro F1 phần giữ lại cao hơn toàn bộ.","(1) T nằm giữa 0,761 (T của b8_lr) và 1: mô hình vẫn thiếu tự tin, nhưng ít hơn b8_lr vì mỗi tin vào train ba lần nên điều chuẩn yếu hơn. (2) ECE trên OOF gộp page + post giảm sau hiệu chuẩn (tính chéo theo fold). (3) Với T, τ chọn chéo theo fold, ở cả page và post, Macro F1 phần giữ lại cao hơn toàn bộ ở 5/5 fold và cao hơn mốc bỏ ngẫu nhiên. (4) Tỉ lệ chuyển rà ở post cao hơn 20%, ở page thấp hơn 20%. (5) Trên val.csv đã có (dạng có cấu trúc), hiệu số Macro F1 giữ lại − toàn bộ có KTC 95% không chứa 0.","Cùng phương pháp và ngân sách 20% như P1, P1b, P1c. Khác ở dữ liệu chọn: app nhận văn bản tự do nên T (tối thiểu NLL) và τ (phân vị 20% của MSP đã hiệu chuẩn) chọn trên OOF gộp page + post, mỗi tin góp một dòng mỗi dạng, đúng hai dạng của luật A2; dùng preds/b8_lr_mix/oof_page.csv, oof_post.csv đã commit ở f51b044, không chạy mô hình. MSP < τ thì khuyến nghị rà soát, bằng τ thì không; T, τ làm tròn 6 chữ số. Không thử ngân sách hay cách gộp khác, không đổi T, τ sau khi thấy kết quả. Commit T, τ trước khi đánh giá một lần; page, post đánh giá bằng T, τ chọn chéo theo fold; structured (OOF) và val.csv áp T, τ đã commit. Đăng ký khi đã biết Macro F1 OOF ba dạng (A2) và val 0,6503 (A2-val), chưa xem độ chắc hay hiệu chuẩn của b8_lr_mix. Không chạy val thêm, không dùng test. T, τ của ba mô hình cũ giữ nguyên. Lệnh: python -m src.eval.calibration_mix select, rồi evaluate --with-val.",
```

## 5. Lệnh, đúng thứ tự

```bash
# 0. Dán dòng ở mục 4 vào cuối registry.csv, commit cùng mã nguồn. Lệnh sau từ chối chạy nếu chưa commit.

# 1. Chọn T, τ
.venv/bin/python -m src.eval.calibration_mix select

# 2. Kiểm: diff của p1_thresholds.yaml chỉ có dòng thêm ở cuối
git diff reports/progress2/p1_thresholds.yaml

# 3. Commit p1_thresholds.yaml và figures/P1_mix_select.md. Lệnh sau từ chối chạy nếu chưa commit.

# 4. Đánh giá một lần
.venv/bin/python -m src.eval.calibration_mix evaluate --with-val

# 5. Điền cột phan_tich, cập nhật facts, commit cùng P1_mix_evaluate.md
.venv/bin/python -m qa.scripts.facts
```

Không dùng `src.eval.calibration select` cho mô hình này: lệnh đó chọn trên dạng có cấu trúc và vẽ lại H14, H15. Mã đã chặn trường hợp này sau khi `b8_lr_mix` có trong yaml.

App đọc T, τ từ `p1_thresholds.yaml` nằm trong ảnh Docker, nên phải build và deploy lại thì khuyến nghị mới hiện.
