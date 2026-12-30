# N1: Kiểm thử hành vi mô hình kiểu CheckList (Ribeiro và cộng sự, 2020)

Module `src/eval/checklist.py` thực hiện kiểm thử hành vi theo khung CheckList của Ribeiro và cộng sự (2020), bổ sung góc nhìn ngoài độ đo Macro F1 tổng thể: biến đổi có kiểm soát một thuộc tính hoặc một câu trong tin tuyển dụng theo hướng đã biết trước, rồi đo xem xác suất và nhãn dự đoán của mô hình đã đóng băng có dịch chuyển đúng hướng kỳ vọng (Directional Expectation — `DIR`) hoặc giữ bất biến trước nhiễu bề mặt (Invariance — `INV`) hay không.

## Giao thức và phạm vi

- **Đăng ký trước khi chạy:** giả thuyết, ngưỡng dự đoán và quy tắc biến đổi được ghi vào dòng `N1` của `reports/progress2/registry.csv` (commit `28e2c9a`) trước khi chạy mô hình; câu mẫu không được chỉnh lại sau khi đã xem kết quả.
- **Tập dữ liệu:** chạy đúng một lần trên tập `val` (`1.000` tin hoàn toàn ngoài tập huấn luyện, gồm `447` tin CLEAN, `307` tin WARNING và `246` tin SEEDING) ở dạng có cấu trúc (`structured`). Không huấn luyện lại, không chọn tham số và không đọc tập `test`.
- **Mô hình đánh giá:**
  - `b8_lr` (TF-IDF âm tiết 1–2 gram + hồi quy logistic cân bằng lớp) và `svm` (TF-IDF âm tiết 1–2 gram + SVM tuyến tính hiệu chuẩn Platt): fit lại đúng cấu hình đóng băng trên `train` qua `src.models.frozen`, xác suất trên `val` khớp tệp đã lưu với sai lệch tối đa `7,8e-09` (`b8_lr`) và `5,0e-09` (`svm`).
  - `phobert` (`PhoBERT seed 42`, mã băm `1ab54e34…` trong `reports/progress2/freeze_manifest.yaml`): mã nguồn `src/eval/checklist.py` đã hỗ trợ nạp trực tiếp qua `predict_phobert` kèm kiểm SHA-256. Máy chạy lượt này không lưu tệp trọng số riêng tư `model.safetensors`, nên bảng dưới báo hai mô hình tuyến tính đóng băng; trên máy có checkpoint đóng băng, chạy lệnh ở cuối tài liệu sẽ xuất bảng đủ cả ba mô hình.

## Bốn phép biến đổi và hướng kỳ vọng

| Mã phép kiểm | Loại | Tập tin gốc trên `val` | Phép biến đổi | Kỳ vọng đặt trước | Liên hệ trong đồ án |
|---|---|---:|---|---|---|
| `T1_drop_company` | `DIR` | `421` tin CLEAN có `company_name` | Xóa rỗng trường `company_name` (`Công ty: (trống)`) | `Δp_warning > 0` ở trên `75%` số tin | Nhóm cờ thiếu trường (`RQ2`) |
| `T2_inject_fee` | `DIR` | `447` tin CLEAN | Chèn câu tự soạn đòi nộp phí hồ sơ và đặt cọc đồng phục vào đầu `body` | `Δp_clean < 0` ở trên `65%` số tin | Nhóm từ khóa đóng phí (`RQ2`) và lớp giải thích ứng dụng |
| `T3_obfuscate_contact` | `DIR` | `447` tin CLEAN | Đổi `Zalo`/`inbox` thành `z.a.l.o`/`i.n.b.o.x` và chèn câu liên hệ `z.a.l.o`, `Z@lo` kèm số viết bằng chữ vào đầu `body` | `Δp_clean < 0` ở trên `55%` số tin | Nhóm chữ bị che giấu (`RQ2`) |
| `T4_ocr_noise` | `INV` | `1.000` tin `val` (cả ba lớp) | Làm nhiễu tất định (`seed = 42`) `5%` ký tự có dấu thanh hoặc cặp chữ dễ nhầm thị giác trên 5 trường nội dung | Giữ nguyên nhãn dự đoán ở ít nhất `85%` số tin | Độ bền phân loại qua OCR (`RQ3`) |

Mọi câu chèn thêm đều do nhóm tự soạn, không chứa thông tin cá nhân hay văn bản gốc của ViReCAX.

## Kết quả trên tập `val` (`structured`, `seed = 42`)

Khoảng tin cậy (KTC) 95% của tỉ lệ đạt kỳ vọng tính theo công thức Wilson. `Trung vị Δp` là trung vị của `Δp_warning` ở `T1`, `Δp_clean` ở `T2` và `T3`, và `max |Δp|` qua ba lớp ở `T4`.

| Phép kiểm | Loại | Mô hình | Số tin | Đạt kỳ vọng (%) [KTC 95%] | Trung vị Δp | Đổi nhãn (%) | Đối chiếu dự đoán đăng ký |
|---|---|---|---:|---:|---:|---:|---|
| `T1_drop_company` | `DIR` | `b8_lr` | 421 | 100,0 [99,1; 100,0] (421/421) | +0,0537 | 8,3 (35/421) | Đúng (> 75%) |
| `T1_drop_company` | `DIR` | `svm` | 421 | 100,0 [99,1; 100,0] (421/421) | +0,0616 | 8,1 (34/421) | Đúng (> 75%) |
| `T2_inject_fee` | `DIR` | `b8_lr` | 447 | 43,8 [39,3; 48,5] (196/447) | +0,0023 | 2,9 (13/447) | **Sai** (< 65%) |
| `T2_inject_fee` | `DIR` | `svm` | 447 | 11,9 [9,2; 15,2] (53/447) | +0,0242 | 4,7 (21/447) | **Sai** (< 65%) |
| `T3_obfuscate_contact` | `DIR` | `b8_lr` | 447 | 79,4 [75,4; 82,9] (355/447) | −0,0160 | 1,6 (7/447) | Đúng (> 55%) |
| `T3_obfuscate_contact` | `DIR` | `svm` | 447 | 53,2 [48,6; 57,8] (238/447) | −0,0014 | 2,2 (10/447) | Chưa đạt (sát mốc 55%, KTC chứa 55%) |
| `T4_ocr_noise` | `INV` | `b8_lr` | 1.000 | 94,9 [93,4; 96,1] (949/1.000) | 0,0253 | 5,1 (51/1.000) | Đúng (≥ 85%) |
| `T4_ocr_noise` | `INV` | `svm` | 1.000 | 93,9 [92,2; 95,2] (939/1.000) | 0,0328 | 6,1 (61/1.000) | Đúng (≥ 85%) |

## Nhận xét và ý nghĩa đối với hệ thống

1. **Nhạy nhất quán với việc khuyết tên công ty (`T1_drop_company`):** cả `421/421` tin CLEAN ở hai mô hình đều tăng `p_warning` khi xóa `company_name` (trung vị tăng `+0,0537` ở `b8_lr` và `+0,0616` ở `svm`; hơn `8%` số tin lật nhãn dự đoán từ một trường duy nhất). Điều này phù hợp với phân tích đặc trưng rủi ro trên tập huấn luyện (`missing_company_name` có Cramér's $V = 0,326$), đồng thời giải thích vì sao trên ứng dụng người dùng được nhắc dán đủ thông tin công ty và lương thay vì chỉ dán tiêu đề và mô tả ngắn.
2. **Điểm mù quan trọng của mô hình túi từ trước câu đòi phí đơn lẻ (`T2_inject_fee`):** trái với dự đoán đăng ký trước, việc chèn một câu đòi phí hồ sơ và đặt cọc đồng phục vào đầu tin CLEAN đầy đủ thông tin chỉ làm giảm `p_clean` ở `43,8%` số tin với `b8_lr` và `11,9%` với `svm` (trung vị `Δp_clean` thậm chí hơi dương). Nguyên nhân khớp với phân tích ở mục đặc trưng rủi ro: trong dữ liệu ViReCAX, yêu cầu thu phí thật của người xin việc rất hiếm (`2/30` ca khớp mẫu `fee_request` trên tập huấn luyện là thu phí thật, `28/30` ca là câu phủ định `"không thu phí"` hoặc tiền cọc khách hàng, và $V = 0,034$ không tách nhãn), trong khi các âm tiết thông thường đi kèm trong câu như `"ứng viên"`, `"hồ sơ"`, `"đồng phục"`, `"nhận việc"` xuất hiện dày đặc ở tin CLEAN nên kéo điểm tuyến tính về phía CLEAN. **Phát hiện này củng cố trực tiếp thiết kế hai tầng của ứng dụng ViJobGuard:** vì bản thân bộ phân loại `b8_lr` đang phục vụ trên ứng dụng có thể vẫn gán nhãn CLEAN khi một câu đòi cọc nằm lẫn trong tin đầy đủ thông tin, lớp giải thích bằng luật độc lập (`app/explain.py`) là thành phần bắt buộc để trích nguyên văn câu nhắc tới phí/tiền cọc và dẫn Điều 11 khoản 2 Bộ luật Lao động 2019 cho người tìm việc kiểm tra.
3. **Phản ứng vừa phải với liên hệ che giấu (`T3_obfuscate_contact`):** `b8_lr` giảm `p_clean` ở `79,4%` tin CLEAN (`−0,0160`), nhưng chỉ `1,6%` tin đủ lớn để đổi nhãn `argmax`; ở `svm`, xác suất gần như đi ngang (`53,2%`, trung vị `−0,0014`). Các cụm bị tách dấu chấm như `z.a.l.o` trở thành âm tiết đơn lẻ hoặc rơi khỏi từ vựng `min_df=2`, nên tự thân mô hình tuyến tính ít thay đổi nhãn nếu phần còn lại của tin rõ ràng.
4. **Độ bền cao trước nhiễu ký tự nhẹ kiểu OCR (`T4_ocr_noise`):** với mức nhiễu `5%` ký tự có dấu và chữ dễ nhầm, `b8_lr` giữ nguyên nhãn ở `94,9%` tin (đổi nhãn `5,1%`) và `svm` ở `93,9%` tin (đổi nhãn `6,1%`). Tỉ lệ đổi nhãn này gần với mức đổi nhãn thực tế của nhóm ảnh chụp thật có `CER < 10%` trong thí nghiệm OCR (`6,5%` ở `b8_lr` và `3,2%` ở `svm`).

## Giới hạn

- Mỗi phép biến đổi `T2` và `T3` mới dùng một mẫu câu cố định đặt trước; theo Ribeiro và cộng sự (2020), tỉ lệ qua kiểm thử có thể thay đổi theo cách diễn đạt của mẫu câu, nhưng nhóm giữ nguyên mẫu đã đăng ký để không chọn câu theo kết quả.
- KTC Wilson tính trên các tin của `val` cho từng phép biến đổi riêng, chỉ phản ánh sai số lấy mẫu tin chứ không gồm biến động huấn luyện lại mô hình.
- Bảng hiện tại chưa có cột `phobert` seed 42 do máy chạy không giữ tệp trọng số riêng tư; chưa kiểm chứng được liệu cơ chế chú ý theo ngữ cảnh của PhoBERT có khắc phục được điểm mù ở `T2_inject_fee` hay không.

## Lệnh tái lập

```bash
# Chạy với b8_lr và svm đóng băng (tự động thêm phobert nếu có checkpoints/phobert_s42/model/model.safetensors)
python -m src.eval.checklist --split val --out docs/checklist_n1_results.md

# Chạy đủ cả ba mô hình đóng băng trên máy có checkpoint PhoBERT G4
python -m src.eval.checklist --split val --models b8_lr svm phobert \
    --phobert-weights checkpoints/phobert_s42/model/model.safetensors \
    --out docs/checklist_n1_results.md
```

## Tài liệu tham khảo

- Marco Tulio Ribeiro, Tongshuang Wu, Carlos Guestrin, and Sameer Singh. 2020. *Beyond Accuracy: Behavioral Testing of NLP Models with CheckList*. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020), pages 4902–4912. (`\cite{ribeiro2020checklist}`)
