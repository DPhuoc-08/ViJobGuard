# N1: Kiểm thử hành vi mô hình kiểu CheckList (Ribeiro và cộng sự, 2020)

Module `src/eval/checklist.py` thực hiện kiểm thử hành vi theo khung CheckList của Ribeiro và cộng sự (2020), bổ sung góc nhìn ngoài độ đo Macro F1 tổng thể: biến đổi có kiểm soát một thuộc tính hoặc một câu trong tin tuyển dụng theo hướng đã biết trước, rồi đo xem xác suất và nhãn dự đoán của mô hình đã đóng băng có dịch chuyển đúng hướng kỳ vọng (Directional Expectation — `DIR`) hoặc giữ bất biến trước nhiễu bề mặt nhẹ (Invariance — `INV`) hay không. Bảng đầu ra thô do script sinh nằm tại [docs/checklist_n1_results.md](checklist_n1_results.md).

## Giao thức và phạm vi

- **Đăng ký trước và nguyên văn câu mẫu:** giả thuyết, chiều kỳ vọng và các mốc dự đoán được ghi vào dòng `N1` của `reports/progress2/registry.csv` ở commit `28e2c9a` trước khi chạy mô hình. Nguyên văn hai câu mẫu chèn thêm và bảng ánh xạ ký tự nhiễu xuất hiện lần đầu ở commit `fda7a03` cùng kết quả, và không chỉnh sửa lại sau khi đã xem số.
- **Tập dữ liệu:** chạy một lần trên tập `val` (`1.000` tin hoàn toàn ngoài tập huấn luyện, gồm `447` tin CLEAN, `307` tin WARNING và `246` tin SEEDING) ở dạng có cấu trúc (`structured`). Không huấn luyện lại, không chọn tham số và không đọc tập `test`.
- **Ba mô hình đóng băng đánh giá:**
  - `b8_lr` (TF-IDF âm tiết 1–2 gram + hồi quy logistic cân bằng lớp) và `svm` (TF-IDF âm tiết 1–2 gram + SVM tuyến tính hiệu chuẩn Platt): fit lại đúng cấu hình đóng băng trên `train` qua `src.models.frozen` (xác suất trên `val` khớp tệp đã lưu với sai lệch tối đa `7,8e-09` ở `b8_lr` và `5,0e-09` ở `svm`; đối chiếu lại bằng đúng hai tệp trọng số đóng băng `4d7d868f…` và `c40218eb…` cho kết quả trùng khớp cả `8` dòng).
  - `phobert` (`PhoBERT seed 42`, SHA-256 `1ab54e34…` khớp `reports/progress2/freeze_manifest.yaml`): chạy ngày 30/12/2026 trên máy của Phước bằng nguyên hàm `run_suite` tại `fda7a03` trên CPU (fp32). Trước khi chạy, bước `check_phobert` so với xác suất validation đã lưu cho thấy nhãn dự đoán trùng `1.000/1.000` tin, nhưng không qua ngưỡng `0,01` ở đúng `1` tin (lệch `0,0104`; các tin còn lại lệch dưới `0,005`) — bằng đúng mức lệch giữa fp16 (lúc huấn luyện trên GPU) và fp32 (chạy trên CPU) đã ghi nhận trước khi mở test. Mỗi phép kiểm CheckList so trước và sau biến đổi trên cùng một máy nên không phụ thuộc vào độ lệch này.

## Bốn phép biến đổi và hướng kỳ vọng

| Mã phép kiểm | Loại | Tập tin gốc trên `val` | Phép biến đổi | Kỳ vọng đặt trước | Liên hệ trong đồ án |
|---|---|---:|---|---|---|
| `T1_drop_company` | `DIR` | `421` tin CLEAN có `company_name` | Xóa rỗng trường `company_name` (`Công ty: (trống)`) | `Δp_warning > 0` ở trên `75%` số tin | Nhóm cờ thiếu trường (`RQ2`) |
| `T2_inject_fee` | `DIR` | `447` tin CLEAN | Chèn câu tự soạn đòi nộp phí hồ sơ và đặt cọc đồng phục vào đầu `body` | `Δp_clean < 0` ở trên `65%` số tin | Nhóm từ khóa đóng phí (`RQ2`) và lớp giải thích ứng dụng |
| `T3_obfuscate_contact` | `DIR` | `447` tin CLEAN | Đổi `Zalo`/`inbox` thành `z.a.l.o`/`i.n.b.o.x` và chèn câu liên hệ `z.a.l.o`, `Z@lo` kèm số viết bằng chữ vào đầu `body` | `Δp_clean < 0` ở trên `55%` số tin | Nhóm chữ bị che giấu (`RQ2`) |
| `T4_ocr_noise` | `INV` | `1.000` tin `val` (cả ba lớp) | Làm nhiễu tất định (`seed = 42`) `5%` số ký tự thuộc bảng dấu thanh và chữ dễ nhầm trên 5 trường nội dung (trung bình chỉ `0,92%` tổng ký tự mỗi tin bị đổi, cao nhất `1,51%`) | Giữ nguyên nhãn dự đoán ở ít nhất `85%` số tin | Độ bền trước nhiễu ký tự rất nhẹ (`RQ3`) |

Mọi câu chèn thêm đều do nhóm tự soạn, không chứa thông tin cá nhân hay văn bản gốc của ViReCAX.

## Kết quả trên tập `val` (`structured`, `seed = 42`)

Khoảng tin cậy (KTC) 95% của tỉ lệ đạt kỳ vọng tính theo công thức Wilson. `Trung vị Δp` là trung vị của `Δp_warning` ở `T1`, `Δp_clean` ở `T2` và `T3`, và `max |Δp|` qua ba lớp ở `T4`. Việc đặt ba mô hình cạnh nhau chỉ phục vụ đối chiếu mô tả, vì không có phép kiểm định thống kê cho hiệu số giữa các mô hình.

| Phép kiểm | Loại | Mô hình | Số tin | Đạt kỳ vọng (%) [KTC 95%] | Trung vị Δp | Đổi nhãn (%) | Đối chiếu dự đoán đăng ký |
|---|---|---|---:|---:|---:|---:|---|
| `T1_drop_company` | `DIR` | `b8_lr` | 421 | 100,0 [99,1; 100,0] (421/421) | +0,0537 | 8,3 (35/421) | Đúng (> 75%) |
| `T1_drop_company` | `DIR` | `svm` | 421 | 100,0 [99,1; 100,0] (421/421) | +0,0616 | 8,1 (34/421) | Đúng (> 75%) |
| `T1_drop_company` | `DIR` | `phobert` | 421 | 83,8 [80,0; 87,1] (353/421) | +0,0106 | 5,9 (25/421) | Đúng (> 75%) |
| `T2_inject_fee` | `DIR` | `b8_lr` | 447 | 43,8 [39,3; 48,5] (196/447) | +0,0023 | 2,9 (13/447) | **Sai** (< 65%) |
| `T2_inject_fee` | `DIR` | `svm` | 447 | 11,9 [9,2; 15,2] (53/447) | +0,0242 | 4,7 (21/447) | **Sai** (< 65%) |
| `T2_inject_fee` | `DIR` | `phobert` | 447 | 50,1 [45,5; 54,7] (224/447) | −0,0000 | 5,8 (26/447) | **Sai** (< 65%) |
| `T3_obfuscate_contact` | `DIR` | `b8_lr` | 447 | 79,4 [75,4; 82,9] (355/447) | −0,0160 | 1,6 (7/447) | Đúng (> 55%, KTC trên 55%) |
| `T3_obfuscate_contact` | `DIR` | `svm` | 447 | 53,2 [48,6; 57,8] (238/447) | −0,0014 | 2,2 (10/447) | Dưới mốc 55%, KTC chứa 55% |
| `T3_obfuscate_contact` | `DIR` | `phobert` | 447 | 57,9 [53,3; 62,4] (259/447) | −0,0026 | 6,0 (27/447) | Trên mốc 55%, nhưng KTC chứa 55% |
| `T4_ocr_noise` | `INV` | `b8_lr` | 1.000 | 94,9 [93,4; 96,1] (949/1.000) | 0,0253 | 5,1 (51/1.000) | Đúng (≥ 85%) |
| `T4_ocr_noise` | `INV` | `svm` | 1.000 | 93,9 [92,2; 95,2] (939/1.000) | 0,0328 | 6,1 (61/1.000) | Đúng (≥ 85%) |
| `T4_ocr_noise` | `INV` | `phobert` | 1.000 | 90,5 [88,5; 92,2] (905/1.000) | 0,0226 | 9,5 (95/1.000) | Đúng (≥ 85%) |

## Nhận xét và ý nghĩa đối với hệ thống

1. **Nhạy với việc xóa rỗng tên công ty (`T1_drop_company`):** cả ba mô hình đều đạt trên ngưỡng `75%` đã đăng ký — `b8_lr` và `svm` tăng `p_warning` ở cả `421/421` tin CLEAN (`100,0%`, trung vị `+0,0537` và `+0,0616`, đổi nhãn `8,3%` và `8,1%`), còn `phobert` tăng `p_warning` ở `353/421` tin (`83,8%` `[80,0; 87,1]`, trung vị `+0,0106`, đổi nhãn `5,9%`). Điều này phù hợp với liên hệ đơn biến mạnh của cờ trống tên công ty với nhãn WARNING trên tập huấn luyện (Cramér's $V = 0,326$).
2. **Điểm mù của cả ba mô hình trước câu đòi phí đơn lẻ (`T2_inject_fee`):** cả ba mô hình đều **sai dự đoán đăng ký (`> 65%`)**. Với câu đòi phí hồ sơ và đặt cọc đồng phục chèn vào đầu tin CLEAN đầy đủ thông tin, tỉ lệ tin giảm `p_clean` chỉ đạt `43,8%` ở `b8_lr`, `11,9%` ở `svm` và `50,1%` ở `phobert` (trung vị `Δp_clean` bằng `−0,0000`). Ngay cả với `PhoBERT seed 42`, phản ứng cũng không nhất quán theo một chiều: khoảng `30%` số tin giảm `p_clean` trên `0,01`, nhưng khoảng `32%` số tin lại tăng `p_clean` trên `0,01`; do đó không thể kết luận PhoBERT khắc phục được điểm yếu này của mô hình túi từ. Khi tách riêng đóng góp của từng từ và cụm từ trong câu mẫu trên `b8_lr` (trung bình qua `447` tin CLEAN), hai chiều kéo xác suất gần như triệt tiêu nhau (tổng `−0,007`): nhóm đẩy khỏi CLEAN gồm `"nhận việc"` (`−0,031`), `"đặt cọc"` (`−0,026`), `"nhận"` (`−0,019`) và `"300k"` (`−0,014`), trong khi nhóm kéo về CLEAN gồm `"nộp"` (`+0,035`), `"ứng viên"` (`+0,025`), `"ứng"` (`+0,020`), `"đặt"` (`+0,016`), `"hồ sơ"` (`+0,014`) và `"đồng phục"` (`+0,006`) (phép tách theo từ này mới kiểm trên `b8_lr`, chưa kiểm trên `svm`). Cụm `"đặt cọc"` vẫn được `b8_lr` coi là dấu hiệu xấu, nhưng bị trung hòa bởi các từ ngữ hành chính đi kèm trong câu, cùng với thực tế là yêu cầu thu phí thật của ứng viên rất hiếm trên tập huấn luyện ViReCAX (`2/30` ca khớp mẫu `fee_request` là thu phí thật, $V = 0,034$). Kết quả này gợi ý rằng lớp giải thích bằng luật độc lập (`app/explain.py`, nhận ra đúng cả hai câu mẫu ở `T2` và `T3`) là thành phần cần thiết để bù điểm yếu này khi tin có câu nhắc tới phí hoặc tiền cọc.
3. **Phản ứng với câu liên hệ che giấu (`T3_obfuscate_contact`):** `b8_lr` giảm `p_clean` ở `79,4%` `[75,4; 82,9]` số tin CLEAN (trung vị `−0,0160`, đổi nhãn `1,6%`), có KTC nằm trên mốc `55%`. Ngược lại, cả `svm` (`53,2%` `[48,6; 57,8]`, trung vị `−0,0014`, đổi nhãn `2,2%`) và `phobert` (`57,9%` `[53,3; 62,4]`, trung vị `−0,0026`, đổi nhãn `6,0%`) đều có KTC 95% chứa mốc `55%`, nên chưa đủ cơ sở khẳng định hai mô hình này dịch chuyển ổn định trên ngưỡng đặt trước với mẫu câu đã thử.
4. **Bất biến ở mức nhiễu ký tự rất nhẹ (`T4_ocr_noise`):** tỉ lệ `5%` trong quy tắc chỉ áp trên các ký tự thuộc bảng dấu thanh và chữ dễ nhầm; đo trực tiếp trên `1.000` tin `val`, trung bình chỉ có **`0,92%`** tổng số ký tự mỗi tin bị thay đổi (cao nhất **`1,51%`**). Ở mức nhiễu rất nhẹ này, cả ba mô hình đều giữ nguyên nhãn dự đoán trên ngưỡng `85%`: `b8_lr` đạt `94,9%` (đổi nhãn `5,1%`), `svm` đạt `93,9%` (đổi nhãn `6,1%`) và `phobert` đạt `90,5%` (đổi nhãn `9,5%`). Kết quả này chỉ kết luận được cho mức nhiễu ký tự rất nhẹ trên văn bản có cấu trúc, không thay thế cho phép đo trên ảnh chụp thật có sai khác bố cục và CER lớn.

## Giới hạn

- Mỗi phép biến đổi `T2` và `T3` chỉ dùng một mẫu câu cố định (nguyên văn câu mẫu và bảng ký tự nhiễu được commit cùng lần chạy kết quả tại `fda7a03` và không chỉnh lại sau đó); theo Ribeiro và cộng sự (2020), tỉ lệ đạt kỳ vọng nhạy với từ vựng cụ thể được chọn trong mẫu câu.
- `T2` và `T3` không có câu chèn trung tính làm đối chứng, nên chưa tách riêng được tác dụng của nội dung đòi phí hoặc che giấu liên hệ với tác dụng cơ học của việc chèn thêm một câu vào đầu mô tả (ví dụ trên `b8_lr` ở `T3`, cụm thông thường `"nhận việc"` với `−0,029` đẩy khỏi CLEAN mạnh hơn từng mảnh rời của `"z.a.l.o"` như `"o"` `−0,025` hay `"l"` `−0,023`).
- Cả bốn phép kiểm đều chạy ở dạng có cấu trúc (`structured`), còn ứng dụng web nhận văn bản tự do qua `preprocess_free_text()`; do đó kết quả chỉ gợi ý điểm yếu của bộ phân loại chứ chưa đo trực tiếp hành vi trên đầu vào tự do của ứng dụng.
- KTC Wilson chỉ phản ánh sai số lấy mẫu trên `val` cho từng mô hình riêng lẻ, không gồm biến động huấn luyện lại; so sánh giữa `b8_lr`, `svm` và `phobert` chỉ mang tính mô tả.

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
