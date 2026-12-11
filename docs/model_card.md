# Thẻ mô hình ViJobGuard (#130)

Phân loại một tin tuyển dụng tiếng Việt thành **CLEAN**, **WARNING** hoặc **SEEDING**. Mô hình đóng băng cho G4 (manifest: `reports/progress2/freeze_manifest.yaml`): LR (B8), SVM (M1) và PhoBERT seed 42. Thẻ này mô tả PhoBERT seed 42 và LR (B8), hai mô hình `predict()` nạp được. Mô hình kết hợp (#125) không vào G4.

## Mục đích sử dụng

- **Hỗ trợ người rà soát tin**: gợi ý nhãn và xác suất để người xem trước tin nghi vấn. **Không thay người** quyết định, không dùng để chặn tin hay kết luận một nhà tuyển dụng là lừa đảo.
- Học tập, phi thương mại (điều khoản ViReCAX, `docs/data_card.md`). App không hiển thị tin của ViReCAX và không lưu văn bản người dùng nhập.
- Không dùng cho ngôn ngữ khác tiếng Việt, hay cho loại văn bản khác tin tuyển dụng (quảng cáo bán hàng, tin rao vặt).

## Dữ liệu

ViReCAX (Nguyen và cộng sự, *Neural Computing and Applications*, 2026, DOI 10.1007/s00521-026-12153-5): tin tuyển dụng trên muaban.net, 05/2022 đến 07/2023, gán nhãn thủ công (kappa trung bình 0,60). Bản v2 của nhóm, chia theo cụm tin gần trùng: train 8.437, val 1.000, test 1.988 tin. Mô hình huấn luyện trên **toàn train**; val chỉ dùng để chấm một lần; test chỉ chạy một lần qua `src/eval/lock.py`.

## Cấu hình và trọng số

| | PhoBERT seed 42 | LR (B8) |
|---|---|---|
| Mô hình | `vinai/phobert-base` + đầu phân loại 3 lớp | TF-IDF âm tiết 1-2gram + LogisticRegression |
| Huấn luyện | lr 3e-5, 4 epoch, `max_len` 256, batch 16, fp16, seed 42 (Kaggle T4) | C = 1, `class_weight=balanced` |
| Đầu vào | văn bản P0, tách từ VnCoreNLP | văn bản P0, âm tiết |
| SHA-256 | `1ab54e348747d84db053a8f5ae45f3fc5bb1b63be9c35b712fb8fc76c30fca58` | `2f1627261afffb23f485b8d850bdb30329afd0d8ca2e7fc4dc2e91400007b27d` |

Thứ tự nhãn: clean = 0, warning = 1, seeding = 2. `predict()` từ chối nạp file có SHA-256 khác manifest. Trọng số không nằm trong repo.

## Kết quả (không gõ lại từ trí nhớ: lấy từ các file bên dưới)

| Mô hình | Macro F1 CV 5 fold (train) | Macro F1 val [KTC 95%] | Nguồn |
|---|---|---|---|
| LR (B8) | 0,6336 ± 0,0157 | 0,6548 [0,6246; 0,6846] | `reports/progress1/figures/B8_baseline.md`, `reports/progress2/figures/B18_compare.md` |
| PhoBERT seed 42 | 0,6921 ± 0,0159 | 0,6892 [0,6586; 0,7193] | `B19_phobert_cv.md`, `B19_phobert_final.md`, `B18_compare.md` |
| PhoBERT, trung bình 3 seed | | 0,6779 ± 0,0132 (độ lệch chuẩn giữa seed) | `B19_phobert_final.md` |

- PhoBERT hơn B8 trên val: Δ Macro F1 +0,0280, KTC 95% [−0,0015; +0,0581] (ensemble 3 seed, paired bootstrap, `B19_phobert_final.md`). **KTC chứa 0 nên chưa kết luận PhoBERT tốt hơn B8**; chỉ ghi được là xu hướng cao hơn.
- Riêng seed 42 (đại diện đã đăng ký trước, mô hình được đóng băng): Δ so với B8 +0,0344, KTC 95% [+0,0047; +0,0646], không chứa 0; seed 43, 44 và mô hình gộp thì chứa 0. Kết luận vì vậy phụ thuộc seed (`B19_phobert_rq1.md`). Seed 42 không được chọn theo điểm val.
- Val 1.000 tin nên nhiễu lớn: độ lệch chuẩn giữa ba seed (0,0132) lớn hơn chênh giữa hai lr đã thử ở bước CV.
- Số trên **tập test** chưa có trên `main`; chưa ghi ở đây. Khi Hiệp chạy `lock` xong, bổ sung từ `preds/<mô hình>/test.csv` và `reports/progress2/figures/`.

## Giới hạn

- **Nhãn nhiễu.** Kappa giữa người gán nhãn chỉ khoảng 0,60 (`docs/data_card.md`). Confident learning trên xác suất OOF gắn cờ 20,5% tin train với PhoBERT (ước lượng nhiễu nhãn 24,7%; `B23_label_quality.md`), nên số đo và chính mô hình đều chịu ảnh hưởng; Macro F1 khoảng 0,69 chưa đủ để dùng như phán quyết.
- **Cắt 256 token.** PhoBERT chỉ có 258 vị trí; tin dài mất phần đuôi (với dạng có cấu trúc là các trường công ty, tuổi, lương).
- **Phụ thuộc seed.** Ba seed cho Macro F1 val từ 0,6634 đến 0,6892; một seed không đại diện cho cả quy trình. Mô hình đóng băng là seed 42, seed cao nhất.
- **Chưa kiểm trên văn bản tự do.** Mô hình học trên văn bản ghép từ 19 trường. `predict()` nhận văn bản tự do (dán từ trang tuyển dụng, bài đăng, đầu ra OCR) nên bị lệch phân bố. Chỉ có số đo gián tiếp trên train (`B24_formats_cv.md`, thăm dò): PhoBERT từ 0,6921 (có cấu trúc) xuống 0,6533 (dạng trang) và 0,6130 (dạng bài đăng, chỉ tiêu đề và mô tả); LR xuống 0,6152 và 0,5665. Chưa có nhãn nào cho văn bản tự do thật ngoài ViReCAX.
- Xác suất của `predict()` chưa hiệu chuẩn: ECE của PhoBERT trên val là 0,1010 trước hiệu chuẩn nhiệt độ (0,0364 sau; `P1_evaluate_phobert.md`, bước hiệu chuẩn của P1 không nằm trong `predict()`). Đừng đọc 0,70 là "70% khả năng đúng".
- Văn bản không phải tiếng Việt, hay chỉ có emoji/khoảng trắng: `predict()` báo lỗi `EmptyTextError` khi không còn chữ hay số sau khi làm sạch.

## Độ trễ và RAM trên CPU

Một lần gọi `predict()` trên **50 văn bản tự soạn** (24 đến 215 từ, trung vị 117; dựng từ 30 câu viết tay trong `src/models/predict_bench.py`, không dùng tin ViReCAX), sau 3 lần khởi động, toàn bộ đường đi: làm sạch P0, tách từ (PhoBERT), tokenize, suy luận. Một văn bản mỗi lần, không gộp batch.

| | LR (B8) | PhoBERT seed 42 |
|---|---|---|
| Độ trễ trung bình | 2,5 ms | 156 ms (lần chạy khác: 159 ms) |
| Độ trễ p50 / p95 / lớn nhất | 2,4 / 3,4 / 4,0 ms | 145 / 296 / 318 ms (lần khác: 187 / 313 / 439 ms) |
| Riêng bước tách từ (trung bình / p95) | | 12,6 / 24,9 ms |
| Nạp mô hình | 0,4 s | 16,6 s (lần khác: 17,5 s) |
| Lần gọi đầu (khởi động JVM + VnCoreNLP) | 0,0 s | 17,5 s |
| RAM (RSS) sau khi nạp | 163 MB | 930 MB |
| RAM sau lần gọi đầu / đỉnh | 163 / 165 MB | 2.471 / 2.538 MB |

PhoBERT không vừa gói RAM 512 MB của Render free (`app/README.md`); LR thì vừa (khoảng 165 MB cho mô hình, app đo riêng khoảng 220 MB). Độ trễ PhoBERT tăng theo độ dài văn bản đến khi chạm trần 256 token.

Cấu hình máy: Intel Core i7-10870H (8 nhân, 16 luồng) 2,2 GHz, RAM 15,8 GB, Windows 11, Python 3.12.5, torch 2.15.0+cpu (8 luồng), transformers 5.21.1, scikit-learn 1.9.1, Java 17. Lệnh (mỗi mô hình một tiến trình riêng, từ gốc repo):

```powershell
python -m src.models.predict_bench --model b8_lr --expected-sha256 <hash file trọng số cục bộ>
$env:VIJOBGUARD_WEIGHTS_PHOBERT = "<đường dẫn>\phobert_s42\model.safetensors"; python -m src.models.predict_bench --model phobert
```

Lưu ý khi đo LR: file `b8_lr.joblib` cục bộ do `python -m src.models.frozen` fit lại trên máy này (xác suất val trùng `preds/b8_lr/val.csv`, sai lệch 5e-9) có SHA-256 `b44b565e…`, khác hash trong manifest (`2f162726…`, file của Hiệp) vì joblib không cho cùng byte giữa hai môi trường. Vì thế phải truyền `--expected-sha256`; kích thước và cách chạy giống hệt file đóng băng. App cuối kỳ phải dùng đúng file có hash trong manifest.

## Cách dùng

```python
from src.models.predict import predict
predict("…văn bản tin tuyển dụng…")                     # PhoBERT seed 42 (mô hình được chọn); model="b8_lr" cho LR
# {"label": "warning", "probs": {"clean": 0.2, "warning": 0.7, "seeding": 0.1}}
```

Văn bản tự do đi qua `preprocess_free_text()` (không qua `build_text()`, nên không bao giờ có chuỗi "(trống)"). PhoBERT cần Java 17 và `vncorenlp/`; config và tokenizer lấy từ `vinai/phobert-base`. Nếu file trọng số không có ở máy, đặt `HF_MODEL_REPO` và `HF_TOKEN` để tải từ repo private trên Hugging Face Hub (`<model_id>/model.safetensors` hoặc `model.joblib`), rồi kiểm SHA-256 như trên. Đường tải này mới được test bằng giả lập: nhóm chưa đưa trọng số PhoBERT lên repo.
