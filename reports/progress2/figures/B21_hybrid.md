# B21 bổ sung: tỉ lệ đổi dự đoán do OCR của mô hình kết hợp (M4-rq3)

Cùng 300 ảnh thật, cùng lượt OCR `20261123T134033_006383Z`, cùng bản chép và cùng cách tính KTC với `B21_ocr_flip.md`. Mô hình: PhoBERT + đặc trưng rủi ro, bản bỏ cờ thiếu trường, seed 42 (`hybrid_nomissing_s42`, SHA-256 `d31592af…5177`). Cả hai nhánh đi qua `preprocess_free_text()`. Không chọn ngưỡng OCR cho mô hình này. Đăng ký: dòng M4-rq3 của `reports/progress2/registry.csv`, commit 505335d, trước khi huấn luyện.

| Mô hình | Số ảnh | Đổi dự đoán | Tỉ lệ % [KTC 95%] | CER < 10% | 10% ≤ CER < 25% | CER ≥ 25% |
|---|---|---|---|---|---|---|
| `hybrid_nomissing` | 300 | 66 | 22.0 [17.3, 27.0] | 7/62 (11.3%) | 15/55 (27.3%) | 44/183 (24.0%) |
| `phobert` (chạy lại để kiểm quy trình) | 300 | 63 | 21.0 [16.0, 26.0] | 9/62 (14.5%) | 4/55 (7.3%) | 50/183 (27.3%) |

- Dòng `phobert` trùng hoàn toàn với `B21_ocr_flip.md`.
- Dự đoán đã đăng ký: 16,0% đến 26,0%. Kết quả 22,0%: đúng.
- Hai mô hình cùng đổi nhãn ở 31 ảnh; 35 ảnh chỉ mô hình kết hợp đổi, 32 ảnh chỉ PhoBERT đổi. So sánh giữa hai mô hình là mô tả, không có kiểm định.
- Đổi nhãn không đồng nghĩa với phân loại sai: ảnh thật không có nhãn chuẩn.
