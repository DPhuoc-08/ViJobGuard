# B27: PhoBERT seed 42 trên chính tập huấn luyện

Dùng checkpoint G4 khớp SHA-256 trong `freeze_manifest.yaml`, `phobert_texts(train, "structured")` và `PhoBertDataset` với `max_len=256`. Chạy suy luận ở chế độ `eval()` trên 8.437 tin train, không huấn luyện lại. Đối chiếu theo ID; điểm CV lấy trung bình năm fold từ `oof.csv`. Điểm train chỉ dùng để chẩn đoán, không dùng chọn mô hình.

| Mô hình | Train Macro F1 | Train Accuracy | CV Macro F1 | CV Accuracy | Chênh Macro F1 | Chênh Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| PhoBERT seed 42 | 0.8064 | 0.8176 | 0.6921 | 0.7075 | 0.1143 | 0.1101 |
