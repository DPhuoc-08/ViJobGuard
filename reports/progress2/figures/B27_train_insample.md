# B27: Macro F1 và accuracy trên chính tập huấn luyện (in-sample, train v2)

Sinh bởi `python -m src.eval.train_insample`. Mô hình fit trên toàn train rồi dự đoán lại train;
cột CV là trung bình qua năm fold của `oof.csv`. Hiệu số là in-sample trừ CV.

| Model | Train Macro F1 | Train accuracy | CV Macro F1 | CV accuracy | Gap Macro F1 | Gap accuracy |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.8542 | 0.8582 | 0.6336 | 0.6480 | 0.2206 | 0.2102 |
| TF-IDF + SVM | 0.9572 | 0.9583 | 0.6303 | 0.6562 | 0.3269 | 0.3021 |
