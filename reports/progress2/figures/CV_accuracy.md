# Accuracy trên 5-fold CV (out-of-fold, train v2)

Sinh bởi `python -m src.eval.cv_accuracy`. Trung bình ± độ lệch chuẩn qua năm fold.

| Model | CV accuracy (mean ± sd) | CV Macro F1 (mean ± sd) |
|---|---|---|
| TF-IDF + LR | 0.6480 ± 0.0166 | 0.6336 ± 0.0157 |
| TF-IDF + SVM | 0.6562 ± 0.0156 | 0.6303 ± 0.0160 |
| PhoBERT (seed 42) | 0.7075 ± 0.0185 | 0.6921 ± 0.0159 |
