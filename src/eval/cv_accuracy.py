"""Accuracy trên 5-fold CV của ba họ mô hình, tính từ dự đoán out-of-fold đã có (#203).

Chỉ đọc preds/<id>/oof.csv và nhãn train; không huấn luyện, không đọc val và test.
Macro F1 trung bình qua fold được tính lại để đối chiếu với số đã báo.

    python -m src.eval.cv_accuracy    # ghi reports/progress2/figures/CV_accuracy.md
"""
import numpy as np

from src.data.split import load_data
from src.eval.compare import OUT_DIR
from src.eval.evaluate import macro_f1
from src.eval.preds import PREDS_DIR, predicted_labels, read_preds

MODELS = (("b8_lr", "TF-IDF + LR"), ("svm", "TF-IDF + SVM"), ("phobert", "PhoBERT (seed 42)"))
OUT_NAME = "CV_accuracy.md"


def fold_metrics(y_true, y_pred, fold) -> dict:
    """Trung bình và độ lệch chuẩn (ddof=1) qua fold của accuracy và Macro F1."""
    y_true, y_pred, fold = np.asarray(y_true), np.asarray(y_pred), np.asarray(fold)
    acc, f1 = [], []
    for k in np.unique(fold):
        m = fold == k
        acc.append(float((y_true[m] == y_pred[m]).mean()))
        f1.append(macro_f1(y_true[m], y_pred[m]))
    return {"accuracy": float(np.mean(acc)), "accuracy_std": float(np.std(acc, ddof=1)),
            "macro_f1": float(np.mean(f1)), "macro_f1_std": float(np.std(f1, ddof=1))}


def main(preds_dir=PREDS_DIR, out_dir=OUT_DIR) -> None:
    train = load_data("train")
    ids = train["recruitment_id"].astype(str)
    lines = ["# Accuracy trên 5-fold CV (out-of-fold, train v2)", "",
             "Sinh bởi `python -m src.eval.cv_accuracy`. Trung bình ± độ lệch chuẩn qua năm fold.", "",
             "| Model | CV accuracy (mean ± sd) | CV Macro F1 (mean ± sd) |", "|---|---|---|"]
    for model_id, name in MODELS:
        df = read_preds(model_id, "oof", ids, preds_dir=preds_dir).set_index("recruitment_id").loc[ids]
        r = fold_metrics(train["label"], predicted_labels(df), train["fold"])
        lines.append(f"| {name} | {r['accuracy']:.4f} ± {r['accuracy_std']:.4f} "
                     f"| {r['macro_f1']:.4f} ± {r['macro_f1_std']:.4f} |")
    text = "\n".join(lines) + "\n"
    out = out_dir / OUT_NAME
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
