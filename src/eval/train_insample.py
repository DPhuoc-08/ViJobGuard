"""B27 (#206): LR và SVM huấn luyện trên toàn train rồi dự đoán lại chính train (in-sample).

Cấu hình là cấu hình đã chọn bằng CV ở B8 và M1; không chọn lại gì. Chỉ đọc train và preds/<id>/oof.csv,
không đọc val và test, không ghi results.csv. Số in-sample chỉ dùng để xét overfitting, không phải số đánh giá.

    python -m src.eval.train_insample    # ghi preds/<id>/train_insample.csv và figures/B27_train_insample.md
"""
from src.data.split import load_data
from src.eval.compare import OUT_DIR
from src.eval.cv_accuracy import fold_metrics
from src.eval.evaluate import SEED, macro_f1
from src.eval.preds import PREDS_DIR, predicted_labels, read_preds, write_preds
from src.models.b8_baseline import split_params
from src.models.run_baseline import TEXT_COL, _inputs, build_pipeline
from src.models.svm import build_svm

# cấu hình được chọn bằng CV (B8: reports/progress1/results.csv; M1: figures/M1_svm.md)
LR_CONFIG = dict(ngram_range=(1, 2), C=1.0, class_weight="balanced")
SVM_CONFIG = dict(ngram_range=(1, 2), C=1.0, class_weight=None)
OUT_NAME = "B27_train_insample.md"
KIND = "train_insample"


def build(model_id: str):
    if model_id == "b8_lr":
        return build_pipeline("lr", TEXT_COL, seed=SEED, **split_params(LR_CONFIG))
    return build_svm(SVM_CONFIG, TEXT_COL, SEED)


def main(preds_dir=PREDS_DIR, out_dir=OUT_DIR) -> None:
    train = load_data("train")
    ids, y = train["recruitment_id"].astype(str), train["label"].to_numpy()
    lines = ["# B27: Macro F1 và accuracy trên chính tập huấn luyện (in-sample, train v2)", "",
             "Sinh bởi `python -m src.eval.train_insample`. Mô hình fit trên toàn train rồi dự đoán lại train;",
             "cột CV là trung bình qua năm fold của `oof.csv`. Hiệu số là in-sample trừ CV.", "",
             "| Model | Train Macro F1 | Train accuracy | CV Macro F1 | CV accuracy | Gap Macro F1 | Gap accuracy |",
             "|---|---|---|---|---|---|---|"]
    for model_id, name in (("b8_lr", "TF-IDF + LR"), ("svm", "TF-IDF + SVM")):
        pipe = build(model_id)
        pipe.fit(_inputs(train), y)
        path = write_preds(model_id, KIND, ids, pipe.predict_proba(_inputs(train)), classes=pipe.classes_,
                           preds_dir=preds_dir)
        pred = predicted_labels(read_preds(model_id, KIND, ids, preds_dir=preds_dir).set_index("recruitment_id").loc[ids])
        oof = read_preds(model_id, "oof", ids, preds_dir=preds_dir).set_index("recruitment_id").loc[ids]
        cv = fold_metrics(y, predicted_labels(oof), train["fold"])
        f1, acc = macro_f1(y, pred), float((y == pred).mean())
        lines.append(f"| {name} | {f1:.4f} | {acc:.4f} | {cv['macro_f1']:.4f} | {cv['accuracy']:.4f} "
                     f"| {f1 - cv['macro_f1']:.4f} | {acc - cv['accuracy']:.4f} |")
        print("wrote", path)
    text = "\n".join(lines) + "\n"
    out = out_dir / OUT_NAME
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
