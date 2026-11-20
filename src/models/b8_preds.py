"""Ghi file dự đoán của B8 (#112): TF-IDF + LR đã chọn ở B8 (n-gram (1,2), C=1, class_weight=balanced).

Không chọn lại cấu hình và không chạy lưới; chỉ fit lại cấu hình đã chốt để ghi xác suất ra
preds/b8_lr/{oof,val}.csv theo docs/pred_format.md. Mô hình xác định (random_state=42), nên val phải ra
đúng Macro F1 của B8 (0,6548); script dừng nếu lệch quá 5e-4.

    python -m src.models.b8_preds
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from src.data.split import VERSION, load_data
from src.eval.evaluate import SEED, macro_f1
from src.eval.preds import PREDS_DIR, predicted_labels, write_preds
from src.models.b8_baseline import GRID, config_name, split_params
from src.models.run_baseline import TEXT_COL, _inputs, build_pipeline

MODEL_ID = "b8_lr"
CONFIG = dict(ngram_range=(1, 2), C=1.0, class_weight="balanced")
B8_VAL_MACRO_F1 = 0.6548
TOLERANCE = 5e-4


def oof_proba(train: pd.DataFrame, text_col: str = TEXT_COL, seed: int = SEED, cfg: dict = CONFIG):
    """Xác suất out-of-fold theo cột `fold` (cùng vòng lặp với run_cv), cột theo classes_ của LR."""
    X, y, fold = _inputs(train), train["label"].to_numpy(), train["fold"].to_numpy()
    out, classes = np.zeros((len(train), 3)), None
    for tr, te in PredefinedSplit(fold).split():
        pipe = build_pipeline("lr", text_col, seed=seed, **split_params(cfg))
        pipe.fit(X.iloc[tr], y[tr])
        out[te] = pipe.predict_proba(X.iloc[te])
        classes = pipe.classes_
    return out, classes


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Write preds/b8_lr/{oof,val}.csv from the B8 configuration.")
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--preds-dir", type=Path, default=PREDS_DIR)
    ap.add_argument("--text-col", default=TEXT_COL)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    assert CONFIG in GRID, "the B8 configuration is no longer in the B8 grid"

    train = load_data("train", args.version, args.splits_dir)
    val = load_data("val", args.version, args.splits_dir)
    print(f"{MODEL_ID}: {config_name(CONFIG)} on {len(train):,} train / {len(val):,} val posts")

    pipe = build_pipeline("lr", args.text_col, seed=args.seed, **split_params(CONFIG))
    pipe.fit(_inputs(train), train["label"].to_numpy())
    val_p = pipe.predict_proba(_inputs(val))
    val_path = write_preds(MODEL_ID, "val", val["recruitment_id"], val_p, classes=pipe.classes_, preds_dir=args.preds_dir)
    got = macro_f1(val["label"].to_numpy(), predicted_labels(pd.read_csv(val_path, dtype={"recruitment_id": str})))
    print(f"val Macro F1 from the written file = {got:.4f} (B8: {B8_VAL_MACRO_F1})")
    if abs(got - B8_VAL_MACRO_F1) > TOLERANCE:
        raise SystemExit(f"val Macro F1 {got:.4f} differs from B8's {B8_VAL_MACRO_F1}; check data version and config")

    oof_p, classes = oof_proba(train, args.text_col, args.seed)
    oof_path = write_preds(MODEL_ID, "oof", train["recruitment_id"], oof_p, fold=train["fold"].to_numpy(),
                           classes=classes, preds_dir=args.preds_dir)
    print(f"Wrote {val_path}\nWrote {oof_path}")


if __name__ == "__main__":
    main()
