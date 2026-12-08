"""Đọc, ghi và kiểm tra file dự đoán chung (#112). Định dạng: docs/pred_format.md.

    preds/<model_id>/val.csv        recruitment_id, p_clean, p_warning, p_seeding
    preds/<model_id>/oof.csv        recruitment_id, p_clean, p_warning, p_seeding, fold
    preds/<model_id>/oof_page.csv   như oof.csv, mô hình của từng fold dự đoán fold giữ lại ở dạng "page"
    preds/<model_id>/oof_post.csv   như oof.csv, ở dạng "post" (kế hoạch v4, INPUT_FORMATS trong src/data/text.py)

    write_preds("svm", "val", ids, proba, classes=model.classes_)
    read_preds("svm", "val")                       # kiểm tra định dạng
    python -m src.eval.preds svm                   # kiểm tra oof, val (bắt buộc) và oof_page, oof_post (nếu có)
    python -m src.eval.preds phobert_ens --kinds val   # thư mục chỉ có val.csv (ensemble, từng seed): chỉ kiểm val
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS

ROOT = Path(__file__).resolve().parents[2]
PREDS_DIR = ROOT / "preds"
PROB_COLS = tuple(f"p_{label}" for label in LABELS)
# Dự đoán OOF theo dạng đầu vào (kế hoạch v4): "oof" là dạng có cấu trúc (chính); hai dạng phụ chỉ có OOF, không có val.
OOF_KINDS = ("oof", "oof_page", "oof_post")
FORMAT_OF = {"oof": "structured", "oof_page": "page", "oof_post": "post"}
COLUMNS = {"val": ("recruitment_id", *PROB_COLS), "train_insample": ("recruitment_id", *PROB_COLS), **{k: ("recruitment_id", *PROB_COLS, "fold") for k in OOF_KINDS}}
SPLIT_OF = {"val": "val", "train_insample": "train", **{k: "train" for k in OOF_KINDS}}      # file nào dự đoán cho tập nào
SUM_TOL = 1e-3
N_FOLDS = 5
MODEL_ID = re.compile(r"^[a-z0-9_]+$")


def path_of(model_id: str, kind: str, preds_dir: Path = PREDS_DIR) -> Path:
    if not MODEL_ID.match(model_id):
        raise ValueError(f"model_id {model_id!r} must be lowercase letters, digits and underscores")
    if kind not in COLUMNS:
        raise ValueError(f"kind must be one of {tuple(COLUMNS)}, got {kind!r}")
    return Path(preds_dir) / model_id / f"{kind}.csv"


def proba_in_label_order(proba, classes=None) -> np.ndarray:
    """Xếp các cột xác suất theo LABELS. classes: thứ tự cột của proba (ví dụ model.classes_); None = đã đúng thứ tự."""
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] != len(LABELS):
        raise ValueError(f"proba must have shape (n, {len(LABELS)}), got {proba.shape}")
    if classes is None:
        return proba
    classes = [str(c) for c in classes]
    if sorted(classes) != sorted(LABELS):
        raise ValueError(f"classes {classes} are not the labels {list(LABELS)}")
    return proba[:, [classes.index(label) for label in LABELS]]


def validate(df: pd.DataFrame, kind: str, expected_ids=None, expected_folds=None, name: str = "preds") -> pd.DataFrame:
    """Kiểm tra một bảng dự đoán đã đọc dạng chuỗi; trả về bảng với cột xác suất là float, fold là int.

    expected_ids: id của tập tương ứng; có thì file phải có đúng các id đó (mỗi id một dòng).
    expected_folds: Series fold của train theo id (chỉ với các loại oof); có thì `fold` phải khớp.
    """
    cols = COLUMNS[kind]
    if tuple(df.columns) != cols:
        raise ValueError(f"{name}: columns must be exactly {list(cols)}, got {list(df.columns)}")
    if len(df) == 0:
        raise ValueError(f"{name}: no rows")
    out = df.copy()
    out["recruitment_id"] = out["recruitment_id"].astype(str)
    if out["recruitment_id"].duplicated().any():
        raise ValueError(f"{name}: duplicated recruitment_id ({out['recruitment_id'].duplicated().sum()} rows)")
    for c in PROB_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    probs = out[list(PROB_COLS)].to_numpy(dtype=float)
    if np.isnan(probs).any():
        raise ValueError(f"{name}: probabilities must be numbers (found empty or non-numeric cells)")
    if (probs < 0).any() or (probs > 1).any():
        raise ValueError(f"{name}: probabilities must be in [0, 1]")
    off = np.abs(probs.sum(axis=1) - 1)
    if (off > SUM_TOL).any():
        raise ValueError(f"{name}: {int((off > SUM_TOL).sum())} rows whose probabilities do not sum to 1 "
                         f"(tolerance {SUM_TOL}); max error {off.max():.4f}")
    if kind in OOF_KINDS:
        fold = pd.to_numeric(out["fold"], errors="coerce")
        if fold.isna().any() or (fold % 1 != 0).any() or not fold.isin(range(N_FOLDS)).all():
            raise ValueError(f"{name}: fold must be an integer 0-{N_FOLDS - 1}")
        out["fold"] = fold.astype(int)
    if expected_ids is not None:
        want = set(map(str, expected_ids))
        got = set(out["recruitment_id"])
        if got != want:
            raise ValueError(f"{name}: ids differ from the {SPLIT_OF[kind]} split "
                             f"({len(want - got)} missing, {len(got - want)} unexpected)")
    if kind in OOF_KINDS and expected_folds is not None:
        ref = expected_folds.rename(index=str)
        if (out.set_index("recruitment_id")["fold"] != ref.loc[out["recruitment_id"]].to_numpy()).any():
            raise ValueError(f"{name}: fold does not match the fold column of the train split")
    return out


def write_preds(model_id: str, kind: str, ids, proba, fold=None, classes=None,
                preds_dir: Path = PREDS_DIR) -> Path:
    """Ghi preds/<model_id>/<kind>.csv. Ghi đè file cũ của cùng model_id (chạy lại cùng cấu hình)."""
    path = path_of(model_id, kind, preds_dir)          # kiểm model_id và kind trước khi làm gì khác
    proba = proba_in_label_order(proba, classes)
    df = pd.DataFrame({"recruitment_id": [str(i) for i in ids]})
    for j, c in enumerate(PROB_COLS):
        df[c] = proba[:, j]
    if kind in OOF_KINDS:
        if fold is None:
            raise ValueError(f"{kind} predictions need `fold`")
        df["fold"] = np.asarray(fold).astype(int)
    elif fold is not None:
        raise ValueError("val predictions must not have `fold`")
    validate(df, kind, name=f"{model_id}/{kind}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.8f", encoding="utf-8", lineterminator="\n")
    return path


def read_preds(model_id: str, kind: str, expected_ids=None, expected_folds=None,
               preds_dir: Path = PREDS_DIR) -> pd.DataFrame:
    path = path_of(model_id, kind, preds_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    return validate(df, kind, expected_ids, expected_folds, name=f"{model_id}/{kind}")


def predicted_labels(df: pd.DataFrame) -> np.ndarray:
    """Nhãn dự đoán = argmax; hòa thì lấy nhãn đứng trước trong LABELS (np.argmax trả chỉ số đầu tiên)."""
    return np.asarray(LABELS, dtype=object)[df[list(PROB_COLS)].to_numpy(dtype=float).argmax(axis=1)]


REQUIRED_KINDS = ("oof", "val")


def parse_kinds(text: str) -> tuple[str, ...]:
    """`--kinds` -> loại file bắt buộc phải có. Rỗng hoặc loại lạ là lỗi, nên không thể bỏ kiểm bằng cách gõ nhầm."""
    kinds = tuple(k.strip() for k in text.split(",") if k.strip())
    bad = [k for k in kinds if k not in COLUMNS]
    if not kinds or bad:
        raise ValueError(f"--kinds must be a non-empty list from {tuple(COLUMNS)}, got {text!r}")
    return kinds


def main(argv: list[str] | None = None) -> None:
    from src.data.split import load_data

    ap = argparse.ArgumentParser(description="Check preds/<model_id>/{oof,val,oof_page,oof_post}.csv against the frozen v2 splits.")
    ap.add_argument("model_id")
    ap.add_argument("--version", default=None, help="data version, default: the repo's current one")
    ap.add_argument("--preds-dir", type=Path, default=PREDS_DIR)
    ap.add_argument("--kinds", default=",".join(REQUIRED_KINDS),
                    help="comma-separated kinds that must exist (default: oof,val). Use `--kinds val` for directories "
                         "that only have val.csv (phobert_ens, phobert_s42/43/44). Kinds not listed are checked only if present.")
    args = ap.parse_args(argv)
    required = parse_kinds(args.kinds)
    kw = {"version": args.version} if args.version else {}
    for kind in ("oof", "val", "oof_page", "oof_post", "train_insample"):
        if kind not in required and not path_of(args.model_id, kind, args.preds_dir).exists():
            print(f"{args.model_id}/{kind}.csv: not present (optional)")
            continue
        split = load_data(SPLIT_OF[kind], **kw)
        folds = split.set_index("recruitment_id")["fold"] if kind in OOF_KINDS else None
        read_preds(args.model_id, kind, split["recruitment_id"], folds, args.preds_dir)
        print(f"{args.model_id}/{kind}.csv: OK ({len(split):,} rows)")


if __name__ == "__main__":
    main()
