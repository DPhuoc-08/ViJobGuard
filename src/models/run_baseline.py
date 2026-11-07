"""Baseline dùng chung (#16): TF-IDF + Logistic Regression, kèm hai mốc so sánh Dummy.

Hai chế độ theo luật đánh giá ở #4:
- cv:  5-fold theo cột `fold` có sẵn (PredefinedSplit). Toàn bộ pipeline, kể cả TfidfVectorizer,
       được fit lại trong từng fold. Báo Macro F1 trung bình ± độ lệch chuẩn qua 5 fold.
- val: fit trên toàn bộ train, dự đoán val một lần, báo Macro F1 kèm KTC 95% bootstrap (#15).
Mỗi mô hình chạy xong ghi một dòng vào reports/progress1/results.csv qua append_result.

    python -m src.models.run_baseline --mode cv  --nguoi Hiệp --ma B8
    python -m src.models.run_baseline --mode val --nguoi Hiệp --ma B8 --models lr
    python -m src.models.run_baseline --mode cv --no-log          # chạy thử, không ghi results.csv (chỉ cv)

Chỗ mở cho biến thể (không cần sửa lõi), dùng qua Python:
    run_cv(train, text_col="text_base")                    # đổi cột văn bản
    run_cv(train, transform=my_fn)                          # hàm str -> str áp lên từng văn bản (#30, #23)
    run_cv(train, extra=my_transformer)                     # ma trận đặc trưng ngoài, ghép cạnh TF-IDF (#39)
    run_val(train, val_other)                               # DataFrame val khác (#21)
`extra` là một transformer kiểu sklearn nhận DataFrame (đã bỏ các cột nhãn) và trả về ma trận (n, k). Nó được fit lại
trong từng fold cùng TF-IDF, nên mọi thống kê nó học (phân vị, scaler...) chỉ đến từ phần train
(luật 1 ở #4). Hàm không cần học gì thì bọc bằng sklearn.preprocessing.FunctionTransformer.
"""
import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.data.text import LABEL_COLS
from src.eval.evaluate import (
    N_BOOT,
    RESULTS_CSV,
    SEED,
    append_result,
    evaluate,
    f1_per_class,
    format_report,
    macro_f1,
)

TEXT_COL = "text"
MODELS = ("lr", "majority", "stratified")
# Văn bản P0 chưa tách từ: mỗi token là một âm tiết. Giữ token 1 ký tự ("ở", "y"...) và lấy
# bigram âm tiết để bắt được từ ghép hai âm tiết.
TFIDF_PARAMS = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
LR_PARAMS = dict(C=1.0, max_iter=2000)
CHANCE_WARN = 0.40          # Macro F1 của LR dưới mức này thì nhiều khả năng dữ liệu/nhãn bị ghép sai


def _select_text(df: pd.DataFrame, text_col: str, transform: Callable[[str], str] | None) -> pd.Series:
    if text_col not in df:
        raise ValueError(f"text column {text_col!r} not in DataFrame")
    texts = df[text_col].astype(str)
    return texts.map(transform) if transform is not None else texts


def _merge(defaults: dict, override: dict | None, name: str) -> dict:
    """Tham số mặc định, ghi đè bằng override; báo lỗi nếu override có khóa lạ (gõ sai tên tham số)."""
    override = dict(override or {})
    allowed = {"tfidf": TfidfVectorizer, "lr": LogisticRegression}[name]().get_params()
    unknown = set(override) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {name} params {sorted(unknown)}")
    return {**defaults, **override}


def build_pipeline(model: str = "lr", text_col: str = TEXT_COL, transform: Callable[[str], str] | None = None,
                   extra: TransformerMixin | None = None, seed: int = SEED,
                   tfidf_params: dict | None = None, lr_params: dict | None = None) -> Pipeline:
    """Pipeline chưa fit, nhận DataFrame. model: "lr", "majority" (lớp đa số), "stratified" (ngẫu nhiên phân tầng).

    tfidf_params / lr_params ghi đè TFIDF_PARAMS / LR_PARAMS, ví dụ {"ngram_range": (1, 1)},
    {"C": 10, "class_weight": "balanced"} (lưới tham số của B8, #20).
    """
    if model == "majority":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
    if model == "stratified":
        return Pipeline([("clf", DummyClassifier(strategy="stratified", random_state=seed))])
    if model != "lr":
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    text = Pipeline([
        ("select", FunctionTransformer(_select_text, kw_args={"text_col": text_col, "transform": transform})),
        ("tfidf", TfidfVectorizer(**_merge(TFIDF_PARAMS, tfidf_params, "tfidf"))),
    ])
    parts = [("text", text)] + ([("extra", extra)] if extra is not None else [])
    return Pipeline([("features", FeatureUnion(parts)),
                     ("clf", LogisticRegression(**_merge(LR_PARAMS, lr_params, "lr"), random_state=seed))])


def describe(model: str = "lr", text_col: str = TEXT_COL, transform: Callable | None = None,
             extra: TransformerMixin | None = None, tfidf_params: dict | None = None,
             lr_params: dict | None = None) -> str:
    """Mô tả ngắn cho cột mo_ta của results.csv. Tham số LR chỉ ghi khi khác mặc định."""
    if model == "majority":
        return "Dummy most_frequent"
    if model == "stratified":
        return "Dummy stratified random"
    lo, hi = _merge(TFIDF_PARAMS, tfidf_params, "tfidf")["ngram_range"]
    lr = _merge(LR_PARAMS, lr_params, "lr")
    clf = "LR"
    if lr["C"] != LR_PARAMS["C"]:
        clf += f" C={lr['C']:g}"
    if lr.get("class_weight"):
        clf += f" class_weight={lr['class_weight']}"
    desc = f"TF-IDF syllable {lo}-{hi}gram + {clf} ({text_col}"
    if transform is not None:
        desc += f", transform={getattr(transform, '__name__', type(transform).__name__)}"
    if extra is not None:
        desc += f", extra={type(extra).__name__}"
    return desc + ")"


def _check_labels(df: pd.DataFrame, name: str) -> None:
    bad = set(df["label"]) - set(LABELS)
    if bad:
        raise ValueError(f"{name}: unknown labels {sorted(bad)}")


def _inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ các cột nhãn (Task 1–3) trước khi đưa vào pipeline, để `extra` không thể đọc nhãn."""
    return df.drop(columns=[c for c in LABEL_COLS if c in df])


def run_cv(train: pd.DataFrame, model: str = "lr", text_col: str = TEXT_COL,
           transform: Callable[[str], str] | None = None, extra: TransformerMixin | None = None,
           seed: int = SEED, tfidf_params: dict | None = None, lr_params: dict | None = None) -> dict:
    """5-fold CV theo cột `fold`; pipeline fit lại từ đầu trong từng fold.

    Trả về: model, mode, desc, fold_scores, macro_f1 (trung bình), std (độ lệch chuẩn mẫu, ddof=1),
    f1_<nhãn> (trung bình qua fold), pred (dự đoán out-of-fold, cùng thứ tự với train).
    """
    params = dict(tfidf_params=tfidf_params, lr_params=lr_params)
    _check_labels(train, "train")
    fold = train["fold"].to_numpy()
    if (fold < 0).any():
        raise ValueError("train has rows with fold -1; pass the train split only")
    X, y = _inputs(train), train["label"].to_numpy()
    pred = np.empty(len(train), dtype=object)
    scores, per_class = [], []
    for tr, te in PredefinedSplit(fold).split():
        pipe = build_pipeline(model, text_col, transform, extra, seed, **params)
        pipe.fit(X.iloc[tr], y[tr])
        pred[te] = pipe.predict(X.iloc[te])
        scores.append(macro_f1(y[te], pred[te]))
        per_class.append(f1_per_class(y[te], pred[te]))
    return {"model": model, "mode": "cv", "desc": describe(model, text_col, transform, extra, **params),
            "fold_scores": scores, "macro_f1": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)),
            **{f"f1_{label}": float(np.mean([f[label] for f in per_class])) for label in LABELS},
            "pred": pred}


def run_val(train: pd.DataFrame, val: pd.DataFrame, model: str = "lr", text_col: str = TEXT_COL,
            transform: Callable[[str], str] | None = None, extra: TransformerMixin | None = None,
            n: int = N_BOOT, seed: int = SEED, tfidf_params: dict | None = None,
            lr_params: dict | None = None) -> dict:
    """Fit trên toàn bộ train, dự đoán val một lần. val có thể là bất kỳ DataFrame nào cùng cột (#21).

    Trả về: model, mode, desc, report (từ evaluate(): macro_f1, ci_low, ci_high, f1_*, confusion), pred.
    """
    _check_labels(train, "train")
    _check_labels(val, "val")
    params = dict(tfidf_params=tfidf_params, lr_params=lr_params)
    pipe = build_pipeline(model, text_col, transform, extra, seed, **params)
    pipe.fit(_inputs(train), train["label"].to_numpy())
    pred = pipe.predict(_inputs(val))
    report = evaluate(val["label"].to_numpy(), pred, n=n, seed=seed)
    return {"model": model, "mode": "val", "desc": describe(model, text_col, transform, extra, **params),
            "macro_f1": report["macro_f1"], "report": report, "pred": pred}


def format_result(result: dict) -> str:
    """Kết quả dạng chữ (tiếng Anh) để in ra terminal."""
    head = f"[{result['mode']}] {result['model']}: {result['desc']}"
    if result["mode"] == "val":
        return f"{head}\n{format_report(result['report'])}"
    folds = ", ".join(f"{s:.4f}" for s in result["fold_scores"])
    lines = [head, f"Macro F1 = {result['macro_f1']:.4f} +/- {result['std']:.4f}  (folds: {folds})"]
    lines += [f"  F1 {label:<8} = {result[f'f1_{label}']:.4f}" for label in LABELS]
    return "\n".join(lines)


def log_result(result: dict, *, nguoi: str, ma: str, version: str = VERSION, gia_thuyet: str = "",
               ghi_chu: str = "", delta_f1_p0: str = "", path: Path = RESULTS_CSV) -> dict:
    """Ghi một dòng vào results.csv. cv: macro_f1 trung bình, std vào ghi_chu, không có KTC. val: kèm KTC.

    delta_f1_p0: ΔMacro F1 so với P0 (#23, #30, #39), ví dụ f"{delta:+.4f}"; ghi thẳng vào cột cùng tên.
    """
    meta = dict(nguoi=nguoi, ma=ma, mo_ta=result["desc"], gia_thuyet=gia_thuyet,
                phien_ban_du_lieu=version, che_do=result["mode"], delta_f1_p0=delta_f1_p0)
    if result["mode"] == "val":
        return append_result(result["report"], path=path, ghi_chu=ghi_chu, **meta)
    note = f"std {result['std']:.4f}; folds " + " ".join(f"{s:.4f}" for s in result["fold_scores"])
    return append_result(path=path, macro_f1=f"{result['macro_f1']:.4f}",
                         **{f"f1_{label}": f"{result[f'f1_{label}']:.4f}" for label in LABELS},
                         ghi_chu=f"{ghi_chu}; {note}" if ghi_chu else note, **meta)


def main(argv: list[str] | None = None) -> list[dict]:
    parser = argparse.ArgumentParser(description="TF-IDF + LR baseline with majority / stratified dummies.")
    parser.add_argument("--mode", choices=("cv", "val"), required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--text-col", default=TEXT_COL)
    parser.add_argument("--version", default=VERSION, help="data version (default: current)")
    parser.add_argument("--splits-dir", type=Path, default=None,
                        help="folder with train.csv/val.csv (default data/splits/<version>; on Kaggle "
                             "/kaggle/input/vijobguard-data)")
    parser.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples (val mode)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--nguoi", default="", help="results.csv: who ran it")
    parser.add_argument("--ma", default="", help="results.csv: figure/table code, e.g. B8")
    parser.add_argument("--gia-thuyet", default="", help="results.csv: hypothesis written before running")
    parser.add_argument("--ghi-chu", default="", help="results.csv: free note")
    parser.add_argument("--results", type=Path, default=RESULTS_CSV, help=argparse.SUPPRESS)
    parser.add_argument("--no-log", action="store_true", help="do not write to results.csv")
    args = parser.parse_args(argv)
    if args.mode == "val" and args.no_log:
        parser.error("--no-log is only allowed with --mode cv: val is run once and every val run "
                     "must be logged in results.csv (#4)")
    if not args.no_log and not (args.nguoi.strip() and args.ma.strip()):
        parser.error("--nguoi and --ma are required to write results.csv (or pass --no-log)")

    train = load_data("train", args.version, args.splits_dir)
    val = load_data("val", args.version, args.splits_dir) if args.mode == "val" else None
    results = []
    for model in args.models:
        if args.mode == "cv":
            res = run_cv(train, model, args.text_col, seed=args.seed)
        else:
            res = run_val(train, val, model, args.text_col, n=args.n, seed=args.seed)
        print(format_result(res), end="\n\n")
        if model == "lr" and res["macro_f1"] < CHANCE_WARN:
            print(f"WARNING: LR Macro F1 {res['macro_f1']:.3f} is close to chance (~0.33). "
                  "Data or labels are probably misaligned; tell Phuoc before going further.\n")
        if not args.no_log:
            log_result(res, nguoi=args.nguoi, ma=args.ma, version=args.version,
                       gia_thuyet=args.gia_thuyet, ghi_chu=args.ghi_chu, path=args.results)
        results.append(res)
    if not args.no_log:
        print(f"Wrote {len(results)} row(s) to {args.results}")
    return results


if __name__ == "__main__":
    main()
