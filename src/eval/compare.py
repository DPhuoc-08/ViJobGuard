"""So sánh các mô hình từ file dự đoán chung (#112, mã E1, B18, H12). Định dạng file: docs/pred_format.md.

Với tập val (mọi mô hình cùng một tập tin):
- B18: Macro F1 + KTC 95% bootstrap (1.000 lần, lấy mẫu lại theo tin), accuracy, P/R/F1 từng lớp;
  kèm hiệu số Macro F1 so với mô hình gốc bằng paired bootstrap (cùng mẫu tin cho cả hai mô hình).
- H12: ma trận nhầm lẫn của mọi mô hình trong một hình, thang màu 0-1 giống nhau.
Với oof (dự đoán CV trên train): Macro F1 trung bình ± độ lệch chuẩn qua 5 fold, không có KTC, vì train có các cụm
tin gần trùng nên bootstrap theo tin cho KTC quá hẹp (luật 3 ở #4).

Dạng đầu vào (kế hoạch v4, mục 5): `--kind oof_page` / `oof_post` so các mô hình trên cùng một dạng phụ; `--formats`
so mỗi mô hình trên cả ba dạng (oof, oof_page, oof_post) cùng tin, cùng fold: Macro F1 từng dạng và hiệu số so với
dạng có cấu trúc tính trong từng fold rồi lấy trung bình ± độ lệch chuẩn (bảng thăm dò cho B24; KTC theo cụm do #126).

    python -m src.eval.compare --models b8_lr svm phobert --base b8_lr
    python -m src.eval.compare --kind oof --models b8_lr svm
    python -m src.eval.compare --kind oof_page --models b8_lr svm
    python -m src.eval.compare --formats --models b8_lr svm
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.eval.evaluate import (ALPHA, K, N_BOOT, SEED, _confusion_counts, _encode_pair, bootstrap_ci, confusion,
                               f1_per_class, macro_f1, paired_bootstrap, plot_confusion)
from src.eval.preds import FORMAT_OF, OOF_KINDS, PREDS_DIR, SPLIT_OF, path_of, predicted_labels, read_preds

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "progress2" / "figures"
TABLE_NAME = "B18_compare.md"
FIG_NAME = "H12_confusion.png"
FORMATS_TABLE_NAME = "B24_formats_cv.md"
CV_SUFFIX = {"oof": "_cv", "oof_page": "_cv_page", "oof_post": "_cv_post"}


def aligned_labels(model_id: str, kind: str, truth: pd.DataFrame, preds_dir: Path = PREDS_DIR) -> np.ndarray:
    """Nhãn dự đoán (argmax) của một mô hình, theo đúng thứ tự dòng của `truth` (có cột recruitment_id)."""
    folds = truth.set_index("recruitment_id")["fold"] if kind in OOF_KINDS else None
    df = read_preds(model_id, kind, truth["recruitment_id"], folds, preds_dir)
    pred = pd.Series(predicted_labels(df), index=df["recruitment_id"])
    return pred.loc[truth["recruitment_id"].astype(str)].to_numpy()


def per_class_prf(y_true, y_pred) -> dict[str, float]:
    """Precision, recall, F1 từng lớp và accuracy từ ma trận nhầm lẫn. Mẫu số 0 thì giá trị là 0."""
    cm = _confusion_counts(*_encode_pair(y_true, y_pred)).astype(float)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(axis=0), out=np.zeros(K), where=cm.sum(axis=0) > 0)
    rec = np.divide(tp, cm.sum(axis=1), out=np.zeros(K), where=cm.sum(axis=1) > 0)
    f1 = f1_per_class(y_true, y_pred)
    out = {"accuracy": float(tp.sum() / cm.sum())}
    for j, label in enumerate(LABELS):
        out[f"p_{label}"], out[f"r_{label}"], out[f"f1_{label}"] = float(prec[j]), float(rec[j]), f1[label]
    return out


def compare_table(y_true, preds: dict[str, np.ndarray], n: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Một dòng mỗi mô hình trên val: Macro F1, KTC 95% bootstrap, accuracy, P/R/F1 từng lớp."""
    rows = []
    for name, pred in preds.items():
        lo, hi = bootstrap_ci(y_true, pred, n=n, seed=seed)
        rows.append({"model": name, "macro_f1": macro_f1(y_true, pred), "ci_low": lo, "ci_high": hi,
                     **per_class_prf(y_true, pred)})
    return pd.DataFrame(rows)


def paired_table(y_true, preds: dict[str, np.ndarray], base: str, n: int = N_BOOT, seed: int = SEED,
                 alpha: float = ALPHA) -> pd.DataFrame:
    """Hiệu số Macro F1 (mô hình - base) trên cùng tập tin, paired bootstrap. `significant`: KTC không chứa 0."""
    if base not in preds:
        raise ValueError(f"base model {base!r} is not among {list(preds)}")
    rows = []
    for name, pred in preds.items():
        if name == base:
            continue
        r = paired_bootstrap(y_true, preds[base], pred, n=n, seed=seed, alpha=alpha)
        rows.append({"model": name, "base": base, "delta": r["delta"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                     "significant": not (r["ci_low"] <= 0 <= r["ci_high"])})
    return pd.DataFrame(rows, columns=["model", "base", "delta", "ci_low", "ci_high", "significant"])


def oof_table(truth: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """CV: Macro F1 từng fold, trung bình ± độ lệch chuẩn (ddof=1), F1 từng lớp trung bình qua fold. Không có KTC."""
    y, fold = truth["label"].to_numpy(), truth["fold"].to_numpy()
    rows = []
    for name, pred in preds.items():
        folds = sorted(set(fold))
        scores = [macro_f1(y[fold == f], pred[fold == f]) for f in folds]
        per = [f1_per_class(y[fold == f], pred[fold == f]) for f in folds]
        rows.append({"model": name, "macro_f1": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)),
                     **{f"f1_{lab}": float(np.mean([p[lab] for p in per])) for lab in LABELS}})
    return pd.DataFrame(rows)


def formats_table(truth: pd.DataFrame, preds: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Mỗi mô hình × dạng đầu vào: Macro F1 trung bình ± độ lệch chuẩn qua fold; với dạng phụ thêm hiệu số so với
    dạng có cấu trúc, ghép cặp trong từng fold (cùng tin), trung bình ± độ lệch chuẩn và số fold có hiệu số âm.

    preds: {model_id: {kind: nhãn dự đoán theo thứ tự dòng của truth}}, kind thuộc OOF_KINDS và phải có "oof".
    """
    y, fold = truth["label"].to_numpy(), truth["fold"].to_numpy()
    folds = sorted(set(fold))
    rows = []
    for name, by_kind in preds.items():
        if "oof" not in by_kind:
            raise ValueError(f"{name}: formats comparison needs the structured oof.csv")
        base = [macro_f1(y[fold == f], by_kind["oof"][fold == f]) for f in folds]
        for kind in OOF_KINDS:
            if kind not in by_kind:
                continue
            scores = [macro_f1(y[fold == f], by_kind[kind][fold == f]) for f in folds]
            row = {"model": name, "input_format": FORMAT_OF[kind], "macro_f1": float(np.mean(scores)),
                   "std": float(np.std(scores, ddof=1)), "delta": np.nan, "delta_std": np.nan, "folds_worse": np.nan}
            if kind != "oof":
                d = np.asarray(scores) - np.asarray(base)
                row.update(delta=float(d.mean()), delta_std=float(np.std(d, ddof=1)), folds_worse=int((d < 0).sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def formats_markdown(table: pd.DataFrame, n_rows: int, n_folds: int) -> str:
    lines = ["# B24 (CV, thăm dò): Macro F1 theo dạng đầu vào", "",
             f"Dự đoán out-of-fold trên {n_rows:,} tin train: mô hình của từng fold dự đoán fold giữ lại ở ba dạng đầu vào "
             "(kế hoạch v4, mục 5): có cấu trúc (`oof.csv`), trang tuyển dụng (`oof_page.csv`), bài đăng (`oof_post.csv`). "
             f"Hiệu số = dạng phụ - dạng có cấu trúc, tính trong từng fold rồi lấy trung bình ± độ lệch chuẩn qua {n_folds} "
             "fold. Không có KTC bootstrap theo tin vì train có các cụm tin gần trùng.", "",
             "| Mô hình | Dạng đầu vào | Macro F1 CV | Hiệu số so với có cấu trúc | Số fold kém hơn |", "|---|---|---|---|---|"]
    for r in table.itertuples():
        delta = "—" if np.isnan(r.delta) else f"{r.delta:+.4f} ± {r.delta_std:.4f}"
        worse = "—" if np.isnan(r.folds_worse) else f"{int(r.folds_worse)}/{n_folds}"
        lines.append(f"| `{r.model}` | {r.input_format} | {_f(r.macro_f1)} ± {_f(r.std)} | {delta} | {worse} |")
    return "\n".join(lines) + "\n"


def plot_confusion_grid(y_true, preds: dict[str, np.ndarray], normalize: str | None = "true"):
    """H12: ma trận nhầm lẫn của mọi mô hình, mỗi mô hình một ô, tối đa 3 ô mỗi hàng."""
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style

    apply_style()
    cols = min(3, len(preds))
    rows = -(-len(preds) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.4 * rows), squeeze=False)
    for ax, (name, pred) in zip(axes.ravel(), preds.items()):
        plot_confusion(y_true, pred, normalize=normalize, ax=ax, title=f"{name} (Macro F1 = {macro_f1(y_true, pred):.3f})")
    for ax in axes.ravel()[len(preds):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def _f(x: float) -> str:
    return f"{x:.4f}"


# Mô tả từng mô hình, theo model_id; to_markdown ghi các dòng này vào file B18 nên chạy lại không làm mất ghi chú.
# Mô hình không có ở đây (ví dụ mô hình kết hợp của #125) thì không có dòng ghi chú, thêm vào đây khi có id.
MODEL_NOTES = {
    "svm": "TF-IDF + Linear SVM đã hiệu chuẩn (M1)",
    "b8_lr": "TF-IDF + Logistic Regression (B8)",
    "phobert": "PhoBERT, một lần huấn luyện, seed 42; mô hình đóng băng (D14)",
    "phobert_ens": "PhoBERT, ensemble 3 seed (42, 43, 44); số chính cho RQ1",
}


def model_notes(models, base: str | None = None) -> list[str]:
    """Dòng ghi chú `model_id`: mô tả, theo thứ tự trong bảng; đánh dấu mô hình gốc của paired bootstrap."""
    lines = []
    for m in models:
        if m in MODEL_NOTES:
            lines.append(f"- `{m}`: {MODEL_NOTES[m]}" + ("; là mô hình gốc của paired bootstrap" if m == base else "") + ".")
    return lines


def to_markdown(table: pd.DataFrame, paired: pd.DataFrame | None, kind: str, n_rows: int, n_boot: int, seed: int,
                fig_name: str | None = None) -> str:
    cls = " | ".join(f"F1 {lab}" for lab in LABELS)
    lines = []
    if kind == "val":
        lines += [
            "# B18: So sánh các mô hình trên val",
            "",
            f"Mọi mô hình chấm trên cùng {n_rows:,} tin val, từ file `preds/<model_id>/val.csv` "
            f"(định dạng ở `docs/pred_format.md`). KTC 95%: bootstrap {n_boot:,} lần theo tin, seed {seed}.",
            "",
            *(notes := model_notes(table["model"], paired["base"].iloc[0] if paired is not None and len(paired) else None)),
            *([""] if notes else []),
            f"| Mô hình | Macro F1 [KTC 95%] | Accuracy | {cls} |",
            "|---|---|---|---|---|---|",
        ]
        for r in table.itertuples():
            lines.append(f"| `{r.model}` | {_f(r.macro_f1)} [{_f(r.ci_low)}, {_f(r.ci_high)}] | {_f(r.accuracy)} | "
                         f"{_f(r.f1_clean)} | {_f(r.f1_warning)} | {_f(r.f1_seeding)} |")
        lines += ["", "## Precision và recall từng lớp", "",
                  "| Mô hình | " + " | ".join(f"P {lab} | R {lab}" for lab in LABELS) + " |",
                  "|---|" + "---|" * (2 * K)]
        for r in table.itertuples():
            lines.append(f"| `{r.model}` | " + " | ".join(
                f"{_f(getattr(r, f'p_{lab}'))} | {_f(getattr(r, f'r_{lab}'))}" for lab in LABELS) + " |")
        if paired is not None and len(paired):
            lines += ["", "## Hiệu số Macro F1 so với mô hình gốc (paired bootstrap)", "",
                      "Cùng mẫu tin cho cả hai mô hình; hiệu số = mô hình - gốc. KTC chứa 0 thì chưa kết luận hai mô hình khác nhau.",
                      "", "| Mô hình | Gốc | Hiệu số Macro F1 | KTC 95% | KTC không chứa 0 |", "|---|---|---|---|---|"]
            for r in paired.itertuples():
                lines.append(f"| `{r.model}` | `{r.base}` | {r.delta:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | "
                             f"{'có' if r.significant else 'không'} |")
    else:
        lines += [
            "# B18 (CV): So sánh các mô hình trên train theo 5 fold"
            + ("" if kind == "oof" else f", dạng đầu vào `{FORMAT_OF[kind]}`"),
            "",
            f"Dự đoán out-of-fold từ `preds/<model_id>/{kind}.csv` trên {n_rows:,} tin. Macro F1 là trung bình ± độ lệch chuẩn "
            "qua 5 fold; không có KTC bootstrap vì train có các cụm tin gần trùng.",
            "",
            f"| Mô hình | Macro F1 CV | {cls} |",
            "|---|---|---|---|---|",
        ]
        for r in table.itertuples():
            lines.append(f"| `{r.model}` | {_f(r.macro_f1)} ± {_f(r.std)} | {_f(r.f1_clean)} | "
                         f"{_f(r.f1_warning)} | {_f(r.f1_seeding)} |")
    if fig_name:
        lines += ["", f"![H12 confusion matrices]({fig_name})", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    from src.data.split import load_data
    from src.viz.style import save_fig

    ap = argparse.ArgumentParser(description="B18 / H12: compare models from preds/<model_id>/{val,oof}.csv.")
    ap.add_argument("--models", nargs="+", required=True, help="model ids under preds/")
    ap.add_argument("--kind", choices=("val", *OOF_KINDS), default="val")
    ap.add_argument("--formats", action="store_true",
                    help="compare each model across input formats (oof, oof_page, oof_post) on the same folds")
    ap.add_argument("--base", default=None, help="base model id for paired bootstrap (default: the first model)")
    ap.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--version", default=None)
    ap.add_argument("--preds-dir", type=Path, default=PREDS_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    kw = {"version": args.version} if args.version else {}
    if args.formats:
        truth = load_data("train", **kw)
        by_model = {m: {k: aligned_labels(m, k, truth, args.preds_dir) for k in OOF_KINDS
                        if k == "oof" or path_of(m, k, args.preds_dir).exists()} for m in args.models}
        table = formats_table(truth, by_model)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / FORMATS_TABLE_NAME).write_text(
            formats_markdown(table, len(truth), truth["fold"].nunique()), encoding="utf-8")
        print(f"Saved {args.out_dir / FORMATS_TABLE_NAME}\n")
        print(table.round(4).to_string(index=False))
        return {"table": table, "paired": None}

    truth = load_data(SPLIT_OF[args.kind], **kw)
    preds = {m: aligned_labels(m, args.kind, truth, args.preds_dir) for m in args.models}
    y = truth["label"].to_numpy()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paired = None
    if args.kind == "val":
        table = compare_table(y, preds, args.n, args.seed)
        if len(preds) > 1:
            paired = paired_table(y, preds, args.base or args.models[0], args.n, args.seed)
    else:
        table = oof_table(truth, preds)
    fig_name = None
    if not args.no_fig:
        fig = plot_confusion_grid(y, preds)
        fig_name = FIG_NAME if args.kind == "val" else FIG_NAME.replace(".png", f"{CV_SUFFIX[args.kind]}.png")
        print(f"Saved {save_fig(fig, fig_name, figures_dir=args.out_dir, close=True)}")
    name = TABLE_NAME if args.kind == "val" else TABLE_NAME.replace(".md", f"{CV_SUFFIX[args.kind]}.md")
    md = to_markdown(table, paired, args.kind, len(truth), args.n, args.seed, fig_name)
    (args.out_dir / name).write_text(md, encoding="utf-8")
    print(f"Saved {args.out_dir / name}\n")
    print(table.round(4).to_string(index=False))
    if paired is not None and len(paired):
        print("\n" + paired.round(4).to_string(index=False))
    return {"table": table, "paired": paired}


if __name__ == "__main__":
    main()
