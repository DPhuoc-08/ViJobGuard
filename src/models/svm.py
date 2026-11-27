"""M1 (#123): TF-IDF + Linear SVM (LinearSVC bọc CalibratedClassifierCV), chọn bằng CV, val MỘT lần.

Cùng khuôn với B8 (src/models/b8_baseline.py) để hai họ mô hình so được với nhau:
1. Lưới 12 cấu hình giống B8: n-gram (1,1)/(1,2) × C ∈ {0,1; 1; 10} × class_weight None/balanced.
   Mỗi cấu hình chạy 5-fold CV theo cột `fold`; TF-IDF và bộ hiệu chuẩn fit lại trong từng fold.
2. LinearSVC không có xác suất, nên bọc CalibratedClassifierCV(method="sigmoid", cv=3). Hiệu chuẩn chạy bên trong
   phần train của fold (cross-fit nội bộ), không thấy fold giữ lại. Nhãn dự đoán = argmax xác suất (docs/pred_format.md),
   dùng thống nhất cho Macro F1 và cho file dự đoán.
3. Chọn cấu hình có Macro F1 CV trung bình cao nhất (hòa → cấu hình đứng trước trong GRID, đơn giản trước).
4. Val chạy một lần cho cấu hình đã chọn (KTC 95% bootstrap; hiệu số với B8 bằng bootstrap có cặp).
5. Ghi preds/svm/{oof,val,oof_page,oof_post}.csv. oof_page, oof_post (kế hoạch v4): mô hình của từng fold
   dự đoán thêm fold giữ lại ở hai dạng phụ; chỉ dự đoán, không huấn luyện thêm, không chạy val cho hai dạng này.
6. results.csv: 12 dòng cv + 1 dòng val, ghi SAU CÙNG; nếu đã có dòng val mã M1 thì script dừng trước khi đọc val.

    python -m src.models.svm --cv-only                         # xem trước lưới; không đọc val, không ghi gì
    python -m src.models.svm --nguoi Hiệp --gia-thuyet "..."   # chạy thật
    python -m src.models.svm --formats-only                    # chỉ đọc preds/svm/oof*.csv, sinh lại mục 4 của M1_svm.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data.clean import format_texts
from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.eval.compare import OUT_DIR, aligned_labels, formats_table
from src.eval.evaluate import N_BOOT, RESULTS_CSV, SEED, confusion, evaluate, f1_per_class, macro_f1
from src.eval.preds import OOF_KINDS, PREDS_DIR, PROB_COLS, proba_in_label_order, write_preds
from src.models.b8_baseline import GRID, config_name, confusion_notes, logged_val_rows, pick_best
from src.models.run_baseline import TEXT_COL, TFIDF_PARAMS, _check_labels, _inputs, _select_text, log_result

MA = "M1"
MODEL_ID = "svm"
CALIBRATION = dict(method="sigmoid", cv=3)
FIG_NAME = "M1_confusion.png"
MD_NAME = "M1_svm.md"
B8_VAL_MACRO_F1 = 0.6548          # B8 trên val (preds/b8_lr/val.csv), để tham chiếu trong bảng


def build_svm(cfg: dict, text_col: str = TEXT_COL, seed: int = SEED) -> Pipeline:
    """Pipeline chưa fit, nhận DataFrame: chọn cột văn bản → TF-IDF → LinearSVC hiệu chuẩn (xác suất)."""
    from sklearn.preprocessing import FunctionTransformer

    svc = LinearSVC(C=cfg["C"], class_weight=cfg["class_weight"], random_state=seed, max_iter=10000)
    return Pipeline([
        ("select", FunctionTransformer(_select_text, kw_args={"text_col": text_col, "transform": None})),
        ("tfidf", TfidfVectorizer(**{**TFIDF_PARAMS, "ngram_range": tuple(cfg["ngram_range"])})),
        ("clf", CalibratedClassifierCV(svc, **CALIBRATION)),
    ])


def describe(cfg: dict, text_col: str = TEXT_COL) -> str:
    lo, hi = cfg["ngram_range"]
    cw = f" class_weight={cfg['class_weight']}" if cfg["class_weight"] else ""
    return (f"TF-IDF syllable {lo}-{hi}gram + LinearSVC C={cfg['C']:g}{cw}, "
            f"{CALIBRATION['method']} calibration cv={CALIBRATION['cv']} ({text_col})")


def argmax_labels(proba: np.ndarray, classes) -> np.ndarray:
    """Nhãn = argmax xác suất theo thứ tự LABELS; hòa thì lấy nhãn đứng trước (như predicted_labels của preds.py)."""
    return np.asarray(LABELS, dtype=object)[proba_in_label_order(proba, classes).argmax(axis=1)]


def oof_cv(train: pd.DataFrame, cfg: dict, text_col: str = TEXT_COL, seed: int = SEED,
           formats: tuple[str, ...] = ()) -> dict:
    """5-fold CV theo cột `fold` cho một cấu hình; pipeline (TF-IDF + hiệu chuẩn) fit lại từ đầu trong từng fold.

    `formats`: các dạng phụ ("page", "post"); mô hình của fold đã fit dự đoán thêm fold giữ lại ở các dạng này
    (chỉ predict_proba, không fit thêm). Trả về dict: fold_scores, macro_f1, std, f1_<nhãn> (trung bình qua fold),
    pred (nhãn OOF), proba {"structured": (n,3), <dạng phụ>: (n,3)} theo thứ tự LABELS.
    """
    _check_labels(train, "train")
    fold = train["fold"].to_numpy()
    if (fold < 0).any():
        raise ValueError("train has rows with fold -1; pass the train split only")
    X, y = _inputs(train), train["label"].to_numpy()
    alt = {f: _inputs(train.assign(**{text_col: format_texts(train, f)})) for f in formats}
    proba = {f: np.zeros((len(train), len(LABELS))) for f in ("structured", *formats)}
    pred = np.empty(len(train), dtype=object)
    scores, per_class = [], []
    for tr, te in PredefinedSplit(fold).split():
        pipe = build_svm(cfg, text_col, seed)
        pipe.fit(X.iloc[tr], y[tr])
        proba["structured"][te] = proba_in_label_order(pipe.predict_proba(X.iloc[te]), pipe.classes_)
        for f in formats:
            proba[f][te] = proba_in_label_order(pipe.predict_proba(alt[f].iloc[te]), pipe.classes_)
        pred[te] = argmax_labels(proba["structured"][te], LABELS)
        scores.append(macro_f1(y[te], pred[te]))
        per_class.append(f1_per_class(y[te], pred[te]))
    return {"mode": "cv", "desc": describe(cfg, text_col), "fold_scores": scores,
            "macro_f1": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)),
            **{f"f1_{lab}": float(np.mean([f[lab] for f in per_class])) for lab in LABELS},
            "pred": pred, "proba": proba}


def grid_cv(train: pd.DataFrame, grid=GRID, text_col: str = TEXT_COL, seed: int = SEED,
            verbose: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    """CV cho từng cấu hình. Trả về (bảng theo thứ tự grid, danh sách kết quả oof_cv)."""
    rows, results = [], []
    for i, cfg in enumerate(grid):
        res = oof_cv(train, cfg, text_col, seed)
        results.append(res)
        rows.append({"config": i, "ngram": f"({cfg['ngram_range'][0]},{cfg['ngram_range'][1]})", "C": cfg["C"],
                     "class_weight": cfg["class_weight"] or "None", "macro_f1": res["macro_f1"], "std": res["std"],
                     **{f"f1_{lab}": res[f"f1_{lab}"] for lab in LABELS}})
        if verbose:
            print(f"[{i + 1:2d}/{len(grid)}] {config_name(cfg):<45} Macro F1 = {res['macro_f1']:.4f} "
                  f"+/- {res['std']:.4f}", flush=True)
    return pd.DataFrame(rows), results


def run_val(train: pd.DataFrame, val: pd.DataFrame, cfg: dict, text_col: str = TEXT_COL, n: int = N_BOOT,
            seed: int = SEED, base_pred=None) -> dict:
    """Fit trên toàn bộ train, dự đoán val một lần. `base_pred`: nhãn dự đoán của mô hình đối chứng (B8) trên cùng val."""
    _check_labels(train, "train")
    _check_labels(val, "val")
    pipe = build_svm(cfg, text_col, seed)
    pipe.fit(_inputs(train), train["label"].to_numpy())
    proba = proba_in_label_order(pipe.predict_proba(_inputs(val)), pipe.classes_)
    pred = argmax_labels(proba, LABELS)
    report = evaluate(val["label"].to_numpy(), pred, y_pred_base=base_pred, n=n, seed=seed)
    return {"mode": "val", "desc": describe(cfg, text_col), "macro_f1": report["macro_f1"], "report": report,
            "pred": pred, "proba": proba}


def b8_val_labels(val: pd.DataFrame, preds_dir: Path = PREDS_DIR) -> np.ndarray:
    """Nhãn dự đoán của B8 trên val, theo thứ tự của val (đọc preds/b8_lr/val.csv, đối chứng ghép cặp)."""
    from src.eval.preds import predicted_labels, read_preds

    df = read_preds("b8_lr", "val", val["recruitment_id"], preds_dir=preds_dir).set_index("recruitment_id")
    return predicted_labels(df.loc[val["recruitment_id"].astype(str)])


def write_all(train: pd.DataFrame, val: pd.DataFrame, best_res: dict, val_res: dict,
              preds_dir: Path = PREDS_DIR) -> list[Path]:
    ids, folds = train["recruitment_id"], train["fold"].to_numpy()
    paths = [write_preds(MODEL_ID, "val", val["recruitment_id"], val_res["proba"], preds_dir=preds_dir)]
    for kind, key in (("oof", "structured"), ("oof_page", "page"), ("oof_post", "post")):
        paths.append(write_preds(MODEL_ID, kind, ids, best_res["proba"][key], fold=folds, preds_dir=preds_dir))
    return paths


def formats_cv(truth: pd.DataFrame, labels_by_kind: dict[str, np.ndarray]) -> pd.DataFrame:
    """Mục 4: Macro F1 từng dạng đầu vào = trung bình ± sd qua 5 fold, hiệu số so với structured tính trong từng fold
    (cùng cách với B24, src/eval/compare.py). labels_by_kind: {oof, oof_page, oof_post: nhãn theo thứ tự dòng của truth}."""
    return formats_table(truth, {MODEL_ID: labels_by_kind})


def formats_from_preds(truth: pd.DataFrame, preds_dir: Path = PREDS_DIR) -> pd.DataFrame:
    """Như formats_cv nhưng đọc preds/svm/oof*.csv đã ghi: không fit, không đọc val."""
    return formats_cv(truth, {k: aligned_labels(MODEL_ID, k, truth, preds_dir) for k in OOF_KINDS})


def formats_section(table: pd.DataFrame, n_folds: int = 5) -> str:
    lines = ["## 4. Input formats (OOF of the selected configuration, prediction only)\n",
             "Same fold models, held-out fold rendered as `page` / `post` (plan v4); no val run for these. "
             f"Macro F1 is the mean ± sd over the {n_folds} folds (same as section 1 and B24); difference = format − structured, "
             "computed inside each fold. No bootstrap CI (near-duplicate clusters).\n",
             "| input format | Macro F1 CV (mean ± sd) | difference vs structured | folds worse |", "|---|---|---|---|"]
    for r in table.itertuples():
        delta = "—" if np.isnan(r.delta) else f"{r.delta:+.4f} ± {r.delta_std:.4f}"
        worse = "—" if np.isnan(r.folds_worse) else f"{int(r.folds_worse)}/{n_folds}"
        lines.append(f"| {r.input_format} | {r.macro_f1:.4f} ± {r.std:.4f} | {delta} | {worse} |")
    return "\n".join(lines) + "\n"


def replace_formats_section(md: str, table: pd.DataFrame, n_folds: int = 5) -> str:
    """Thay mục 4 trong M1_svm.md đã có, giữ nguyên các mục khác và phần Nhận xét."""
    start, end = md.index("## 4. Input formats"), md.index("## Nhận xét")
    return md[:start] + formats_section(table, n_folds) + "\n" + md[end:]


def _fmt_ci(rep: dict) -> str:
    return f"{rep['macro_f1']:.4f} [{rep['ci_low']:.4f}, {rep['ci_high']:.4f}]"


def to_markdown(table: pd.DataFrame, best: int, cm: pd.DataFrame, rep: dict, n_val: int, version: str = VERSION,
                gia_thuyet: str = "", text_col: str = TEXT_COL, n: int = N_BOOT, seed: int = SEED,
                formats: pd.DataFrame | None = None) -> str:
    """M1_svm.md: lưới tham số đã thử và cấu hình chọn (góp vào B19), kết quả val, confusion matrix, chỗ viết nhận xét."""
    b = table.iloc[best]
    within = table[table["macro_f1"] >= b["macro_f1"] - b["std"]]
    lines = [f"# M1: TF-IDF + calibrated Linear SVM (train {version} → val {version})\n",
             f"Hypothesis (registry, written before running): {gia_thuyet or '_(not recorded)_'}\n",
             "## 1. Parameters tried (5-fold CV on train, `fold` column, TF-IDF and calibration refit inside each fold)\n",
             f"{len(table)} configurations (same grid as B8); selected by mean CV Macro F1. Text column `{text_col}`, "
             f"syllable n-grams, `min_df=2`, `sublinear_tf`; `LinearSVC` wrapped in `CalibratedClassifierCV` "
             f"(`{CALIBRATION['method']}`, cv={CALIBRATION['cv']}) so it outputs probabilities; predicted label = argmax. "
             "Sorted by Macro F1.\n",
             "| # | n-gram | C | class_weight | Macro F1 CV (mean ± sd) | F1 clean | F1 warning | F1 seeding |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table.sort_values("macro_f1", ascending=False, kind="stable").itertuples():
        mark = " **(selected)**" if r.config == b["config"] else ""
        lines.append(f"| {r.config + 1}{mark} | {r.ngram} | {r.C:g} | {r.class_weight} | "
                     f"{r.macro_f1:.4f} ± {r.std:.4f} | {r.f1_clean:.4f} | {r.f1_warning:.4f} | {r.f1_seeding:.4f} |")
    lines += ["", f"Selected: n-gram {b['ngram']}, C={b['C']:g}, class_weight={b['class_weight']}. "
              f"{len(within)} of {len(table)} configurations are within one sd of the best "
              f"({b['macro_f1'] - b['std']:.4f}), so the CV ranking among them is not decisive.\n",
              f"## 2. Val ({n_val:,} posts, run once)\n",
              f"Macro F1 with 95% bootstrap CI ({n} resamples, seed {seed}): **{_fmt_ci(rep)}**. "
              "Per-class F1: " + ", ".join(f"{lab} {rep[f'f1_{lab}']:.4f}" for lab in LABELS) + ".\n"]
    if "delta_ci_low" in rep:
        lines.append(f"Difference SVM − B8 (TF-IDF + LR, val Macro F1 {B8_VAL_MACRO_F1}): {rep['delta']:+.4f} "
                     f"[{rep['delta_ci_low']:+.4f}, {rep['delta_ci_high']:+.4f}] (paired bootstrap).\n")
    share = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    lines += ["## 3. Confusion matrix (val)\n", f"![M1 confusion matrix]({FIG_NAME})\n",
              "Each cell: count (share of the row).\n",
              "| true \\ pred | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    lines += [f"| {t} | " + " | ".join(f"{int(cm.loc[t, p])} ({share.loc[t, p]:.1%})" for p in LABELS) + " |"
              for t in LABELS]
    lines += ["", "Errors, largest share of the true class first:\n"]
    lines += [f"- {note}" for note in confusion_notes(cm)]
    if formats is not None:
        lines += ["", formats_section(formats)]
    lines += ["", "## Nhận xét\n",
              "_(Viết sau khi đọc bảng: SVM so với B8 theo hiệu số và KTC; cấu hình nào thắng so với sd; "
              "giả thuyết đúng hay sai.)_\n"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="M1: 12-config CV grid for TF-IDF + calibrated Linear SVM, then one val run.")
    ap.add_argument("--cv-only", action="store_true", help="preview the grid only; no val, no files, no results.csv")
    ap.add_argument("--formats-only", action="store_true",
                    help="read preds/svm/oof*.csv and rewrite section 4 of M1_svm.md; no fit, no val, no results.csv")
    ap.add_argument("--nguoi", default="", help="results.csv: who ran it (required unless --cv-only)")
    ap.add_argument("--gia-thuyet", default="", help="hypothesis written in the registry before running")
    ap.add_argument("--text-col", default=TEXT_COL)
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--results", type=Path, default=RESULTS_CSV, help=argparse.SUPPRESS)
    ap.add_argument("--preds-dir", type=Path, default=PREDS_DIR, help=argparse.SUPPRESS)
    ap.add_argument("--figures-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.formats_only:
        md_path = Path(args.figures_dir or OUT_DIR) / MD_NAME      # M1_svm.md nằm ở reports/progress2/figures
        table = formats_from_preds(load_data("train", args.version, args.splits_dir), args.preds_dir)
        md_path.write_text(replace_formats_section(md_path.read_text(encoding="utf-8"), table), encoding="utf-8")
        print(f"Rewrote section 4 of {md_path} from {args.preds_dir / MODEL_ID}/oof*.csv (no fit, val not read)")
        return {"formats": table}
    if not args.cv_only:
        if not args.nguoi.strip():
            ap.error("--nguoi is required to write results.csv (use --cv-only to preview the grid)")
        if not args.gia_thuyet.strip():
            ap.error("--gia-thuyet is required: write the hypothesis in the registry before the one val run")
        done = logged_val_rows(args.results, MA)
        if len(done):
            ap.error(f"results.csv already has {len(done)} val row(s) with ma={MA}. Val is run once (#4); not running it again.")

    train = load_data("train", args.version, args.splits_dir)
    print(f"Grid: {len(GRID)} configurations x 5 folds on train ({len(train):,} posts)")
    table, results = grid_cv(train, GRID, args.text_col, args.seed, verbose=True)
    best = pick_best(table)
    print(f"\nBest by CV Macro F1: {config_name(GRID[best])} = {table.loc[best, 'macro_f1']:.4f} "
          f"+/- {table.loc[best, 'std']:.4f}")
    if args.cv_only:
        print("\n--cv-only: val not read, nothing written.")
        return {"grid": table, "best": best}

    # Mô hình của từng fold (cấu hình đã chọn) dự đoán thêm hai dạng phụ; kết quả dạng có cấu trúc phải trùng lưới.
    best_res = oof_cv(train, GRID[best], args.text_col, args.seed, formats=("page", "post"))
    gap = float(np.abs(best_res["proba"]["structured"] - results[best]["proba"]["structured"]).max())
    if gap > 1e-9:
        raise SystemExit(f"refit of the selected configuration differs from the grid run (max |dp| = {gap:.2e})")
    formats = formats_cv(train, {kind: argmax_labels(best_res["proba"][key], LABELS)
                                 for kind, key in (("oof", "structured"), ("oof_page", "page"), ("oof_post", "post"))})

    val = load_data("val", args.version, args.splits_dir)
    base_pred = b8_val_labels(val, args.preds_dir)
    val_res = run_val(train, val, GRID[best], args.text_col, args.n, args.seed, base_pred=base_pred)
    rep = val_res["report"]
    print(f"\nVal (run once), SVM: Macro F1 = {_fmt_ci(rep)}")
    if "delta" in rep:
        print(f"SVM - B8 on val: {rep['delta']:+.4f} [{rep['delta_ci_low']:+.4f}, {rep['delta_ci_high']:+.4f}]")

    from src.eval.evaluate import plot_confusion
    from src.viz.style import FIGURES_DIR, save_fig

    figures_dir = args.figures_dir or FIGURES_DIR
    y_val = val["label"].to_numpy()
    cm = confusion(y_val, val_res["pred"])
    ax = plot_confusion(y_val, val_res["pred"], title=f"M1: TF-IDF + SVM on val (Macro F1 = {rep['macro_f1']:.3f})")
    fig_path = save_fig(ax.figure, FIG_NAME, figures_dir=figures_dir, close=True)
    md_path = Path(figures_dir) / MD_NAME
    md_path.write_text(to_markdown(table, best, cm, rep, len(val), args.version, args.gia_thuyet, args.text_col,
                                   args.n, args.seed, formats), encoding="utf-8")
    print(f"Saved {fig_path}\nSaved {md_path}")
    for path in write_all(train, val, best_res, val_res, args.preds_dir):
        print(f"Wrote {path}")

    # Ghi results.csv sau cùng: chốt chặn "val chỉ chạy một lần" dựa vào dòng val.
    meta = dict(nguoi=args.nguoi, ma=MA, version=args.version, path=args.results)
    for i, res in enumerate(results):
        log_result(res, ghi_chu=f"M1 grid {i + 1}/{len(GRID)}" + ("; selected" if i == best else ""), **meta)
    log_result(val_res, gia_thuyet=args.gia_thuyet,
               ghi_chu=f"best of {len(GRID)} by CV Macro F1 ({table.loc[best, 'macro_f1']:.4f} "
                       f"+/- {table.loc[best, 'std']:.4f})", **meta)
    print(f"Wrote {len(results) + 1} row(s) to {args.results}")
    return {"grid": table, "best": best, "val": val_res, "formats": formats}


if __name__ == "__main__":
    main()
