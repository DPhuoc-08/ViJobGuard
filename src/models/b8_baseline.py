"""B8 (#20, mục 5 của báo cáo): chọn cấu hình TF-IDF + LR bằng CV, rồi chạy val MỘT lần.

1. Lưới 12 cấu hình: n-gram (1,1) / (1,2) × C ∈ {0,1; 1; 10} × class_weight None / balanced.
   Mỗi cấu hình chạy 5-fold CV theo cột `fold` (run_cv của #16: pipeline fit lại trong từng fold).
2. Chọn cấu hình có Macro F1 CV trung bình cao nhất. Bằng nhau thì lấy cấu hình đứng trước trong GRID;
   GRID xếp từ đơn giản đến phức tạp (unigram trước, C nhỏ = phạt mạnh trước), nên hòa thì chọn cái đơn giản.
3. Chạy val một lần cho: LR tốt nhất, đoán lớp đa số, đoán ngẫu nhiên phân tầng (KTC 95% bootstrap).
4. Ghi B8_baseline.md, B8_confusion.png và các dòng results.csv: 12 dòng cv của lưới + 3 dòng val.
   (Dòng cv của hai mốc Dummy đã có từ #16 nên không ghi lại; số CV của chúng vẫn được tính cho bảng.)

Val chỉ chạy một lần (#4): nếu results.csv đã có dòng val mã B8 thì script dừng trước khi đọc val.
Ghi giả thuyết vào tab registry TRƯỚC khi chạy, và truyền lại bằng --gia-thuyet (bắt buộc khi chạy thật).
results.csv được ghi SAU CÙNG: lưu hình hoặc bảng lỗi thì chưa có dòng val nào, nên vẫn chạy lại được.

    python -m src.models.b8_baseline --cv-only                       # xem trước lưới, không ghi gì, không đọc val
    python -m src.models.b8_baseline --nguoi Hiệp --gia-thuyet "..." # chạy thật: lưới + val + file + results.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.eval.evaluate import N_BOOT, RESULTS_CSV, SEED, confusion
from src.models.run_baseline import TEXT_COL, log_result, run_cv, run_val

MA = "B8"
NGRAMS = ((1, 1), (1, 2))
CS = (0.1, 1.0, 10.0)
CLASS_WEIGHTS = (None, "balanced")
GRID = tuple(dict(ngram_range=ng, C=c, class_weight=cw) for ng in NGRAMS for c in CS for cw in CLASS_WEIGHTS)
FIG_NAME = "B8_confusion.png"
MD_NAME = "B8_baseline.md"
DUMMIES = ("majority", "stratified")
MODEL_NAMES = {"majority": "Majority class", "stratified": "Stratified random"}


def split_params(cfg: dict) -> dict:
    """Một cấu hình của lưới → tham số cho run_cv / run_val."""
    return dict(tfidf_params={"ngram_range": tuple(cfg["ngram_range"])},
                lr_params={"C": cfg["C"], "class_weight": cfg["class_weight"]})


def config_name(cfg: dict) -> str:
    lo, hi = cfg["ngram_range"]
    return f"ngram ({lo},{hi}), C={cfg['C']:g}, class_weight={cfg['class_weight'] or 'None'}"


def grid_cv(train: pd.DataFrame, grid=GRID, text_col: str = TEXT_COL, seed: int = SEED,
            verbose: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    """CV cho từng cấu hình. Trả về (bảng theo thứ tự grid, danh sách kết quả run_cv)."""
    rows, results = [], []
    for i, cfg in enumerate(grid):
        res = run_cv(train, "lr", text_col, seed=seed, **split_params(cfg))
        results.append(res)
        rows.append({"config": i, "ngram": f"({cfg['ngram_range'][0]},{cfg['ngram_range'][1]})", "C": cfg["C"],
                     "class_weight": cfg["class_weight"] or "None", "macro_f1": res["macro_f1"], "std": res["std"],
                     **{f"f1_{lab}": res[f"f1_{lab}"] for lab in LABELS}})
        if verbose:
            print(f"[{i + 1:2d}/{len(grid)}] {config_name(cfg):<45} Macro F1 = {res['macro_f1']:.4f} "
                  f"+/- {res['std']:.4f}", flush=True)
    return pd.DataFrame(rows), results


def pick_best(table: pd.DataFrame) -> int:
    """Vị trí cấu hình có Macro F1 CV cao nhất; bằng nhau thì lấy cấu hình đứng trước."""
    return int(np.argmax(table["macro_f1"].to_numpy()))


def logged_val_rows(path: Path = RESULTS_CSV, ma: str = MA) -> pd.DataFrame:
    """Các dòng val đã ghi với mã này (để chặn chạy val lần thứ hai)."""
    if not Path(path).exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df[(df["ma"] == ma) & (df["che_do"] == "val")]


def confusion_notes(cm: pd.DataFrame) -> list[str]:
    """Các ô ngoài đường chéo, theo tỷ lệ trên hàng (nhãn thật), lớn nhất trước."""
    rows = cm.sum(axis=1)
    cells = [(t, p, int(cm.loc[t, p]), cm.loc[t, p] / rows[t] if rows[t] else 0.0)
             for t in LABELS for p in LABELS if t != p]
    cells.sort(key=lambda c: -c[3])
    return [f"true {t} predicted as {p}: {k} of {int(rows[t])} ({share:.1%})" for t, p, k, share in cells]


def _fmt_ci(rep: dict) -> str:
    return f"{rep['macro_f1']:.4f} [{rep['ci_low']:.4f}, {rep['ci_high']:.4f}]"


def to_markdown(table: pd.DataFrame, best: int, cv_rows: dict, val_rows: dict, cm: pd.DataFrame,
                n_val: int, version: str = VERSION, gia_thuyet: str = "", text_col: str = TEXT_COL,
                n: int = N_BOOT, seed: int = SEED) -> str:
    """B8_baseline.md: lưới CV, bảng B8, confusion matrix của LR tốt nhất, chỗ viết nhận xét."""
    best_row = table.iloc[best]
    within = table[table["macro_f1"] >= best_row["macro_f1"] - best_row["std"]]
    lines = [f"# B8: TF-IDF + LR baseline (train {version} → val {version})\n",
             f"Hypothesis (registry, written before running): {gia_thuyet or '_(not recorded)_'}\n",
             "## 1. Grid search (5-fold CV on train, `fold` column, everything refit inside each fold)\n",
             f"{len(table)} configurations; selected by mean CV Macro F1. Text column `{text_col}`, "
             "syllable n-grams, `min_df=2`, `sublinear_tf`. Sorted by Macro F1.\n",
             "| # | n-gram | C | class_weight | Macro F1 CV (mean ± sd) | F1 clean | F1 warning | F1 seeding |",
             "|---|---|---|---|---|---|---|---|"]
    for r in table.sort_values("macro_f1", ascending=False, kind="stable").itertuples():
        mark = " **(best)**" if r.config == best_row["config"] else ""
        lines.append(f"| {r.config + 1}{mark} | {r.ngram} | {r.C:g} | {r.class_weight} | "
                     f"{r.macro_f1:.4f} ± {r.std:.4f} | {r.f1_clean:.4f} | {r.f1_warning:.4f} | {r.f1_seeding:.4f} |")
    lines += ["", f"Best: n-gram {best_row['ngram']}, C={best_row['C']:g}, class_weight={best_row['class_weight']}. "
              f"{len(within)} of {len(table)} configurations are within one sd of the best "
              f"({best_row['macro_f1'] - best_row['std']:.4f}), so the CV ranking among them is not decisive.\n",
              f"## 2. B8 table (val {version}, {n_val:,} posts, run once)\n",
              f"Macro F1 CV = mean ± sd over the 5 folds. Val: Macro F1 with 95% bootstrap CI ({n} resamples, "
              f"seed {seed}); per-class F1 on val.\n",
              "| Model | Macro F1 CV | Macro F1 val [95% CI] | F1 clean | F1 warning | F1 seeding |",
              "|---|---|---|---|---|---|"]
    for key in (*DUMMIES, "lr"):
        cv, rep = cv_rows[key], val_rows[key]["report"]
        name = MODEL_NAMES.get(key, f"TF-IDF + LR (best: {best_row['ngram']}, C={best_row['C']:g}, "
                                    f"{best_row['class_weight']})")
        lines.append(f"| {name} | {cv['macro_f1']:.4f} ± {cv['std']:.4f} | {_fmt_ci(rep)} | "
                     + " | ".join(f"{rep[f'f1_{lab}']:.4f}" for lab in LABELS) + " |")
    share = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    lines += ["", "## 3. Confusion matrix (val, best LR)\n",
              f"![B8 confusion matrix]({FIG_NAME})\n",
              "Rows: true label, columns: predicted. Each cell: count (share of the row).\n",
              "| true \\ pred | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    lines += [f"| {t} | " + " | ".join(f"{int(cm.loc[t, p])} ({share.loc[t, p]:.1%})" for p in LABELS) + " |"
              for t in LABELS]
    lines += ["", "Errors, largest share of the true class first:\n"]
    lines += [f"- {note}" for note in confusion_notes(cm)]
    to_clean = {t: share.loc[t, "clean"] for t in ("warning", "seeding")}
    lines += ["", "ViReCAX error analysis reports SEEDING and WARNING often predicted as CLEAN. Here: "
              f"seeding → clean {to_clean['seeding']:.1%}, warning → clean {to_clean['warning']:.1%}, "
              f"warning → seeding {share.loc['warning', 'seeding']:.1%}, "
              f"seeding → warning {share.loc['seeding', 'warning']:.1%}.\n",
              "## Nhận xét\n",
              "_(Viết sau khi đọc bảng: cấu hình nào thắng và hơn mặc định bao nhiêu so với sd; val so với CV; "
              "lớp nào hay bị nhầm sang lớp nào, có giống ViReCAX không; giả thuyết đúng hay sai.)_\n"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="B8: 12-config CV grid for TF-IDF + LR, then one val run.")
    parser.add_argument("--cv-only", action="store_true",
                        help="preview: run the grid only; do not read val, write files or results.csv")
    parser.add_argument("--nguoi", default="", help="results.csv: who ran it (required unless --cv-only)")
    parser.add_argument("--gia-thuyet", default="", help="hypothesis written in the registry before running")
    parser.add_argument("--text-col", default=TEXT_COL)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--results", type=Path, default=RESULTS_CSV, help=argparse.SUPPRESS)
    parser.add_argument("--figures-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.cv_only:
        if not args.nguoi.strip():
            parser.error("--nguoi is required to write results.csv (use --cv-only to preview the grid)")
        if not args.gia_thuyet.strip():
            parser.error("--gia-thuyet is required: write the hypothesis in the registry before the one val run "
                         "(use --cv-only to preview the grid)")
        done = logged_val_rows(args.results)
        if len(done):
            parser.error(f"results.csv already has {len(done)} val row(s) with ma={MA} "
                         f"(first on {done['ngay'].iloc[0]}). Val is run once (#4); not running it again.")

    train = load_data("train", args.version, args.splits_dir)
    print(f"Grid: {len(GRID)} configurations x 5 folds on train ({len(train):,} posts)")
    table, results = grid_cv(train, GRID, args.text_col, args.seed, verbose=True)
    best = pick_best(table)
    print(f"\nBest by CV Macro F1: {config_name(GRID[best])} = {table.loc[best, 'macro_f1']:.4f} "
          f"+/- {table.loc[best, 'std']:.4f}")
    if args.cv_only:
        print("\n--cv-only: val not read, nothing written.")
        return {"grid": table, "best": best}

    cv_rows = {m: run_cv(train, m, args.text_col, seed=args.seed) for m in DUMMIES}
    cv_rows["lr"] = results[best]
    val = load_data("val", args.version, args.splits_dir)
    params = split_params(GRID[best])
    val_rows = {m: run_val(train, val, m, args.text_col, n=args.n, seed=args.seed) for m in DUMMIES}
    val_rows["lr"] = run_val(train, val, "lr", args.text_col, n=args.n, seed=args.seed, **params)
    rep = val_rows["lr"]["report"]
    print(f"\nVal (run once), best LR: Macro F1 = {rep['macro_f1']:.4f} "
          f"(95% CI: {rep['ci_low']:.4f} to {rep['ci_high']:.4f})")
    for m in DUMMIES:
        print(f"Val, {MODEL_NAMES[m]}: Macro F1 = {_fmt_ci(val_rows[m]['report'])}")

    from src.eval.evaluate import plot_confusion
    from src.viz.style import FIGURES_DIR, save_fig

    figures_dir = args.figures_dir or FIGURES_DIR
    cm = confusion(val["label"].to_numpy(), val_rows["lr"]["pred"])
    ax = plot_confusion(val["label"].to_numpy(), val_rows["lr"]["pred"],
                        title=f"B8: TF-IDF + LR on val (Macro F1 = {rep['macro_f1']:.3f})")
    fig_path = save_fig(ax.figure, FIG_NAME, figures_dir=figures_dir, close=True)
    md = to_markdown(table, best, cv_rows, val_rows, cm, len(val), args.version, args.gia_thuyet,
                     args.text_col, args.n, args.seed)
    md_path = Path(figures_dir) / MD_NAME
    md_path.write_text(md, encoding="utf-8")
    print(f"Saved {fig_path}\nSaved {md_path}")

    # Ghi sau cùng: chốt chặn "val chỉ chạy một lần" dựa vào các dòng này, nên chỉ ghi khi đã có đủ hình và bảng.
    meta = dict(nguoi=args.nguoi, ma=MA, version=args.version, path=args.results)
    for i, res in enumerate(results):
        log_result(res, ghi_chu=f"B8 grid {i + 1}/{len(GRID)}" + ("; selected" if i == best else ""), **meta)
    for m in DUMMIES:
        log_result(val_rows[m], **meta)
    log_result(val_rows["lr"], gia_thuyet=args.gia_thuyet,
               ghi_chu=f"best of {len(GRID)} by CV Macro F1 ({table.loc[best, 'macro_f1']:.4f} "
                       f"+/- {table.loc[best, 'std']:.4f})", **meta)
    print(f"Wrote {len(results) + len(val_rows)} row(s) to {args.results}")
    return {"grid": table, "best": best, "cv": cv_rows, "val": val_rows, "confusion": cm}


if __name__ == "__main__":
    main()
