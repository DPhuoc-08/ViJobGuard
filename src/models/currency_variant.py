"""#23 (cộng điểm): biến thể P0 + chuẩn hóa tiền tệ, so với P0 bằng 5-fold CV.

Biến thể chỉ khác P0 đúng một điểm: văn bản `text` đi qua normalize_currency (src/prep/currency.py)
trước TF-IDF. Mô hình, tham số, cột fold giữ như baseline #16 (TF-IDF âm tiết 1-2gram + LR, C=1), để
ΔMacro F1 so được với các biến thể P0 khác (#30, #39).

1. CV cho P0 và cho biến thể trên CÙNG cột `fold` (pipeline fit lại trong từng fold).
2. ΔMacro F1 = trung bình CV(biến thể) − trung bình CV(P0); kèm hiệu từng fold (cùng fold nên so cặp được).
3. Phụ: paired bootstrap trên dự đoán out-of-fold gộp (8.437 tin). Bootstrap theo tin, bỏ qua cụm tin gần
   trùng trong train, nên KTC này hơi hẹp; chỉ dùng làm chỉ báo, số chính là hiệu trung bình fold.
4. Ghi MỘT dòng results.csv cho biến thể, cột delta_f1_p0 = Δ. P0 đã có dòng CV từ #16 (0,6212); script
   in ra P0 vừa chạy có khớp dòng đó không.

Ghi giả thuyết vào tab registry TRƯỚC khi chạy, rồi truyền lại bằng --gia-thuyet.

    python -m src.prep.currency                                                    # xem trước phép đổi
    python -m src.models.currency_variant --nguoi Hiệp --gia-thuyet "..."          # CV P0 + biến thể, ghi 1 dòng
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.eval.evaluate import N_BOOT, RESULTS_CSV, SEED, macro_f1, paired_bootstrap
from src.models.run_baseline import TEXT_COL, describe, log_result, run_cv
from src.prep.currency import normalize_currency

MA = "P0_currency"


def compare(train: pd.DataFrame, text_col: str = TEXT_COL, n: int = N_BOOT, seed: int = SEED) -> dict:
    """CV của P0 và biến thể trên cùng fold. Trả về p0, variant (kết quả run_cv), delta, fold_deltas, oof."""
    p0 = run_cv(train, "lr", text_col, seed=seed)
    variant = run_cv(train, "lr", text_col, transform=normalize_currency, seed=seed)
    fold_deltas = np.array(variant["fold_scores"]) - np.array(p0["fold_scores"])
    y = train["label"].to_numpy()
    oof = paired_bootstrap(y, p0["pred"], variant["pred"], n=n, seed=seed)
    oof.update(p0=macro_f1(y, p0["pred"]), variant=macro_f1(y, variant["pred"]))
    return {"p0": p0, "variant": variant, "delta": variant["macro_f1"] - p0["macro_f1"],
            "fold_deltas": fold_deltas, "oof": oof}


def reading(out: dict) -> str:
    """Câu đọc kết quả (tiếng Anh), suy ra từ số theo luật 3 ở #4."""
    d, folds, oof = out["delta"], out["fold_deltas"], out["oof"]
    up = int((folds > 0).sum())
    text = (f"Delta Macro F1 (variant - P0, mean over folds) = {d:+.4f}; the variant is higher in {up}/5 folds "
            f"(fold deltas sd {np.std(folds, ddof=1):.4f}). ")
    if oof["ci_low"] > 0 or oof["ci_high"] < 0:
        side = "higher" if oof["ci_low"] > 0 else "lower"
        text += (f"Pooled out-of-fold paired bootstrap: {oof['delta']:+.4f}, 95% CI [{oof['ci_low']:+.4f}, "
                 f"{oof['ci_high']:+.4f}], excludes 0: the variant is {side} (indicator only, see docstring).")
    else:
        text += (f"Pooled out-of-fold paired bootstrap: {oof['delta']:+.4f}, 95% CI [{oof['ci_low']:+.4f}, "
                 f"{oof['ci_high']:+.4f}], contains 0: no evidence of a difference.")
    return text


def p0_check(p0: dict, path: Path = RESULTS_CSV) -> str:
    """P0 vừa chạy có khớp dòng CV của baseline #16 trong results.csv không (cùng mô hình, cùng fold)."""
    if not Path(path).exists():
        return "results.csv not found"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = df[(df["che_do"] == "cv") & (df["mo_ta"] == p0["desc"])]
    if rows.empty:
        return f"no cv row with mo_ta {p0['desc']!r} in results.csv to compare with"
    logged = float(rows["macro_f1"].iloc[0])
    if abs(logged - round(p0["macro_f1"], 4)) > 1e-4:
        return f"MISMATCH: results.csv has {logged:.4f} for P0, this run gives {p0['macro_f1']:.4f}"
    return f"P0 matches the logged cv row ({logged:.4f})"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="#23: P0 + currency normalization vs P0, 5-fold CV.")
    parser.add_argument("--nguoi", default="", help="results.csv: who ran it")
    parser.add_argument("--gia-thuyet", default="", help="hypothesis written in the registry before running")
    parser.add_argument("--no-log", action="store_true", help="dry run: print only, do not write results.csv")
    parser.add_argument("--text-col", default=TEXT_COL)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--results", type=Path, default=RESULTS_CSV, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.no_log:
        if not (args.nguoi.strip() and args.gia_thuyet.strip()):
            parser.error("--nguoi and --gia-thuyet are required to write results.csv "
                         "(write the hypothesis in the registry first; or pass --no-log)")
        df = pd.read_csv(args.results, dtype=str, keep_default_na=False)
        if (df["ma"] == MA).any():
            parser.error(f"results.csv already has a row with ma={MA}; not writing a duplicate")

    train = load_data("train", args.version, args.splits_dir)
    print(f"5-fold CV on train ({len(train):,} posts), `fold` column; P0 and the variant use the same folds")
    out = compare(train, args.text_col, args.n, args.seed)
    for name, res in (("P0", out["p0"]), ("P0 + currency", out["variant"])):
        folds = " ".join(f"{s:.4f}" for s in res["fold_scores"])
        print(f"{name:<14} Macro F1 = {res['macro_f1']:.4f} +/- {res['std']:.4f}  (folds: {folds})  "
              + ", ".join(f"F1 {lab} {res[f'f1_{lab}']:.4f}" for lab in LABELS))
    print("Fold deltas: " + " ".join(f"{d:+.4f}" for d in out["fold_deltas"]))
    print(reading(out))
    print(f"Check: {p0_check(out['p0'], args.results)}")

    if args.no_log:
        print("--no-log: nothing written.")
        return out
    oof = out["oof"]
    note = (f"P0 cv {out['p0']['macro_f1']:.4f}; fold deltas " + " ".join(f"{d:+.4f}" for d in out["fold_deltas"])
            + f"; pooled OOF paired bootstrap {oof['delta']:+.4f} [{oof['ci_low']:+.4f}, {oof['ci_high']:+.4f}]")
    log_result(out["variant"], nguoi=args.nguoi, ma=MA, version=args.version, gia_thuyet=args.gia_thuyet,
               ghi_chu=note, delta_f1_p0=f"{out['delta']:+.4f}", path=args.results)
    print(f"Wrote 1 row to {args.results}")
    return out


if __name__ == "__main__":
    main()
