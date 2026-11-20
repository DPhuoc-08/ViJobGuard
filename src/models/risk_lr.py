"""#39 (cộng điểm, RQ2): đặc trưng rủi ro (#35) có giúp phân loại không, đo bằng 5-fold CV.

Hai so sánh, cùng cột `fold` và cùng LR của baseline #16 (C=1):
- RQ2a: LR chỉ dùng đặc trưng rủi ro, so với đoán lớp đa số (và nêu thêm P0 để biết khoảng cách).
- RQ2b: TF-IDF + đặc trưng rủi ro, so với TF-IDF (P0). ΔMacro F1 = trung bình CV(biến thể) − trung bình CV(P0).

`extract_risk` (src/features/risk.py) là luật cố định, không học gì từ dữ liệu hay nhãn. Phần duy nhất có học là
bộ chuẩn hóa (log1p rồi StandardScaler): nó nằm trong pipeline và được fit lại trong từng fold, chỉ từ phần train
của fold đó (luật 1 ở #4, mục "học lại trong từng fold" của #39). Tín hiệu nằm ở cột `text_base`, không đọc nhãn.

Ghi giả thuyết vào reports/progress2/registry.csv và commit TRƯỚC khi chạy, rồi truyền lại bằng --gia-thuyet.

    python -m src.models.risk_lr --no-log                                                 # chạy thử, không ghi
    python -m src.models.risk_lr --nguoi Hiệp --gia-thuyet-a "..." --gia-thuyet-b "..."   # ghi 2 dòng results.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.eval.evaluate import N_BOOT, RESULTS_CSV, SEED, f1_per_class, macro_f1, paired_bootstrap
from src.features.risk import KEYWORD_FEATURES, RISK_COLS, extract_risk
from src.models.run_baseline import LR_PARAMS, _inputs, log_result, run_cv

RISK_TEXT_COL = "text_base"   # đặc trưng rủi ro đọc văn bản đã ghép có tên trường (spec #34)
COUNT_COLS = list(KEYWORD_FEATURES) + ["n_missing"]   # cột số đếm: log1p cho bớt lệch; cờ 0/1 giữ nguyên
MA_A, MA_B = "RQ2a", "RQ2b"


class RiskFeatures(BaseEstimator, TransformerMixin):
    """DataFrame có cột `text_base` → ma trận (n, 26) đặc trưng rủi ro đã chuẩn hóa. fit chỉ học trung bình và độ lệch."""

    def __init__(self, text_col: str = RISK_TEXT_COL):
        self.text_col = text_col

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        feats = extract_risk(X[self.text_col])[list(RISK_COLS)].astype(float)
        feats[COUNT_COLS] = np.log1p(feats[COUNT_COLS])
        return feats.to_numpy()

    def fit(self, X: pd.DataFrame, y=None):
        self.scaler_ = StandardScaler().fit(self._raw(X))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self._raw(X))


def run_risk_only_cv(train: pd.DataFrame, seed: int = SEED) -> dict:
    """5-fold CV của LR chỉ dùng đặc trưng rủi ro; cùng dạng kết quả với run_baseline.run_cv."""
    fold = train["fold"].to_numpy()
    if (fold < 0).any():
        raise ValueError("train has rows with fold -1; pass the train split only")
    X, y = _inputs(train), train["label"].to_numpy()
    pred = np.empty(len(train), dtype=object)
    scores, per_class = [], []
    for tr, te in PredefinedSplit(fold).split():
        pipe = Pipeline([("risk", RiskFeatures()),
                         ("clf", LogisticRegression(**LR_PARAMS, random_state=seed))])
        pipe.fit(X.iloc[tr], y[tr])
        pred[te] = pipe.predict(X.iloc[te])
        scores.append(macro_f1(y[te], pred[te]))
        per_class.append(f1_per_class(y[te], pred[te]))
    return {"model": "lr", "mode": "cv", "desc": f"LR C={LR_PARAMS['C']:g} on risk features only ({len(RISK_COLS)} cols, {RISK_TEXT_COL})",
            "fold_scores": scores, "macro_f1": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)),
            **{f"f1_{lab}": float(np.mean([f[lab] for f in per_class])) for lab in LABELS}, "pred": pred}


def compare(train: pd.DataFrame, n: int = N_BOOT, seed: int = SEED) -> dict:
    """Chạy majority, P0, LR chỉ rủi ro, TF-IDF + rủi ro trên cùng fold; trả về kết quả và hiệu hai so sánh."""
    y = train["label"].to_numpy()
    major = run_cv(train, "majority", seed=seed)
    p0 = run_cv(train, "lr", seed=seed)
    only = run_risk_only_cv(train, seed)
    both = run_cv(train, "lr", extra=RiskFeatures(), seed=seed)

    def diff(a: dict, b: dict) -> dict:     # b − a
        d = paired_bootstrap(y, a["pred"], b["pred"], n=n, seed=seed)
        d["folds"] = np.array(b["fold_scores"]) - np.array(a["fold_scores"])
        d["mean"] = b["macro_f1"] - a["macro_f1"]
        return d

    return {"majority": major, "p0": p0, "risk_only": only, "tfidf_risk": both,
            "a": diff(major, only), "b": diff(p0, both), "only_vs_p0": only["macro_f1"] - p0["macro_f1"]}


def reading(d: dict, what: str) -> str:
    up = int((d["folds"] > 0).sum())
    text = (f"{what}: delta Macro F1 (mean over folds) = {d['mean']:+.4f}, higher in {up}/5 folds "
            f"(fold deltas sd {np.std(d['folds'], ddof=1):.4f}). Pooled out-of-fold paired bootstrap {d['delta']:+.4f}, "
            f"95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}], ")
    return text + ("excludes 0 (indicator only: bootstrap is by post and ignores near-duplicate clusters)."
                   if d["ci_low"] > 0 or d["ci_high"] < 0 else "contains 0: no evidence of a difference.")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="#39: risk-feature LR vs majority; TF-IDF + risk vs TF-IDF (5-fold CV).")
    parser.add_argument("--nguoi", default="", help="results.csv: who ran it")
    parser.add_argument("--gia-thuyet-a", default="", help="registry hypothesis RQ2a (committed before running)")
    parser.add_argument("--gia-thuyet-b", default="", help="registry hypothesis RQ2b (committed before running)")
    parser.add_argument("--no-log", action="store_true", help="dry run: print only, do not write results.csv")
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--results", type=Path, default=RESULTS_CSV, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.no_log:
        if not (args.nguoi.strip() and args.gia_thuyet_a.strip() and args.gia_thuyet_b.strip()):
            parser.error("--nguoi, --gia-thuyet-a and --gia-thuyet-b are required to write results.csv "
                         "(write both hypotheses in the registry and commit first; or pass --no-log)")
        done = pd.read_csv(args.results, dtype=str, keep_default_na=False)["ma"]
        if done.isin([MA_A, MA_B]).any():
            parser.error(f"results.csv already has a row with ma={MA_A} or {MA_B}; not writing a duplicate")

    train = load_data("train", args.version, args.splits_dir)
    print(f"5-fold CV on train ({len(train):,} posts), `fold` column; every model uses the same folds")
    out = compare(train, args.n, args.seed)
    for name, key in (("majority", "majority"), ("P0 TF-IDF", "p0"), ("risk only", "risk_only"), ("TF-IDF + risk", "tfidf_risk")):
        res = out[key]
        print(f"{name:<14} Macro F1 = {res['macro_f1']:.4f} +/- {res['std']:.4f}  (folds: "
              + " ".join(f"{s:.4f}" for s in res["fold_scores"]) + ")  "
              + ", ".join(f"F1 {lab} {res[f'f1_{lab}']:.4f}" for lab in LABELS))
    print(reading(out["a"], "RQ2a risk-only LR vs majority"))
    print(reading(out["b"], "RQ2b TF-IDF + risk vs P0"))
    if args.no_log:
        print("--no-log: nothing written.")
        return out
    for res, ma, hyp, ref, d, base in ((out["risk_only"], MA_A, args.gia_thuyet_a, "majority", out["a"], out["majority"]),
                                       (out["tfidf_risk"], MA_B, args.gia_thuyet_b, "P0", out["b"], out["p0"])):
        note = (f"{ref} cv {base['macro_f1']:.4f}; delta vs {ref} {d['mean']:+.4f}; fold deltas "
                + " ".join(f"{x:+.4f}" for x in d["folds"])
                + f"; pooled OOF paired bootstrap {d['delta']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")
        delta_p0 = out["only_vs_p0"] if ma == MA_A else d["mean"]
        log_result(res, nguoi=args.nguoi, ma=ma, version=args.version, gia_thuyet=hyp, ghi_chu=note,
                   delta_f1_p0=f"{delta_p0:+.4f}", path=args.results)
    print(f"Wrote 2 rows to {args.results}")
    return out


if __name__ == "__main__":
    main()
