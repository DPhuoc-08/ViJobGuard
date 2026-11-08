"""B9 (#21, số liệu cho #9): Macro F1 của baseline trên val TRƯỚC và SAU khi khử trùng.

Câu hỏi: điểm số có bị "thổi phồng" vì val còn tin gần trùng với train không? Nếu mô hình chỉ "nhớ"
tin train thì nó sẽ làm tốt bất thường trên các tin val bị loại (có hàng xóm trong train).

1. Một cấu hình cố định cho mọi lần đo: cấu hình B8 chọn bằng CV (#20): n-gram (1,2), C=1,
   class_weight=balanced. Fit MỘT lần trên train.csv (train không đổi khi khử trùng, nên chỉ cần một mô hình).
2. Dự đoán MỘT lần trên val gốc của ViReCAX = val.csv + các dòng split == "val" của removed.csv.
3. Macro F1 kèm KTC 95% bootstrap trên ba tập con của cùng một lần dự đoán:
   - trước khử trùng: toàn bộ val gốc (v2: 1.205 tin);
   - sau khử trùng: val.csv (v2: 1.000 tin). Phải trùng với dòng val B8 vì cùng mô hình, cùng dữ liệu;
   - riêng các tin bị loại (v2: 205 tin).
   Thêm: hiệu (trước − sau) kèm KTC bootstrap có cặp, và F1 trên val giữ lại ở các ngưỡng 0,8 / 0,9 / 0,95
   (lọc lại bằng cột max_sim_train), để điền cột F1 cho từng dòng ngưỡng của bảng B9.
4. Ghi B9_dedup_f1.md và đúng hai dòng results.csv (trước, sau), ghi SAU CÙNG.

Val chỉ đo một lần (#4): nếu results.csv đã có dòng val mã B9 thì script dừng trước khi đọc val.
Ghi giả thuyết vào tab registry TRƯỚC khi chạy, rồi truyền lại bằng --gia-thuyet.

    python -m src.models.b9_dedup_f1 --nguoi Hiệp --gia-thuyet "..."
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dedup import THRESHOLD, THRESHOLDS
from src.data.load import LABELS
from src.data.split import VERSION, load_data
from src.eval.evaluate import ALPHA, N_BOOT, RESULTS_CSV, SEED, evaluate, macro_f1
from src.models.b8_baseline import logged_val_rows
from src.models.run_baseline import TEXT_COL, describe, log_result, run_val

MA = "B9"
MD_NAME = "B9_dedup_f1.md"
# Cấu hình cố định (#21): cấu hình B8 chọn bằng CV trên train, không nhìn val, nên dùng lại không gây rò rỉ.
TFIDF_PARAMS = {"ngram_range": (1, 2)}
LR_PARAMS = {"C": 1.0, "class_weight": "balanced"}
SUBSETS = ("before", "after", "removed")
SUBSET_NAMES = {"before": "Before dedup (original ViReCAX val)", "after": "After dedup (val.csv)",
                "removed": "Removed posts only"}


def original_val(val: pd.DataFrame, removed: pd.DataFrame) -> pd.DataFrame:
    """Val gốc của ViReCAX: val.csv rồi tới các tin val bị loại. Thêm cột drop_reason ("" = giữ lại)."""
    gone = removed[removed["split"] == "val"]
    if gone.empty:
        raise ValueError("removed.csv has no val rows; nothing to compare")
    if set(val["recruitment_id"]) & set(gone["recruitment_id"]):
        raise ValueError("a post is in both val.csv and removed.csv")
    return pd.concat([val.assign(drop_reason=""), gone], ignore_index=True)


def kept_mask(full: pd.DataFrame, threshold: float) -> np.ndarray:
    """Tin val còn giữ lại nếu khử trùng ở `threshold` (≥ THRESHOLD của bản hiện hành).

    Tin bị loại vì có hàng xóm train với cosine trong [THRESHOLD, threshold) thì được giữ ở ngưỡng cao hơn.
    Tin bị loại vì trùng hash hoặc trùng trong cùng tập thì bị loại ở mọi ngưỡng.
    """
    if threshold < THRESHOLD:
        raise ValueError(f"threshold {threshold} is below the frozen threshold {THRESHOLD}: "
                         "posts with lower similarity are not in removed.csv")
    sim = full["max_sim_train"].to_numpy()
    reason = full["drop_reason"].to_numpy()
    back = (reason == "train_neighbor") & (sim >= THRESHOLD) & (sim < threshold)
    return (reason == "") | back


def paired_delta(y_true, pred, kept: np.ndarray, n: int = N_BOOT, seed: int = SEED,
                 alpha: float = ALPHA) -> dict[str, float]:
    """Hiệu Macro F1(tất cả) − Macro F1(phần giữ lại), KTC bootstrap có cặp.

    Mỗi mẫu bootstrap rút lại toàn bộ val gốc; hai con số được tính trên cùng mẫu đó
    (phần giữ lại = các tin trong mẫu có kept = True). KTC chứa 0 thì chưa thấy điểm bị thổi phồng.
    """
    y, p, kept = np.asarray(y_true), np.asarray(pred), np.asarray(kept, dtype=bool)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, len(y), len(y))
        k = idx[kept[idx]]
        deltas[b] = macro_f1(y[idx], p[idx]) - macro_f1(y[k], p[k])
    lo, hi = np.quantile(deltas, [alpha / 2, 1 - alpha / 2])
    return {"delta": macro_f1(y, p) - macro_f1(y[kept], p[kept]), "ci_low": float(lo), "ci_high": float(hi)}


def measure(train: pd.DataFrame, val: pd.DataFrame, removed: pd.DataFrame, text_col: str = TEXT_COL,
            n: int = N_BOOT, seed: int = SEED) -> dict:
    """Fit một lần, dự đoán val gốc một lần, rồi chấm trên các tập con.

    Trả về: full (val gốc), pred, desc, reports {before, after, removed} (từ evaluate()),
    delta (trước − sau), thresholds (bảng F1 trên phần giữ lại ở từng ngưỡng).
    """
    full = original_val(val, removed)
    res = run_val(train, full, "lr", text_col, n=n, seed=seed, tfidf_params=TFIDF_PARAMS, lr_params=LR_PARAMS)
    y, pred = full["label"].to_numpy(), res["pred"]
    kept = kept_mask(full, THRESHOLD)
    masks = {"before": np.ones(len(full), dtype=bool), "after": kept, "removed": ~kept}
    reports = {"before": res["report"]}
    reports.update({s: evaluate(y[masks[s]], pred[masks[s]], n=n, seed=seed) for s in ("after", "removed")})

    rows = [{"threshold": "none (original val)", "n_val": len(full), **_f1_row(reports["before"])}]
    for t in THRESHOLDS:
        m = kept_mask(full, t)
        rep = reports["after"] if t == THRESHOLD else evaluate(y[m], pred[m], n=n, seed=seed)
        label = f">= {t}" + (" (frozen, = after)" if t == THRESHOLD else "")
        rows.append({"threshold": label, "n_val": int(m.sum()), **_f1_row(rep)})
    return {"full": full, "pred": pred, "desc": res["desc"], "reports": reports,
            "delta": paired_delta(y, pred, kept, n, seed), "thresholds": pd.DataFrame(rows)}


def _f1_row(rep: dict) -> dict:
    return {"macro_f1": rep["macro_f1"], "ci_low": rep["ci_low"], "ci_high": rep["ci_high"],
            **{f"f1_{lab}": rep[f"f1_{lab}"] for lab in LABELS}}


def _fmt_ci(rep: dict) -> str:
    return f"{rep['macro_f1']:.4f} [{rep['ci_low']:.4f}, {rep['ci_high']:.4f}]"


def b8_match(reports: dict, desc: str, path: Path = RESULTS_CSV) -> str:
    """So F1 sau khử trùng với dòng val B8 của cùng cấu hình (cùng mô hình, cùng val.csv nên phải bằng nhau)."""
    rows = logged_val_rows(path, "B8")
    rows = rows[rows["mo_ta"] == desc]
    if rows.empty:
        return "no B8 val row with the same configuration in results.csv to compare with"
    logged, now = float(rows["macro_f1"].iloc[-1]), round(reports["after"]["macro_f1"], 4)
    if abs(logged - now) > 1e-4:
        return f"MISMATCH: B8 val row has {logged:.4f}, this run gives {now:.4f} on the same val.csv"
    return f"matches the B8 val row ({logged:.4f})"


def interpretation(delta: dict, reports: dict) -> str:
    """Một câu đọc kết quả, suy ra từ số (không phải nhận xét viết tay)."""
    d = delta
    ci = f"{d['delta']:+.4f}, 95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"
    rem, aft = reports["removed"]["macro_f1"], reports["after"]["macro_f1"]
    if d["ci_low"] > 0:
        verdict = (f"Before - after = {ci}: the CI is above 0, so keeping the near-duplicates inflates Macro F1. "
                   f"The model scores {rem:.4f} on the removed posts against {aft:.4f} on the kept ones.")
    elif d["ci_high"] < 0:
        verdict = (f"Before - after = {ci}: the CI is below 0, so the near-duplicates make the score lower, "
                   f"not higher ({rem:.4f} on the removed posts against {aft:.4f} on the kept ones).")
    else:
        verdict = (f"Before - after = {ci}: the CI contains 0, so there is no evidence that the near-duplicates "
                   f"inflate Macro F1 ({rem:.4f} on the removed posts against {aft:.4f} on the kept ones).")
    return verdict


def to_markdown(out: dict, version: str, hypothesis: str, b8_note: str, text_col: str, n: int, seed: int) -> str:
    reps, full = out["reports"], out["full"]
    sizes = {"before": len(full), "after": int((full["drop_reason"] == "").sum()),
             "removed": int((full["drop_reason"] != "").sum())}
    lines = [f"# B9: baseline Macro F1 before and after dedup (train {version} -> original val)", "",
             f"Hypothesis (registry, written before running): {hypothesis}", "",
             f"Model: {out['desc']}, fit once on train ({version}); one prediction on the original ViReCAX val "
             f"(`val.csv` + the `split == \"val\"` rows of `removed.csv`). Dedup threshold of {version}: "
             f"cosine >= {THRESHOLD} with a train post. 95% CI: percentile bootstrap over posts "
             f"({n} resamples, seed {seed}).", "",
             "## 1. Before / after (numbers for #9)", "",
             "| Val set | Posts | Macro F1 [95% CI] | F1 clean | F1 warning | F1 seeding |",
             "|---|---|---|---|---|---|"]
    for s in SUBSETS:
        r = reps[s]
        lines.append(f"| {SUBSET_NAMES[s]} | {sizes[s]:,} | {_fmt_ci(r)} | "
                     + " | ".join(f"{r[f'f1_{lab}']:.4f}" for lab in LABELS) + " |")
    lines += ["", interpretation(out["delta"], reps),
              "The delta CI is a paired bootstrap: each resample redraws the whole original val and scores both "
              "the resample and its kept part.", "",
              f"Check: after-dedup Macro F1 {b8_note}.", "",
              "## 2. Macro F1 on the val posts kept at each threshold (same predictions)", "",
              "A post removed at the frozen threshold is kept again at a higher threshold when its train "
              "similarity is below that threshold (`max_sim_train`). `n_val` should match `val_kept` in "
              "`B9_thresholds.md`.", "",
              "| Threshold | n_val | Macro F1 [95% CI] | F1 clean | F1 warning | F1 seeding |",
              "|---|---|---|---|---|---|"]
    for row in out["thresholds"].to_dict("records"):
        lines.append(f"| {row['threshold']} | {row['n_val']:,} | {_fmt_ci(row)} | "
                     + " | ".join(f"{row[f'f1_{lab}']:.4f}" for lab in LABELS) + " |")
    gone = full[full["drop_reason"] != ""]
    dist = gone["label"].value_counts().reindex(LABELS, fill_value=0)
    lines += ["", "## 3. Removed posts", "",
              f"{len(gone)} posts; labels: " + ", ".join(f"{lab} {dist[lab]}" for lab in LABELS)
              + ". Confusion matrix of the model on them (rows: true, columns: predicted):", "",
              "| true \\ pred | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    cm = reps["removed"]["confusion"]
    for lab in LABELS:
        lines.append(f"| {lab} | " + " | ".join(str(int(cm.loc[lab, p])) for p in LABELS) + " |")
    lines += ["", "## Nhận xét", "", "_(viết sau khi đọc bảng: 2–3 câu)_", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="B9: baseline Macro F1 on val before and after dedup (one run).")
    parser.add_argument("--nguoi", required=True, help="results.csv: who ran it")
    parser.add_argument("--gia-thuyet", default="", help="hypothesis written in the registry before running")
    parser.add_argument("--text-col", default=TEXT_COL)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=N_BOOT, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--results", type=Path, default=RESULTS_CSV, help=argparse.SUPPRESS)
    parser.add_argument("--figures-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.gia_thuyet.strip():
        parser.error("--gia-thuyet is required: write the hypothesis in the registry before the one val run")
    done = logged_val_rows(args.results, MA)
    if len(done):
        parser.error(f"results.csv already has {len(done)} val row(s) with ma={MA} "
                     f"(first on {done['ngay'].iloc[0]}). Val is run once (#4); not running it again.")

    train = load_data("train", args.version, args.splits_dir)
    val = load_data("val", args.version, args.splits_dir)
    removed = load_data("removed", args.version, args.splits_dir)
    out = measure(train, val, removed, args.text_col, args.n, args.seed)
    reps = out["reports"]
    print(f"Model: {out['desc']}, fit on train ({len(train):,} posts)")
    for s in SUBSETS:
        print(f"{SUBSET_NAMES[s]:<37} n = {reps[s]['n_samples']:>5,}  Macro F1 = {_fmt_ci(reps[s])}")
    print(interpretation(out["delta"], reps))
    print("\nMacro F1 on val kept at each threshold:")
    print(out["thresholds"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    note = b8_match(reps, out["desc"], args.results)
    print(f"\nCheck: after-dedup Macro F1 {note}")

    from src.viz.style import FIGURES_DIR

    md_path = Path(args.figures_dir or FIGURES_DIR) / MD_NAME
    md_path.write_text(to_markdown(out, args.version, args.gia_thuyet, note, args.text_col, args.n, args.seed),
                       encoding="utf-8")
    print(f"Saved {md_path}")

    # results.csv ghi sau cùng: lỗi ở các bước trên thì chưa có dòng val nào, vẫn chạy lại được.
    d, rem = out["delta"], reps["removed"]
    common = dict(nguoi=args.nguoi, ma=MA, version=args.version, gia_thuyet=args.gia_thuyet,
                  path=args.results)
    base = describe("lr", args.text_col, tfidf_params=TFIDF_PARAMS, lr_params=LR_PARAMS)
    before = {"mode": "val", "desc": f"{base}; val before dedup ({len(out['full'])} posts)", "report": reps["before"]}
    after = {"mode": "val", "desc": f"{base}; val after dedup ({reps['after']['n_samples']} posts)",
             "report": reps["after"]}
    log_result(before, **common, ghi_chu=(f"removed posts only (n={rem['n_samples']}): Macro F1 {_fmt_ci(rem)}; "
                                         f"before - after {d['delta']:+.4f}, 95% CI "
                                         f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"))
    log_result(after, **common, ghi_chu=f"same model and predictions as the before row; {note}")
    print(f"Wrote 2 rows to {args.results}")
    return out


if __name__ == "__main__":
    main()
