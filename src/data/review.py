"""Tổng hợp đọc tay cặp gần trùng và so sánh các ngưỡng khử trùng (#8, #9; bảng B9).

Đầu vào (data/interim/, gitignored, tạo bằng scripts/review/):
- review_pairs.csv: vòng 1, 20 cặp trong [0,8; 0,95), cột same_post (Phước chấm).
- blind_results.csv: vòng mù, 15 cặp mới trong [0,5; 0,8) + 3 cặp lặp lại từ vòng 1, ẩn cosine khi chấm.
- blind_results_<rater>.csv (nếu có): người chấm thứ hai chấm lại 15 cặp mới, để tính kappa.

Ghi ra reports/progress1/figures/B9_manual_review.md, B9_thresholds.md và B9_dedup_thresholds.md
(bảng B9 cuối cùng của #9, lấy Macro F1 từ B9_dedup_f1.md do #21 tạo, không chạy lại val).
Chỉ có số đếm, không có văn bản tin.

    python -m src.data.review                 # cả ba bảng (chạy dedup, khoảng 1 phút)
    python -m src.data.review --manual-only   # chỉ bảng đọc tay
"""
import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import cohen_kappa_score

from src.data.dedup import INTERIM_DIR, THRESHOLDS
from src.data.split import FIGURES_DIR

BANDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
F1_SOURCE = "B9_dedup_f1.md"
F1_ROW_RE = re.compile(r"^\|\s*(none|>= [\d.]+)[^|]*\|\s*([\d,]+)\s*\|\s*([\d.]+ \[[\d., ]+\])\s*\|", re.M)
NOTES_HEADING = "## Nhận xét"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson cho tỷ lệ k/n (ổn định hơn xấp xỉ chuẩn khi n nhỏ hoặc k = n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def load_reviews(interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """Mọi lần chấm của Phước, mỗi cặp một dòng: id_a, id_b, sim, same (0/1), round, repeat."""
    r1 = pd.read_csv(interim / "review_pairs.csv", dtype=str, keep_default_na=False)
    bl = pd.read_csv(interim / "blind_results.csv", dtype=str, keep_default_na=False)
    r1 = r1.assign(round="round1", repeat=0)
    bl = bl.assign(round="blind", repeat=bl["repeat"].astype(int))
    cols = ["id_a", "id_b", "sim", "same_post", "round", "repeat"]
    df = pd.concat([r1[cols], bl[cols]], ignore_index=True)
    if (df["same_post"] == "").any():
        raise ValueError("some pairs are not labelled yet (empty same_post)")
    return df.assign(sim=df["sim"].astype(float), same=df["same_post"].astype(int)).drop(columns="same_post")


def band_table(reviews: pd.DataFrame) -> pd.DataFrame:
    """Tỷ lệ cặp được chấm "cùng một tin" theo khoảng cosine. Cặp lặp lại chỉ tính một lần."""
    df = reviews[reviews["repeat"] == 0]
    band = pd.cut(df["sim"], list(BANDS), right=False)
    rows = []
    for b, g in df.groupby(band, observed=True):
        k, n = int(g["same"].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"cosine": f"[{b.left:.2f}, {b.right:.2f})", "same_post": f"{k}/{n}",
                     "share": round(k / n, 2), "wilson95": f"{lo:.2f}-{hi:.2f}"})
    above = df[df["sim"] >= 0.7]
    k, n = int(above["same"].sum()), len(above)
    lo, hi = wilson(k, n)
    rows.append({"cosine": ">= 0.70 (pooled)", "same_post": f"{k}/{n}", "share": round(k / n, 2),
                 "wilson95": f"{lo:.2f}-{hi:.2f}"})
    return pd.DataFrame(rows).set_index("cosine")


def repeat_agreement(reviews: pd.DataFrame) -> tuple[int, int]:
    """Số cặp lặp lại được chấm giống lần đầu / tổng số cặp lặp lại."""
    r1 = reviews[reviews["round"] == "round1"]
    first = {frozenset((a, b)): s for a, b, s in zip(r1["id_a"], r1["id_b"], r1["same"])}
    rep = reviews[reviews["repeat"] == 1]
    same = sum(first[frozenset((a, b))] == s for a, b, s in zip(rep["id_a"], rep["id_b"], rep["same"]))
    return int(same), len(rep)


def second_rater(interim: Path = INTERIM_DIR) -> dict | None:
    """Kappa giữa Phước và người chấm thứ hai trên các cặp chung, nếu đã có file."""
    files = sorted(interim.glob("blind_results_*.csv"))
    if not files:
        return None
    other = pd.read_csv(files[0], dtype=str, keep_default_na=False)
    mine = pd.read_csv(interim / "blind_results.csv", dtype=str, keep_default_na=False)
    # Thứ tự A/B có thể bị đảo khi dựng trang cho người thứ hai: so theo cặp không thứ tự.
    key = lambda d: d.assign(pair=[frozenset(p) for p in zip(d["id_a"], d["id_b"])])[["pair", "same_post"]]
    m = key(other).merge(key(mine), on="pair", suffixes=("_2", "_1"))
    m = m[(m["same_post_1"] != "") & (m["same_post_2"] != "")]
    a, b = m["same_post_1"].astype(int), m["same_post_2"].astype(int)
    return {"rater": files[0].stem.removeprefix("blind_results_"), "pairs": len(m),
            "agree": int((a == b).sum()), "kappa": round(cohen_kappa_score(a, b), 3)}


def threshold_table(out: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """So sánh các ngưỡng trong THRESHOLDS. out, pairs từ dedup() (pairs phải có mọi cặp ≥ min ngưỡng)."""
    is_train = (out["split"] == "train").to_numpy()
    held = ~is_train
    label = out["label"].to_numpy()
    rows = []
    for t in THRESHOLDS:
        p = pairs[pairs["sim"] >= t]
        graph = coo_matrix((np.ones(len(p)), (p["i"], p["j"])), shape=(len(out), len(out)))
        _, comp = connected_components(graph, directed=False)
        size = pd.Series(comp).value_counts()
        drop = held & (out["max_sim_train"].to_numpy() >= t)
        split = out["split"].to_numpy()
        rows.append({
            "threshold": f">= {t}",
            "pairs": len(p),
            "label_mismatch": round(float((label[p["i"]] != label[p["j"]]).mean()), 3),
            "val_leak": round(float(drop[split == "val"].mean()), 3),
            "test_leak": round(float(drop[split == "test"].mean()), 3),
            "val_kept": int(((split == "val") & ~drop).sum()),
            "test_kept": int(((split == "test") & ~drop).sum()),
            "clusters_gt1": int((size > 1).sum()),
            "posts_in_clusters_gt1": int(size[size > 1].sum()),
            "largest_cluster": int(size.max()),
        })
    return pd.DataFrame(rows).set_index("threshold")


def removed_labels(out: pd.DataFrame) -> pd.DataFrame:
    """Phân bố nhãn của tin val/test bị loại so với toàn bộ val/test gốc."""
    held = out[out["split"] != "train"]
    t = pd.DataFrame({"removed": held.loc[held["drop_reason"] != "", "label"].value_counts(normalize=True),
                      "all val+test": held["label"].value_counts(normalize=True)}).round(3)
    t.index.name = "label"
    return t


def parse_f1_table(md: str) -> dict[str, tuple[int, str]]:
    """Mục 2 của B9_dedup_f1.md → {"none" hoặc ">= 0.7": (số tin val, "Macro F1 [KTC]")}."""
    section = md.split("## 2.", 1)[1].split("## 3.", 1)[0]
    return {key: (int(n.replace(",", "")), f1) for key, n, f1 in F1_ROW_RE.findall(section)}


def precision_at(reviews: pd.DataFrame, threshold: float) -> str:
    """Tỷ lệ cặp đọc tay là "cùng một tin" trong các cặp có cosine ≥ threshold. Cặp lặp lại tính một lần."""
    df = reviews[(reviews["repeat"] == 0) & (reviews["sim"] >= threshold)]
    if df.empty:
        return "not sampled"
    k, n = int(df["same"].sum()), len(df)
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{lo:.2f}-{hi:.2f}]"


def loose_hash_stats(out: pd.DataFrame) -> dict:
    """Quy tắc hash lỏng (bỏ SĐT, URL, số): số tin val/test trùng hash với train, số cặp, tỷ lệ lệch nhãn."""
    train = set(out.loc[out["split"] == "train", "loose_hash"])
    leak = {s: out.loc[out["split"] == s, "loose_hash"].isin(train) for s in ("val", "test")}
    groups = out[out.duplicated("loose_hash", keep=False)].groupby("loose_hash")["label"]
    pairs = sum(len(g) * (len(g) - 1) // 2 for _, g in groups)
    differ = sum((len(g) ** 2 - (g.value_counts() ** 2).sum()) // 2 for _, g in groups)
    return {"val": int(leak["val"].sum()), "test": int(leak["test"].sum()),
            "val_rate": float(leak["val"].mean()), "test_rate": float(leak["test"].mean()),
            "pairs": pairs, "mismatch": differ / pairs if pairs else None}


def final_table(out: pd.DataFrame, pairs: pd.DataFrame, reviews: pd.DataFrame,
                f1: dict[str, tuple[int, str]]) -> pd.DataFrame:
    """Bảng B9 (#9): mỗi dòng một quy tắc khử trùng. Macro F1 là của cùng một mô hình và một lần dự đoán."""
    thr = threshold_table(out, pairs)
    n_val, n_test = int((out["split"] == "val").sum()), int((out["split"] == "test").sum())
    if f1["none"][0] != n_val:
        raise ValueError(f"{F1_SOURCE}: original val has {f1['none'][0]} posts, expected {n_val}")
    rows = [{"rule": "none (original ViReCAX)", "val_removed": 0, "test_removed": 0, "val_leak": "-", "test_leak": "-",
             "manual_precision": "-", "label_mismatch": "-", "macro_f1_val": f1["none"][1]}]
    for t in THRESHOLDS:
        key, r = f">= {t}", thr.loc[f">= {t}"]
        if f1[key][0] != r["val_kept"]:
            raise ValueError(f"{F1_SOURCE}: {key} has {f1[key][0]} val posts, expected {r['val_kept']}")
        rows.append({"rule": f"cosine {key}", "val_removed": n_val - int(r["val_kept"]),
                     "test_removed": n_test - int(r["test_kept"]), "val_leak": f"{r['val_leak']:.1%}",
                     "test_leak": f"{r['test_leak']:.1%}", "manual_precision": precision_at(reviews, t),
                     "label_mismatch": f"{r['label_mismatch']:.1%}", "macro_f1_val": f1[key][1]})
    loose = loose_hash_stats(out)
    rows.append({"rule": "loose hash (no phone, URL, digits)", "val_removed": loose["val"], "test_removed": loose["test"],
                 "val_leak": f"{loose['val_rate']:.1%}", "test_leak": f"{loose['test_rate']:.1%}",
                 "manual_precision": "no pairs",
                 "label_mismatch": f"{loose['mismatch']:.1%}" if loose["pairs"] else "no pairs",
                 "macro_f1_val": f1["none"][1] if loose["val"] == 0 else "not measured"})
    return pd.DataFrame(rows).set_index("rule")


def neighbor_agreement(out: pd.DataFrame, pairs: pd.DataFrame, split: str = "val") -> tuple[int, int]:
    """Trong các tin `split` bị loại vì trùng với train: số tin cùng nhãn với tin train giống nó nhất / tổng số tin."""
    sp, lab = out["split"].to_numpy(), out["label"].to_numpy()
    i, j, sim = pairs["i"].to_numpy(), pairs["j"].to_numpy(), pairs["sim"].to_numpy()
    a, b = (sp[i] == split) & (sp[j] == "train"), (sp[j] == split) & (sp[i] == "train")
    links = pd.DataFrame({"held": np.concatenate([i[a], j[b]]), "train": np.concatenate([j[a], i[b]]),
                          "sim": np.concatenate([sim[a], sim[b]])})
    dropped = np.flatnonzero((sp == split) & (out["drop_reason"].to_numpy() == "train_neighbor"))
    links = links[links["held"].isin(dropped)]
    nearest = links.loc[links.groupby("held")["sim"].idxmax()]
    return int((lab[nearest["held"]] == lab[nearest["train"]]).sum()), len(nearest)


def kept_notes(path: Path) -> str:
    """Giữ phần nhận xét viết tay khi tạo lại bảng."""
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if NOTES_HEADING in text:
            return NOTES_HEADING + text.split(NOTES_HEADING, 1)[1]
    return f"{NOTES_HEADING}\n\n_(to be written)_\n"


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows = df.astype(object).to_numpy()  # giữ số nguyên, không ép cả bảng sang float
    lines += ["| " + " | ".join(map(str, [i, *row])) + " |" for i, row in zip(df.index, rows)]
    return "\n".join(lines) + "\n"


def manual_report() -> str:
    reviews = load_reviews()
    agree, n_rep = repeat_agreement(reviews)
    text = ["# B9a: manual review of near-duplicate pairs (#8)\n",
            "Rater: Phước. Question per pair: is it the same job posting (reposted)? "
            "Round 1: 20 pairs in [0.8, 0.95), cosine shown. Blind round: 15 new pairs in [0.5, 0.8) "
            "plus 3 round-1 pairs repeated, cosine and ids hidden, order shuffled.\n\n",
            md_table(band_table(reviews)),
            f"\nRepeat consistency: {agree}/{n_rep} repeated pairs got the same label as in round 1.\n"]
    sr = second_rater()
    if sr:
        text.append(f"\nSecond rater ({sr['rater']}): {sr['agree']}/{sr['pairs']} agree, "
                    f"Cohen's kappa = {sr['kappa']}.\n")
    return "".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarise manual review and compare dedup thresholds (B9).")
    parser.add_argument("--manual-only", action="store_true", help="skip the threshold comparison")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    manual = manual_report()
    (FIGURES_DIR / "B9_manual_review.md").write_text(manual, encoding="utf-8")
    print(manual)

    if not args.manual_only:
        from src.data.clean import preprocess
        from src.data.dedup import dedup
        from src.data.load import load_all

        out, pairs = dedup(preprocess(load_all()))
        thr, rem = threshold_table(out, pairs), removed_labels(out)
        text = ("# B9b: dedup thresholds\n\n"
                "Leak = share of val/test posts with a train post at cosine >= threshold "
                "(these are removed). Label mismatch = share of pairs >= threshold with different labels.\n\n"
                + md_table(thr)
                + "\nLabel distribution of removed val/test posts (current threshold) vs all val/test:\n\n"
                + md_table(rem)
                + "\nMacro F1 before/after dedup: see B9_dedup_f1.md and B9_dedup_thresholds.md.\n")
        (FIGURES_DIR / "B9_thresholds.md").write_text(text, encoding="utf-8")
        print(text)

        f1_md = (FIGURES_DIR / F1_SOURCE).read_text(encoding="utf-8")
        delta = re.search(r"Before - after = .*?\[[^\]]+\]", f1_md).group(0)
        final = final_table(out, pairs, load_reviews(), parse_f1_table(f1_md))
        same, n = neighbor_agreement(out, pairs)
        path = FIGURES_DIR / "B9_dedup_thresholds.md"
        text = ("# B9: dedup rules compared (#9)\n\n"
                "Removed = val/test posts dropped by the rule. Leak = their share of the original split. "
                "Manual precision = pairs at or above the threshold read as the same post, with 95% Wilson CI; "
                "strata were sampled by band and none above 0.95. Label mismatch = pairs at or above the threshold "
                "with different labels. Macro F1 = baseline B8 fitted once on train, one prediction on the original val, "
                f"scored on the posts each rule keeps (from {F1_SOURCE}; val was not re-run). "
                "The frozen rule is cosine >= 0.7; it was chosen by leakage and manual reading, not by F1.\n\n"
                + md_table(final)
                + f"\n{delta} (original val minus val kept at 0.7, paired bootstrap).\n"
                + f"\nRemoved val posts with the same label as their nearest train post: {same}/{n} ({same / n:.1%}).\n\n"
                + kept_notes(path))
        path.write_text(text, encoding="utf-8")
        print(text)
    print(f"Wrote B9 tables to {FIGURES_DIR}")
