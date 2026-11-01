"""Tổng hợp đọc tay cặp gần trùng và so sánh các ngưỡng khử trùng (#8, #9; bảng B9).

Đầu vào (data/interim/, gitignored, tạo bằng scripts/review/):
- review_pairs.csv: vòng 1, 20 cặp trong [0,8; 0,95), cột same_post (Phước chấm).
- blind_results.csv: vòng mù, 15 cặp mới trong [0,5; 0,8) + 3 cặp lặp lại từ vòng 1, ẩn cosine khi chấm.
- blind_results_<rater>.csv (nếu có): người chấm thứ hai chấm lại 15 cặp mới, để tính kappa.

Ghi ra reports/progress1/figures/B9_manual_review.md và B9_thresholds.md. Chỉ có số đếm,
không có văn bản tin.

    python -m src.data.review                 # cả hai bảng (chạy dedup, khoảng 1 phút)
    python -m src.data.review --manual-only   # chỉ bảng đọc tay
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import cohen_kappa_score

from src.data.dedup import INTERIM_DIR, THRESHOLDS
from src.data.split import FIGURES_DIR

BANDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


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
    (FIGURES_DIR / "B9_manual_review.md").write_text(manual)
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
                + "\nMacro F1 before/after dedup: pending baseline runs (#21).\n")
        (FIGURES_DIR / "B9_thresholds.md").write_text(text)
        print(text)
    print(f"Wrote B9 tables to {FIGURES_DIR}")
