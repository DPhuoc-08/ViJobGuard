"""Lấy mẫu cặp cho vòng chấm mù (#8). Ghi vào data/interim/ (gitignored).

    python -m scripts.review.sample_blind                       # vòng mù của Phước (seed 2026)
    python -m scripts.review.sample_blind --second-rater dat    # 15 cặp mới, xáo lại cho người thứ hai

Vòng của Phước: 8 cặp [0,7; 0,8), 4 cặp [0,6; 0,7), 3 cặp [0,5; 0,6) chưa có ở vòng 1,
cộng 3 cặp lặp lại từ vòng 1 (1 cặp ≥ 0,9, 2 cặp [0,8; 0,9)) để đo độ nhất quán.
- blind_pairs.csv: thứ tự hiển thị, không có cosine.
- blind_key.csv: đáp án (khoảng, cosine, cặp lặp). Người chấm không mở file này.
Người thứ hai: cùng 15 cặp mới (không có cặp lặp), xáo thứ tự và đảo A/B lại → blind_pairs_<tên>.csv.
"""
import argparse

import numpy as np
import pandas as pd

from src.data.dedup import INTERIM_DIR

SEED = 2026
BANDS = [(0.7, 0.8, 8), (0.6, 0.7, 4), (0.5, 0.6, 3)]
REPEATS = [(0.9, 0.95, 1), (0.8, 0.9, 2)]


def shuffle(key: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Đảo A/B ngẫu nhiên và xáo thứ tự, để vị trí không gợi ý gì cho người chấm."""
    rng = np.random.default_rng(seed)
    key = key.copy()
    swap = rng.random(len(key)) < 0.5
    key.loc[swap, ["id_a", "id_b"]] = key.loc[swap, ["id_b", "id_a"]].to_numpy()
    key = key.sample(frac=1, random_state=seed).reset_index(drop=True)
    key.insert(0, "pair", np.arange(1, len(key) + 1))
    return key


def first_rater() -> pd.DataFrame:
    from src.data.clean import preprocess
    from src.data.dedup import content_text, similarity_pairs
    from src.data.load import load_all

    df = preprocess(load_all()).reset_index(drop=True)
    pairs, _ = similarity_pairs(content_text(df).to_numpy(), (df["split"] == "train").to_numpy(), min_sim=0.5)
    pairs["id_a"] = df.loc[pairs["i"], "recruitment_id"].to_numpy()
    pairs["id_b"] = df.loc[pairs["j"], "recruitment_id"].to_numpy()

    round1 = pd.read_csv(INTERIM_DIR / "review_pairs.csv", dtype=str, keep_default_na=False)
    seen = set(zip(round1["id_a"], round1["id_b"])) | set(zip(round1["id_b"], round1["id_a"]))
    fresh = pairs[[(a, b) not in seen for a, b in zip(pairs["id_a"], pairs["id_b"])]]

    picks = []
    for lo, hi, n in BANDS:
        band = fresh[(fresh["sim"] >= lo) & (fresh["sim"] < hi)]
        picks.append(band.sample(n, random_state=SEED).assign(band=f"[{lo}, {hi})", repeat=0))
    r1 = round1.assign(sim=round1["sim"].astype(float))
    for lo, hi, n in REPEATS:
        band = r1[(r1["sim"] >= lo) & (r1["sim"] < hi)]
        picks.append(band.sample(n, random_state=SEED).assign(band=f"[{lo}, {hi})", repeat=1))
    key = shuffle(pd.concat(picks, ignore_index=True)[["id_a", "id_b", "sim", "band", "repeat"]], SEED)
    key["sim"] = key["sim"].astype(float).round(4)
    return key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample pairs for the blind review round.")
    parser.add_argument("--second-rater", metavar="NAME", help="reshuffle the new pairs for a second rater")
    args = parser.parse_args()

    if args.second_rater:
        key = pd.read_csv(INTERIM_DIR / "blind_key.csv", dtype=str, keep_default_na=False)
        new = shuffle(key.loc[key["repeat"] == "0", ["id_a", "id_b"]], SEED + 1)
        out = INTERIM_DIR / f"blind_pairs_{args.second_rater}.csv"
        new.to_csv(out, index=False)
        print(f"Wrote {len(new)} pairs to {out.name}")
    else:
        key = first_rater()
        key.to_csv(INTERIM_DIR / "blind_key.csv", index=False)
        key[["pair", "id_a", "id_b"]].to_csv(INTERIM_DIR / "blind_pairs.csv", index=False)
        print(f"Wrote {len(key)} pairs to blind_pairs.csv and blind_key.csv")
        print(key.groupby(["band", "repeat"]).size().to_string())
