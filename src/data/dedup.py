"""Khử trùng lặp và gán cluster_id (plan-to-w6.md, mục 2.1 và quyết định 3).

So khớp trên phần nội dung: các trường đã làm sạch nền, ghép không có tên trường và
không ghi "(trống)" (nếu giữ phần khung này, hai tin ngắn khác nhau vẫn trông giống nhau),
rồi chuẩn hóa P0.

- Trùng hoàn toàn: cùng hash nội dung.
- Gần trùng: cosine TF-IDF ký tự (char_wb 3–5-gram, IDF học trên train) ≥ ngưỡng (0,7).
  Ngưỡng chọn bằng đọc tay hai vòng (#8): mọi cặp ≥ 0,7 đều là cùng một tin (28/28), dưới 0,7
  thì phần lớn là hai tin khác nhau. v1 dùng 0,9.
- cluster_id: thành phần liên thông của đồ thị (trùng hoàn toàn ∪ gần trùng), tính trên
  cả ba tập, để chia CV theo nhóm.
- Loại: bản trùng hoàn toàn cùng nhãn trong cùng một tập (giữ bản đầu); tin val/test có
  hàng xóm trong train (trùng hoàn toàn hoặc gần trùng). Không sửa nhãn: tin trùng khác
  nhãn được giữ và đếm trong báo cáo.
- loose_hash (chỉ để so sánh, không dùng để loại): hash sau khi bỏ SĐT, người liên hệ,
  URL và các token có chữ số, để bắt tin đăng lại chỉ khác thông tin liên hệ.

    python -m src.data.dedup     # in báo cáo, ghi data/interim/
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.clean import normalize_p0
from src.data.text import DEFAULT_FIELDS, build_texts

INTERIM_DIR = Path(__file__).resolve().parents[2] / "data" / "interim"
THRESHOLD = 0.7
THRESHOLDS = (0.7, 0.8, 0.9, 0.95)  # các ngưỡng so sánh trong B9
REVIEW_BANDS = ((0.9, 0.95), (0.8, 0.9))  # hai khoảng của vòng đọc tay 1 (#8)
VECTORIZER_KW = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                     sublinear_tf=True, dtype=np.float32)

CONTENT_KW = dict(markers=False, empty="", sep="\n")
LOOSE_FIELDS = tuple(f for f in DEFAULT_FIELDS if f not in ("phone", "contact_name"))
URL_RE = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:com|vn|net|org)\b\S*")
DIGIT_TOKEN_RE = re.compile(r"\S*\d\S*")


def content_text(df: pd.DataFrame, fields=DEFAULT_FIELDS) -> pd.Series:
    """Nội dung dùng để so khớp. df là các trường đã qua clean_fields()."""
    return build_texts(df, fields=fields, **CONTENT_KW).map(normalize_p0)


def loose_text(s: str) -> str:
    """Bỏ URL và mọi token có chữ số (SĐT, lương, ngày...)."""
    s = URL_RE.sub(" ", s)
    s = DIGIT_TOKEN_RE.sub(" ", s)
    return " ".join(s.split())


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def similarity_pairs(texts: np.ndarray, is_train: np.ndarray, min_sim: float = min(THRESHOLDS),
                     chunk: int = 1000) -> tuple[pd.DataFrame, np.ndarray]:
    """Mọi cặp vị trí (i < j) có cosine ≥ min_sim, và với mỗi tin, độ giống lớn nhất
    với một tin train khác (max_sim_train)."""
    X = TfidfVectorizer(**VECTORIZER_KW).fit(texts[is_train]).transform(texts)
    n = X.shape[0]
    train_idx = np.flatnonzero(is_train)
    max_sim_train = np.zeros(n, dtype=np.float32)
    parts = []
    for start in range(0, n, chunk):
        S = (X[start:start + chunk] @ X.T).toarray()
        rows = np.arange(S.shape[0])
        S[rows, rows + start] = -1  # bỏ chính nó
        max_sim_train[start:start + len(rows)] = S[:, train_idx].max(axis=1)
        r, c = np.nonzero(S >= min_sim)
        keep = r + start < c
        r, c = r[keep], c[keep]
        parts.append(pd.DataFrame({"i": r + start, "j": c, "sim": S[r, c]}))
    pairs = pd.concat(parts, ignore_index=True)
    pairs["sim"] = pairs["sim"].clip(upper=1.0)
    return pairs, max_sim_train.clip(max=1.0)


def dedup(df: pd.DataFrame, threshold: float = THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """df từ preprocess(). Trả về (df thêm cột content_hash, loose_hash, max_sim_train,
    cluster_id, cluster_size, drop_reason; bảng mọi cặp có cosine ≥ min(threshold, *THRESHOLDS)).
    Không xóa dòng nào: lọc bằng drop_reason == ""."""
    out = df.reset_index(drop=True)
    content = content_text(out)
    out["content_hash"] = content.map(md5)
    out["loose_hash"] = content_text(out, LOOSE_FIELDS).map(loose_text).map(md5)
    is_train = (out["split"] == "train").to_numpy()
    # Lấy cặp tới ngưỡng thấp nhất cần dùng; nếu không, ngưỡng < min(THRESHOLDS) sẽ thiếu cạnh khi dựng cụm.
    pairs, out["max_sim_train"] = similarity_pairs(content.to_numpy(), is_train,
                                                   min_sim=min(threshold, *THRESHOLDS))

    # Cạnh của đồ thị: mỗi bản trùng hoàn toàn nối với bản đầu tiên, cộng các cặp gần trùng.
    first = out.index.to_series().groupby(out["content_hash"]).transform("min").to_numpy()
    exact = first != out.index.to_numpy()
    near = pairs[pairs["sim"] >= threshold]
    i = np.concatenate([first[exact], near["i"].to_numpy()])
    j = np.concatenate([out.index.to_numpy()[exact], near["j"].to_numpy()])
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(out), len(out)))
    _, cluster = connected_components(graph, directed=False)
    out["cluster_id"] = cluster
    out["cluster_size"] = out.groupby("cluster_id")["cluster_id"].transform("size")

    train_hashes = set(out.loc[is_train, "content_hash"])
    train_neighbor = ~is_train & ((out["max_sim_train"] >= threshold)
                                  | out["content_hash"].isin(train_hashes))
    out["drop_reason"] = ""
    out.loc[train_neighbor, "drop_reason"] = "train_neighbor"
    out.loc[out.duplicated(["split", "content_hash", "label"]), "drop_reason"] = "exact_dup"
    return out, pairs


def describe_pairs(out: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Gắn mã tin, tập, nhãn cho hai phía của mỗi cặp; tập xếp theo thứ tự train, val, test."""
    order = {"train": 0, "val": 1, "test": 2}
    cols = ["recruitment_id", "split", "label"]
    a = out.loc[pairs["i"], cols].reset_index(drop=True)
    b = out.loc[pairs["j"], cols].reset_index(drop=True)
    swap = (a["split"].map(order) > b["split"].map(order)).to_numpy()
    a[swap], b[swap] = b[swap].to_numpy(), a[swap].to_numpy()
    return pd.DataFrame({
        "id_a": a["recruitment_id"], "id_b": b["recruitment_id"],
        "splits": a["split"] + "-" + b["split"],
        "label_a": a["label"], "label_b": b["label"],
        "sim": pairs["sim"].round(4).to_numpy(),
    })


def report(out: pd.DataFrame, pairs: pd.DataFrame) -> None:
    named = describe_pairs(out, pairs)
    print("Near-duplicate pairs by threshold")
    rows = {}
    for t in THRESHOLDS:
        p = named[named["sim"] >= t]
        rows[f">= {t}"] = {"pairs": len(p), **p["splits"].value_counts().to_dict(),
                           "label_mismatch": round((p["label_a"] != p["label_b"]).mean(), 3)}
    print(pd.DataFrame(rows).T.fillna(0).to_string(), "\n")

    print("Leakage: share of val/test posts with a train neighbor")
    held = out[out["split"] != "train"]
    train_hashes = set(out.loc[out["split"] == "train", "content_hash"])
    leak = {"exact": held["content_hash"].isin(train_hashes)}
    leak |= {f">= {t}": held["max_sim_train"] >= t for t in THRESHOLDS}
    print(pd.DataFrame(leak).groupby(held["split"]).agg(["sum", "mean"]).round(3).to_string(), "\n")

    multi = out[out["cluster_size"] > 1]
    print(f"Clusters (threshold {THRESHOLD}): {out['cluster_id'].nunique()} clusters, "
          f"{multi['cluster_id'].nunique()} with >1 post covering {len(multi)} posts, "
          f"largest {out['cluster_size'].max()}")
    loose = out.groupby("loose_hash").filter(lambda g: len(g) > 1)
    print(f"Loose hash (no phone/contact/URL/digits): {loose['loose_hash'].nunique()} groups, "
          f"{len(loose)} posts; {(loose.groupby('loose_hash')['content_hash'].nunique() > 1).sum()} "
          "groups are not exact duplicates\n")

    print("Funnel (rows kept by split)")
    funnel = pd.crosstab(out["split"], out["drop_reason"].replace("", "kept"), margins=True)
    print(funnel.to_string(), "\n")
    kept = out[out["drop_reason"] == ""]
    print("Label distribution after dedup")
    print(pd.crosstab(kept["split"], kept["label"], normalize="index").round(3).to_string())


def review_sample(out: pd.DataFrame, pairs: pd.DataFrame, n: int = 10, seed: int = 42) -> pd.DataFrame:
    """n cặp ở mỗi khoảng trong REVIEW_BANDS ([0,9; 0,95) và [0,8; 0,9)) để đọc tay."""
    picks = [pairs[(pairs["sim"] >= lo) & (pairs["sim"] < hi)]
             .sample(min(n, ((pairs["sim"] >= lo) & (pairs["sim"] < hi)).sum()), random_state=seed)
             for lo, hi in REVIEW_BANDS]
    sample = pd.concat(picks, ignore_index=True)
    named = describe_pairs(out, sample)
    named["text_a"] = out.loc[sample["i"], "text"].str[:1500].to_numpy()
    named["text_b"] = out.loc[sample["j"], "text"].str[:1500].to_numpy()
    named["same_post"] = ""  # điền tay: yes / no
    return named


if __name__ == "__main__":
    from src.data.clean import preprocess
    from src.data.load import load_all

    out, pairs = dedup(preprocess(load_all()))
    report(out, pairs)

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["recruitment_id", "split", "label", "content_hash", "loose_hash",
            "max_sim_train", "cluster_id", "cluster_size", "drop_reason"]
    out[cols].to_csv(INTERIM_DIR / "dedup.csv", index=False)
    describe_pairs(out, pairs).to_csv(INTERIM_DIR / "near_pairs.csv", index=False)
    print(f"\nWrote dedup.csv, near_pairs.csv to {INTERIM_DIR}")
    review = INTERIM_DIR / "review_pairs.csv"
    if review.exists():  # đã có kết quả đọc tay, không ghi đè
        print(f"Kept existing {review.name} (holds manual labels)")
    else:
        review_sample(out, pairs).to_csv(review, index=False)
        print(f"Wrote {review.name}")
