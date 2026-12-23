"""Hai phép kiểm cho mục 3.2 của báo cáo cuối kỳ (#223). Chỉ dùng train.

1. Từ đặc trưng (B5) có do tin đăng lại không: tính lại log-odds khi mỗi cụm tin gần trùng (`cluster_id`)
   chỉ giữ tin đầu tiên theo thứ tự trong train, rồi so 15 n-gram đứng đầu của mỗi nhãn với bản đủ tin.
2. Cụm giục giã (B14) gặp ở WARNING, SEEDING nhiều hơn có phải chỉ vì tin dài hơn không: tỉ lệ tin chứa cụm
   trong từng nhóm tứ phân vị độ dài. Độ dài và cụm từ cùng tính trên TEXT_FIELDS (tiêu đề, mô tả, quyền lợi).

    python -m src.eda.text_checks     # ghi reports/final/figures/B5_text_checks.md
"""
from pathlib import Path

import pandas as pd

from src.data.clean import normalize_p0
from src.eda.keywords import TEXT_FIELDS
from src.eda.missing import md_table
from src.eda.ngrams import TOP_K, label_log_odds, top_ngrams
from src.viz.style import LABEL_ORDER

OUT = Path(__file__).resolve().parents[2] / "reports" / "final" / "figures" / "B5_text_checks.md"
PHRASES = ("tuyển gấp", "làm ngay", "nhận việc")
BINS = ("Q1 (shortest)", "Q2", "Q3", "Q4 (longest)")


def one_per_cluster(df: pd.DataFrame) -> pd.DataFrame:
    """Giữ tin đầu tiên của mỗi cụm, theo thứ tự dòng của df."""
    return df.drop_duplicates("cluster_id", keep="first")


def compare_tops(full: pd.DataFrame, dedup: pd.DataFrame) -> pd.DataFrame:
    """Mỗi nhãn một dòng: số n-gram còn trong top khi giữ một tin mỗi cụm, n-gram bị loại, n-gram mới vào."""
    rows = []
    for label in LABEL_ORDER:
        a = list(full.loc[full["label"] == label, "ngram"])
        b = list(dedup.loc[dedup["label"] == label, "ngram"])
        markers = dedup.loc[dedup["label"] == label, "marker"]
        rows.append({"label": label, "kept": len(set(a) & set(b)),
                     "left the top list": ", ".join(g for g in a if g not in b) or "–",
                     "entered the top list": ", ".join(g for g in b if g not in a) or "–",
                     "(trống) n-grams in the new list": int((markers == "empty").sum())})
    return pd.DataFrame(rows).set_index("label")


def phrase_by_length(texts: pd.Series, labels: pd.Series, phrases=PHRASES) -> pd.DataFrame:
    """Tỉ lệ tin (%) chứa từng cụm, theo nhóm tứ phân vị độ dài (âm tiết tách theo khoảng trắng) và nhãn."""
    length = texts.str.split().str.len()
    group = pd.qcut(length, 4, labels=list(BINS))
    rows = []
    for phrase in phrases:
        hit = texts.str.contains(phrase, regex=False)
        share = hit.groupby([group, labels], observed=True).mean().unstack() * 100
        for name in BINS:
            rows.append({"phrase": phrase, "length group": name,
                         **{lab: f"{share.loc[name, lab]:.1f}" for lab in LABEL_ORDER}})
    return pd.DataFrame(rows).set_index("phrase")


def free_text(df: pd.DataFrame) -> pd.Series:
    return df[list(TEXT_FIELDS)].fillna("").astype(str).agg(" \n ".join, axis=1).map(normalize_p0)


if __name__ == "__main__":
    from src.data.split import VERSION, load_data

    train = load_data("train")
    dedup = one_per_cluster(train)
    tops = compare_tops(top_ngrams(label_log_odds(train)), top_ngrams(label_log_odds(dedup)))
    by_length = phrase_by_length(free_text(train), train["label"])
    text = [f"# B5 checks: reposted ads and post length (train, {VERSION})\n\n",
            f"## Top {TOP_K} n-grams with one post per near-duplicate cluster\n\n",
            f"Same method as B5. All posts: {len(train)}; one post per `cluster_id` (first in train order): "
            f"{len(dedup)}. `kept` = n-grams of the original top {TOP_K} still in the new top {TOP_K}.\n\n",
            md_table(tops),
            "\n## Share of posts (%) containing a phrase, by length group\n\n",
            f"Fields: {', '.join(TEXT_FIELDS)}, after P0. Length = whitespace-separated syllables of these fields, "
            "quartiles over all train posts. Substring match, so shares can differ slightly from B14 "
            "(word segmentation).\n\n",
            md_table(by_length)]
    OUT.write_text("".join(text), encoding="utf-8")
    print(f"Saved {OUT.name} to {OUT.parent}")
