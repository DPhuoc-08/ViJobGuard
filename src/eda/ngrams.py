"""B5: n-gram đặc trưng nhất của từng nhãn (#18, mục 4.4 của báo cáo). Chỉ dùng train, cột `text`.

- Unigram và bigram âm tiết (cùng cách tách token với baseline #16), bỏ n-gram có trong < 20 tin.
- Log-odds có làm trơn theo informative Dirichlet prior (Monroe, Colaresi & Quinn 2008, mục 3.5),
  mỗi nhãn so với hai nhãn còn lại gộp lại. Với n-gram w, nhóm i (một nhãn) và j (phần còn lại):
      δ_w = log[(y_iw + α_w) / (n_i + α_0 − y_iw − α_w)] − log[(y_jw + α_w) / (n_j + α_0 − y_jw − α_w)]
      σ²_w ≈ 1/(y_iw + α_w) + 1/(y_jw + α_w),       z_w = δ_w / σ_w
  y là số lần xuất hiện, n là tổng số lần xuất hiện của mọi n-gram trong nhóm. Prior lấy từ chính
  train: α_w = α_0 · y_w / n. Mặc định α_0 = n, tức α_w = y_w (cách dùng phổ biến khi không có
  corpus nền riêng); đổi bằng tham số alpha0.
- N-gram dính tới tên trường ("lương tối thiểu") hoặc "(trống)" được đánh dấu, KHÔNG lọc bỏ:
  nếu chúng đứng đầu danh sách thì mô hình có thể học "đường tắt" từ việc thiếu trường (#18, H2).

    python -m src.eda.ngrams      # ghi reports/progress1/figures/B5_ngrams.md
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from src.data.clean import normalize_p0
from src.data.load import LABELS
from src.data.text import MARKERS, build_text

TEXT_COL = "text"
NGRAM_RANGE = (1, 2)
MIN_DF = 20
TOP_K = 15
TOKEN_PATTERN = r"(?u)\b\w+\b"      # giống baseline (#16): giữ token 1 ký tự ("ở", "y")
NOTES_HEADING = "## Nhận xét"
DEFAULT_NOTES = ("_(2–3 câu, viết sau khi đọc bảng: n-gram nào nổi bật ở mỗi nhãn, có tên trường "
                 "hay (trống) đứng đầu không, và điều đó ảnh hưởng gì đến mô hình.)_")


def marker_ngrams(ngram_range=NGRAM_RANGE) -> dict[str, str]:
    """N-gram sinh ra từ khung văn bản (tên trường, "(trống)", dấu nối giữa hai trường).

    Lấy từ build_text() của một tin rỗng sau P0, nên khớp đúng văn bản thật. Trả về
    {n-gram: "empty"} nếu có chữ "trống", ngược lại {n-gram: "field"}.
    """
    skeleton = normalize_p0(build_text({}))
    vec = CountVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=ngram_range).fit([skeleton])
    return {g: ("empty" if "trống" in g.split() else "field") for g in vec.get_feature_names_out()}


def field_edge_words() -> tuple[set[str], set[str]]:
    """(từ đầu, từ cuối) của các tên trường trong MARKERS, sau P0 và cùng cách tách token.

    Ví dụ "Công ty" cho từ đầu "công", từ cuối "ty"; "Địa điểm" cho "địa", "điểm".
    """
    firsts, lasts = set(), set()
    for name in MARKERS.values():
        words = re.findall(TOKEN_PATTERN, normalize_p0(name))
        firsts.add(words[0])
        lasts.add(words[-1])
    return firsts, lasts


def ngram_marker(gram: str, skeleton: dict[str, str], edges: tuple[set[str], set[str]]) -> str:
    """Nhãn marker của một n-gram: "empty", "field" hoặc "".

    Ngoài n-gram của khung (marker_ngrams), một bigram cũng là "field" nếu nó nằm vắt qua ranh giới
    tên trường / giá trị: từ đầu là từ cuối của một tên trường ("ty xxx" từ "công ty: <xxx>",
    "thiểu 3" từ "lương tối thiểu: 3..."), hoặc từ sau là từ đầu của một tên trường ("xxx địa" từ
    "<xxx> | địa điểm", "000 giới" từ "...000 | giới tính"). Quy tắc này có thể đánh dấu nhầm n-gram
    có nghĩa thật (ví dụ "lương tháng", vì "lương" là từ cuối của "loại lương").
    """
    words = gram.split()
    if "trống" in words:
        return "empty"
    if gram in skeleton:
        return skeleton[gram]
    firsts, lasts = edges
    if len(words) == 2 and (words[0] in lasts or words[1] in firsts):
        return "field"
    return ""


def count_ngrams(texts, min_df: int = MIN_DF, ngram_range=NGRAM_RANGE) -> tuple[np.ndarray, sparse.csr_matrix]:
    """(danh sách n-gram, ma trận đếm tin × n-gram), đã bỏ n-gram có trong < min_df tin."""
    texts = list(texts)
    vec = CountVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=ngram_range, min_df=min_df)
    try:
        X = vec.fit_transform(texts) if min_df <= len(texts) else None
    except ValueError:                              # sklearn: "After pruning, no terms remain"
        X = None
    if X is None:
        raise ValueError(f"no n-gram appears in at least {min_df} posts ({len(texts)} posts given)")
    return vec.get_feature_names_out(), X.tocsr()


def log_odds_dirichlet(y_i: np.ndarray, y_j: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """δ và z của nhóm i so với nhóm j (Monroe và cộng sự 2008, công thức 16, 18–20).

    y_i, y_j: số lần xuất hiện của mỗi n-gram trong hai nhóm; alpha: prior cho từng n-gram (> 0).
    """
    y_i, y_j, alpha = (np.asarray(a, dtype=float) for a in (y_i, y_j, alpha))
    if (alpha <= 0).any():
        raise ValueError("alpha must be positive for every n-gram")
    n_i, n_j, a0 = y_i.sum(), y_j.sum(), alpha.sum()
    delta = (np.log((y_i + alpha) / (n_i + a0 - y_i - alpha))
             - np.log((y_j + alpha) / (n_j + a0 - y_j - alpha)))
    z = delta / np.sqrt(1 / (y_i + alpha) + 1 / (y_j + alpha))
    return delta, z


def label_log_odds(df: pd.DataFrame, text_col: str = TEXT_COL, min_df: int = MIN_DF,
                   alpha0: float | None = None, ngram_range=NGRAM_RANGE) -> pd.DataFrame:
    """Bảng dài: mỗi (nhãn, n-gram) một dòng, cột label, ngram, z, delta, count, docs, docs_share, docs_all, marker.

    docs: số tin của nhãn đó chứa n-gram; docs_share: docs / số tin của nhãn; docs_all: số tin (mọi nhãn).
    """
    bad = set(df["label"]) - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels {sorted(bad)}")
    vocab, X = count_ngrams(df[text_col], min_df, ngram_range)
    labels = df["label"].to_numpy()
    total = np.asarray(X.sum(axis=0)).ravel()
    present = (X > 0).astype(np.int64)
    docs_all = np.asarray(present.sum(axis=0)).ravel()
    a0 = float(total.sum()) if alpha0 is None else float(alpha0)
    alpha = a0 * total / total.sum()
    skeleton, edges = marker_ngrams(ngram_range), field_edge_words()

    frames = []
    for label in LABELS:
        mask = labels == label
        y_i = np.asarray(X[mask].sum(axis=0)).ravel()
        delta, z = log_odds_dirichlet(y_i, total - y_i, alpha)
        docs = np.asarray(present[mask].sum(axis=0)).ravel()
        frames.append(pd.DataFrame({
            "label": label, "ngram": vocab, "z": z, "delta": delta, "count": y_i,
            "docs": docs, "docs_share": docs / max(mask.sum(), 1), "docs_all": docs_all,
            "marker": [ngram_marker(g, skeleton, edges) for g in vocab],
        }))
    return pd.concat(frames, ignore_index=True)


def top_ngrams(table: pd.DataFrame, k: int = TOP_K) -> pd.DataFrame:
    """k n-gram có z lớn nhất của mỗi nhãn, theo thứ tự LABELS, thêm cột rank."""
    out = (table.sort_values(["label", "z"], ascending=[True, False])
           .groupby("label", sort=False).head(k).copy())
    out["label"] = pd.Categorical(out["label"], categories=list(LABELS), ordered=True)
    out = out.sort_values(["label", "z"], ascending=[True, False])
    out["rank"] = out.groupby("label", observed=True).cumcount() + 1
    return out.reset_index(drop=True)


def existing_notes(path: Path) -> str:
    """Giữ phần nhận xét viết tay đã có trong B5_ngrams.md khi chạy lại script."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    return text.split(NOTES_HEADING, 1)[1].strip() if NOTES_HEADING in text else ""


def to_markdown(top: pd.DataFrame, n_posts: pd.Series, alpha0_note: str, min_df: int = MIN_DF,
                notes: str = "") -> str:
    """B5_ngrams.md: phương pháp, một bảng cho mỗi nhãn, tóm tắt n-gram đánh dấu, chỗ viết nhận xét."""
    lines = ["# B5: most distinctive n-grams per label (train, v2)\n",
             f"Column `text` (P0). Syllable unigrams + bigrams, kept if in >= {min_df} posts. "
             "Log-odds with informative Dirichlet prior (Monroe, Colaresi & Quinn 2008), each label vs the "
             f"other two; prior from train counts ({alpha0_note}). Ranked by z-score. "
             "`docs` = posts of that label containing the n-gram (share of the label's posts); "
             "`docs_all` = posts of any label. `marker`: field = part of a field name / separator, or a "
             "bigram across a field name and its value (first word = last word of a field name, e.g. "
             "`ty xxx` from \"công ty: <xxx>\"; or second word = first word of a field name, e.g. `xxx địa` "
             "from \"<xxx> | địa điểm\"); empty = involves \"(trống)\". Flagged n-grams are kept on purpose "
             "(possible missing-field / template shortcut, see H2). The boundary rule can also flag a "
             "meaningful n-gram (e.g. `lương tháng`, `tuyển nhân`, `chỉ cần`, since \"lương\", \"tuyển\", "
             "\"chỉ\" end the field names \"loại lương\", \"số lượng tuyển\", \"chứng chỉ\"); read flagged rows "
             "before counting them as template.\n",
             "Posts: " + ", ".join(f"{lab} {int(n_posts.get(lab, 0)):,}" for lab in LABELS) + ".\n"]
    for label in LABELS:
        sub = top[top["label"] == label]
        lines += [f"\n## {label}\n", "| # | n-gram | z | delta | docs (share) | docs_all | marker |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r.rank} | {r.ngram} | {r.z:.1f} | {r.delta:.2f} | {r.docs:,} ({r.docs_share:.0%}) "
                  f"| {r.docs_all:,} | {r.marker} |" for r in sub.itertuples()]
    flagged = top[top["marker"] != ""].groupby("label", observed=True).size().reindex(list(LABELS), fill_value=0)
    note_body = notes.strip() or DEFAULT_NOTES
    lines += ["\n## Field-name / (trống) n-grams in the top lists\n",
              ", ".join(f"{lab}: {flagged[lab]}/{(top['label'] == lab).sum()}" for lab in LABELS) + ".\n",
              f"\n{NOTES_HEADING}\n", note_body + "\n"]
    return "\n".join(lines)


if __name__ == "__main__":
    from src.data.split import load_data
    from src.viz.style import FIGURES_DIR

    parser = argparse.ArgumentParser(description="B5: most distinctive n-grams per label (log-odds, Dirichlet prior).")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--min-df", type=int, default=MIN_DF)
    parser.add_argument("--alpha0", type=float, default=None, help="prior strength (default: total n-gram count)")
    parser.add_argument("--no-write", action="store_true", help="print only, do not write B5_ngrams.md")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")    # n-gram là chữ tiếng Việt; console Windows mặc định cp1252 sẽ lỗi

    train = load_data("train")
    table = label_log_odds(train, min_df=args.min_df, alpha0=args.alpha0)
    top = top_ngrams(table, args.k)
    note = "alpha0 = total n-gram count, i.e. alpha_w = train count of w" if args.alpha0 is None \
        else f"alpha0 = {args.alpha0:g}"
    out = FIGURES_DIR / "B5_ngrams.md"
    text = to_markdown(top, train["label"].value_counts(), note, args.min_df, notes=existing_notes(out))
    print(f"{table['ngram'].nunique():,} n-grams kept (>= {args.min_df} posts)\n")
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(top[["label", "rank", "ngram", "z", "delta", "docs", "docs_all", "marker"]].round(2).to_string(index=False))
    if not args.no_write:
        out.write_text(text, encoding="utf-8")
        print(f"\nSaved {out}")
