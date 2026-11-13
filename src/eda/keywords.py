"""B14: từ khóa phổ biến theo số tin chứa từ (#75, mục 3.5.1 của báo cáo). Chỉ dùng train.

- Dựng lại văn bản không có tên trường và "(trống)": build_texts(markers=False, empty=""), rồi P0.
- Tách từ bằng VnCoreNLP (segmented_fields, có cache) để giữ từ ghép ("nhân_viên"), rồi chỉ đếm trên
  các trường văn bản tự do TEXT_FIELDS. Các trường còn lại là giá trị chọn sẵn ("toàn thời gian",
  "không yêu cầu", "nam") nên sẽ chiếm hết top nếu đếm cả.
- Document frequency: mỗi từ chỉ tính một lần cho mỗi tin. Bigram là hai từ liền nhau trong cùng một trường.
- Chỉ giữ từ có chữ cái, dài từ 2 ký tự, không phải dấu che SĐT ("xxx"). Bỏ STOPWORDS chỉ khi lập bảng
  này; pipeline P0 vẫn giữ stopword.

    python -m src.eda.keywords     # ghi B14_keyword_freq.md (lần đầu cần Java để tách từ, vài phút)
"""
import re
from collections import Counter

import pandas as pd

from src.data.clean import normalize_p0
from src.data.text import DEFAULT_ORDER, build_texts
from src.eda.missing import md_table
from src.prep.segment import SEP, segmented_fields
from src.viz.style import FIGURES_DIR, LABEL_ORDER

TEXT_FIELDS = ("title", "body", "benefit")
STOPWORDS = frozenset({
    "và", "có", "được", "từ", "tại", "không", "theo", "các", "cho", "đến", "trong", "để", "của",
    "hoặc", "khi", "về", "với", "sẽ", "là", "qua", "trên", "sau", "lên", "thêm", "những", "này",
    "một", "cũng", "đã", "thì", "mà", "như", "nên", "vào", "ra", "bị", "rất", "nhiều", "đang", "còn",
})
WORD = re.compile(r"^[^\W\d_]+(?:_[^\W\d_]+)*$")   # chỉ chữ cái, có thể nối bằng "_"
TOP_ALL, TOP_LABEL = 30, 15
NOTES = (
    "- Từ phổ biến gần như giống nhau ở cả ba nhãn: tuyển, lương, làm_việc, cần, công_việc đều nằm trong top 15 "
    "của mọi nhãn (toàn train: tuyển 67,9%, lương 66,8% số tin), nên đây là phần khung chung của tin tuyển dụng; "
    "ngược lại, từ đặc trưng ở B5 là các từ ít gặp hơn như lơ xe, tìm việc (WARNING) hay bhxh, bhyt (SEEDING).\n"
    "- Khác biệt giữa các nhãn nằm ở tỉ lệ: các cụm giục giã như tuyển gấp (CLEAN 5,6%, WARNING 11,7%, "
    "SEEDING 18,1%), làm ngay (5,2% / 11,5% / 11,9%) và nhận việc (7,0% / 14,6% / 12,6%) gặp ở WARNING và "
    "SEEDING nhiều gần gấp đôi đến hơn gấp ba CLEAN, còn bhxh có mặt ở 47,2% tin SEEDING so với 8,1% tin CLEAN, "
    "khớp với vị trí số 1 của nó ở B5; một phần chênh lệch đến từ việc tin SEEDING dài hơn (H3).\n"
    "- Bỏ stopword chỉ dùng cho bảng này và có giá phải trả: bigram cần kinh_nghiệm (632 tin) có ít nhất 595 tin "
    "thật ra là \"không cần kinh_nghiệm\", nghĩa ngược lại; vì vậy pipeline P0 giữ stopword, và mô hình cần học "
    "cụm từ cùng ngữ cảnh chứ không chỉ sự có mặt của từ phổ biến.\n"
)


def keyword_texts(df: pd.DataFrame) -> pd.Series:
    """Văn bản đã tách từ, không có tên trường, các trường ngăn bởi SEP."""
    return build_texts(df, markers=False, empty="", sep=SEP).map(normalize_p0).map(segmented_fields)


def is_keyword(word: str) -> bool:
    return bool(WORD.match(word)) and len(word) > 1 and "xxx" not in word and word not in STOPWORDS


def doc_terms(text: str, fields=TEXT_FIELDS) -> tuple[set[str], set[str]]:
    """(unigram, bigram) xuất hiện trong một tin, chỉ trên các trường `fields`."""
    parts = text.split(SEP.strip())
    idx = {f: i for i, f in enumerate(DEFAULT_ORDER)}
    unigrams, bigrams = set(), set()
    for f in fields:
        words = parts[idx[f]].split()
        unigrams.update(w for w in words if is_keyword(w))
        bigrams.update(f"{a} {b}" for a, b in zip(words, words[1:]) if is_keyword(a) and is_keyword(b))
    return unigrams, bigrams


def df_table(term_sets: list[set[str]], labels: pd.Series) -> pd.DataFrame:
    """Số tin chứa từng từ, toàn bộ và theo nhãn (cột: all, clean, warning, seeding)."""
    labels = list(labels)
    counts = {"all": Counter()} | {lab: Counter() for lab in LABEL_ORDER}
    for terms, lab in zip(term_sets, labels):
        counts["all"].update(terms)
        counts[lab].update(terms)
    return pd.DataFrame(counts).fillna(0).astype(int)[["all", *LABEL_ORDER]]


def top_table(table: pd.DataFrame, n_docs: pd.Series, column: str, k: int) -> pd.DataFrame:
    """k từ nhiều tin nhất theo `column`, kèm số tin và % trên số tin của nhóm đó."""
    top = table[column].sort_values(ascending=False, kind="stable").head(k)
    return pd.DataFrame({"term": top.index, "posts": top.to_numpy(),
                         "%": (top.to_numpy() / n_docs[column] * 100).round(1)})


def side_by_side(table: pd.DataFrame, n_docs: pd.Series, k: int) -> pd.DataFrame:
    """Top k của từng nhãn, đặt cạnh nhau; mỗi nhãn 3 cột: từ, số tin, % trên số tin của nhãn đó."""
    parts = []
    for lab in LABEL_ORDER:
        t = top_table(table, n_docs, lab, k)
        t.columns = [lab, f"{lab} posts", f"{lab} %"]
        parts.append(t)
    out = pd.concat(parts, axis=1)
    out.index = range(1, k + 1)
    out.index.name = "#"
    return out


if __name__ == "__main__":
    from src.data.split import VERSION, load_data

    train = load_data("train")
    texts, labels = keyword_texts(train), train["label"]
    terms = [doc_terms(t) for t in texts]
    n_docs = pd.Series({"all": len(labels)} | labels.value_counts().to_dict())
    uni = df_table([u for u, _ in terms], labels)
    bi = df_table([b for _, b in terms], labels)

    text = [f"# B14: most common keywords by document frequency (train, {VERSION})\n\n",
            f"Fields: {', '.join(TEXT_FIELDS)}. Words from VnCoreNLP segmentation after P0, counted once per post. "
            "Kept: words with letters only, at least 2 characters, not the phone mask `xxx`. "
            f"Stopwords removed for this table only ({len(STOPWORDS)}): {', '.join(sorted(STOPWORDS))}.\n\n",
            f"## Top {TOP_ALL} unigrams, all labels (n = {n_docs['all']})\n\n",
            md_table(top_table(uni, n_docs, "all", TOP_ALL).set_index("term")),
            f"\n## Top {TOP_ALL} bigrams, all labels\n\n",
            md_table(top_table(bi, n_docs, "all", TOP_ALL).set_index("term")),
            f"\n## Top {TOP_LABEL} unigrams per label (posts and % of posts in that label)\n\n",
            md_table(side_by_side(uni, n_docs, TOP_LABEL)),
            f"\n## Top {TOP_LABEL} bigrams per label (posts and % of posts in that label)\n\n",
            md_table(side_by_side(bi, n_docs, TOP_LABEL)),
            "\n## Nhận xét\n\n", NOTES]
    (FIGURES_DIR / "B14_keyword_freq.md").write_text("".join(text), encoding="utf-8")
    print("".join(text))
    print(f"Saved B14_keyword_freq.md to {FIGURES_DIR}")
