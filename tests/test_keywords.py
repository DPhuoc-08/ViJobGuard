"""Test keywords.py trên văn bản tự soạn đã tách từ, không cần Java hay dữ liệu thật."""
import pandas as pd

from src.data.text import DEFAULT_ORDER
from src.eda.keywords import df_table, doc_terms, is_keyword, side_by_side, top_table


def post(**fields: str) -> str:
    """Một tin đã tách từ: 19 trường ngăn bởi </s>, trường không truyền vào thì rỗng."""
    return " </s> ".join(fields.get(f, "") for f in DEFAULT_ORDER)


def test_is_keyword_drops_stopwords_numbers_punctuation_and_phone_mask():
    assert is_keyword("nhân_viên")
    assert is_keyword("lương")
    for w in ("và", "của", "8.000.000", "18", ",", "h", "09xxxxxx08"):
        assert not is_keyword(w)


def test_doc_terms_counts_free_text_fields_only_and_bigrams_stay_inside_a_field():
    text = post(title="tuyển nhân_viên", body="lương và thưởng cao", gender="nam")
    unigrams, bigrams = doc_terms(text)
    assert unigrams == {"tuyển", "nhân_viên", "lương", "thưởng", "cao"}   # "nam" thuộc trường gender
    assert bigrams == {"tuyển nhân_viên", "thưởng cao"}                    # "và" chặn bigram lương–thưởng
    assert "nhân_viên lương" not in bigrams                                # không nối qua hai trường


def test_df_table_counts_each_post_once():
    terms = [{"lương", "tuyển"}, {"lương"}, {"lương"}]
    table = df_table(terms, pd.Series(["clean", "seeding", "seeding"]))
    assert table.loc["lương"].tolist() == [3, 1, 0, 2]   # all, clean, warning, seeding
    assert table.loc["tuyển"].tolist() == [1, 1, 0, 0]


def test_top_tables_give_share_of_posts_in_each_group():
    table = df_table([{"lương", "tuyển"}, {"lương"}, {"thưởng"}, {"lương"}],
                     pd.Series(["clean", "clean", "warning", "seeding"]))
    n_docs = pd.Series({"all": 4, "clean": 2, "warning": 1, "seeding": 1})
    top = top_table(table, n_docs, "all", 2)
    assert top["term"].tolist() == ["lương", "tuyển"]
    assert top["%"].tolist() == [75.0, 25.0]
    side = side_by_side(table, n_docs, 1)
    assert list(side.columns) == ["clean", "clean posts", "clean %", "warning", "warning posts", "warning %",
                                  "seeding", "seeding posts", "seeding %"]
    assert side.loc[1].tolist() == ["lương", 2, 100.0, "thưởng", 1, 100.0, "lương", 1, 100.0]


def test_side_by_side_counts_match_label_columns_of_df_table():
    labels = pd.Series(["clean", "clean", "clean", "warning", "seeding"])
    table = df_table([{"lương"}, {"lương", "tuyển"}, {"tuyển"}, {"tuyển"}, {"lương"}], labels)
    n_docs = pd.Series({"all": 5, "clean": 3, "warning": 1, "seeding": 1})
    side = side_by_side(table, n_docs, 2)
    for lab in ("clean", "warning", "seeding"):
        for _, row in side.iterrows():
            assert row[f"{lab} posts"] == table.loc[row[lab], lab]
            assert row[f"{lab} %"] == round(table.loc[row[lab], lab] / n_docs[lab] * 100, 1)
