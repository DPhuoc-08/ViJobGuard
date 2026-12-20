import numpy as np
import pandas as pd
import pytest

from src.data.clean import normalize_p0
from src.data.load import LABELS
from src.data.text import build_text
from src.eda.ngrams import (
    count_ngrams,
    existing_notes,
    field_edge_words,
    label_log_odds,
    log_odds_dirichlet,
    marker_ngrams,
    ngram_marker,
    to_markdown,
    top_ngrams,
)

CUE = {"clean": "bảo hiểm xã hội", "warning": "inbox zalo", "seeding": "thu nhập khủng"}


def fake_train(n=300, seed=0):
    """Tin giả dựng bằng build_text() + P0 như dữ liệu thật. WARNING hay trống tên công ty."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = LABELS[i % 3]
        words = " ".join(rng.choice(["tuyển", "nhân viên", "bán hàng", "kho", "quận", "ca"], 6))
        body = f"{words} {CUE[label]}" if rng.random() < 0.7 else words
        company = "" if label == "warning" and rng.random() < 0.8 else "công ty abc"
        row = {"title": f"tuyển {words}", "body": body, "company_name": company, "location": "hcm"}
        rows.append({"label": label, "text": normalize_p0(build_text(row))})
    return pd.DataFrame(rows)


def test_log_odds_matches_formula_and_is_antisymmetric():
    y_i, y_j, alpha = np.array([10, 0, 5]), np.array([2, 8, 5]), np.array([3.0, 2.0, 2.5])
    delta, z = log_odds_dirichlet(y_i, y_j, alpha)
    n_i, n_j, a0 = 15, 15, 7.5
    expected = np.log((10 + 3) / (n_i + a0 - 10 - 3)) - np.log((2 + 3) / (n_j + a0 - 2 - 3))
    assert delta[0] == pytest.approx(expected)
    assert z[0] == pytest.approx(expected / np.sqrt(1 / 13 + 1 / 5))
    assert delta[0] > 0 > delta[1] and delta[2] == pytest.approx(0)
    back_delta, back_z = log_odds_dirichlet(y_j, y_i, alpha)
    np.testing.assert_allclose(back_delta, -delta)
    np.testing.assert_allclose(back_z, -z)
    with pytest.raises(ValueError, match="alpha"):
        log_odds_dirichlet(y_i, y_j, np.array([1.0, 0.0, 1.0]))


def test_min_df_counts_posts_not_occurrences():
    texts = ["hiếm hiếm hiếm hiếm"] + ["phổ biến"] * 20
    vocab, X = count_ngrams(texts, min_df=20)
    assert "hiếm" not in vocab and "phổ biến" in vocab
    assert X.shape == (21, len(vocab))


def test_marker_ngrams_cover_field_names_and_empty():
    m = marker_ngrams()
    assert m["trống"] == "empty" and m["đề trống"] == "empty"
    assert m["ngành nghề"] == "field" and m["lương"] == "field" and m["tối thiểu"] == "field"
    assert "khủng" not in m


def test_bigrams_across_field_name_and_value_are_flagged():
    skeleton, edges = marker_ngrams(), field_edge_words()
    mark = lambda g: ngram_marker(g, skeleton, edges)  # noqa: E731
    # các n-gram reviewer tìm thấy ở top clean mà bản cũ bỏ sót
    for gram in ("ty xxx", "xxx địa", "000 giới", "000 lương", "thiểu 3"):
        assert mark(gram) == "field", gram
    assert mark("trống") == "empty" and mark("ngành nghề") == "field"
    assert mark("thu nhập") == "" and mark("khủng") == "" and mark("bhxh") == ""
    assert mark("lương tháng") == "field"                                   # dương tính giả đã ghi trong chú thích

    # trên văn bản thật dựng bằng build_text: "công ty: <xxx> | địa điểm: ..."
    row = {"company_name": "<XXX>", "location": "hcm", "body": "thu nhập khủng"}
    train = pd.DataFrame({"label": [lab for lab in LABELS for _ in range(10)],
                          "text": [normalize_p0(build_text(row))] * 30})
    table = label_log_odds(train, min_df=5)
    flagged = set(table.loc[table["marker"] == "field", "ngram"])
    assert {"ty xxx", "xxx địa"} <= flagged
    assert "thu nhập" not in flagged and "nhập khủng" not in flagged


def test_label_cues_rank_first_and_counts_are_right():
    train = fake_train()
    table = label_log_odds(train)
    assert set(table["label"]) == set(LABELS)
    top = top_ngrams(table, k=5)
    assert len(top) == 15 and top["rank"].tolist() == [1, 2, 3, 4, 5] * 3
    for label, cue in CUE.items():
        mine = top[top["label"] == label]
        assert (mine["ngram"].isin(cue.split()) & (mine["z"] > 3)).any(), (label, mine["ngram"].tolist())
        assert mine["z"].is_monotonic_decreasing
    # WARNING trống tên công ty (80%) thường hơn có cụm "inbox zalo" (70%): n-gram "(trống)" đứng đầu,
    # được đánh dấu chứ không bị lọc — đúng hiện tượng "đường tắt" mà #18 yêu cầu ghi lại
    assert top[top["label"] == "warning"].iloc[0]["marker"] == "empty"
    row = table[(table["label"] == "seeding") & (table["ngram"] == "khủng")].iloc[0]
    has = train["text"].str.contains("khủng")
    assert row["docs"] == (has & (train["label"] == "seeding")).sum()
    assert row["docs_all"] == has.sum()
    assert row["docs_share"] == pytest.approx(row["docs"] / (train["label"] == "seeding").sum())
    # WARNING hay trống tên công ty → n-gram "(trống)" nổi lên và được đánh dấu, không bị lọc
    warn = table[(table["label"] == "warning") & (table["marker"] == "empty")]
    assert not warn.empty and warn["z"].max() > 3


def test_alpha0_changes_strength_not_direction():
    train = fake_train()
    weak = label_log_odds(train, alpha0=100).set_index(["label", "ngram"])["z"]
    strong = label_log_odds(train).set_index(["label", "ngram"])["z"]
    key = ("seeding", "khủng")
    assert weak[key] > 0 and strong[key] > 0 and weak[key] != pytest.approx(strong[key])


def test_rejects_bad_input():
    train = fake_train(60)
    with pytest.raises(ValueError, match="unknown labels"):
        label_log_odds(train.assign(label="CLEAN"))
    with pytest.raises(ValueError, match="no n-gram"):
        label_log_odds(train, min_df=1000)


def test_markdown_has_one_table_per_label_and_marker_summary():
    train = fake_train()
    top = top_ngrams(label_log_odds(train), k=15)
    md = to_markdown(top, train["label"].value_counts(), "alpha0 = total")
    for label in LABELS:
        assert f"\n## {label}\n" in md
    assert md.count("| 15 |") == 3
    assert "Field-name / (trống) n-grams in the top lists" in md and "## Nhận xét" in md


def test_existing_notes_preserved_in_markdown(tmp_path):
    p = tmp_path / "B5_ngrams.md"
    p.write_text("# B5\n\n## Nhận xét\n\nNhận xét viết tay có dấu.\n", encoding="utf-8")
    train = fake_train()
    top = top_ngrams(label_log_odds(train), k=5)
    md = to_markdown(top, train["label"].value_counts(), "alpha0 = total", notes=existing_notes(p))
    assert "Nhận xét viết tay có dấu." in md and "_(2–3 câu" not in md
