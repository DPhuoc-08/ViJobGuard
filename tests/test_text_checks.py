"""Test hai phép kiểm của mục 3.2 (dữ liệu tự tạo, không đọc ViReCAX)."""
import pandas as pd

from src.eda.text_checks import compare_tops, one_per_cluster, phrase_by_length


def test_one_per_cluster_keeps_first_post():
    df = pd.DataFrame({"cluster_id": [7, 7, 3, 7], "x": [1, 2, 3, 4]})
    assert one_per_cluster(df)["x"].tolist() == [1, 3]


def test_compare_tops_lists_changes_in_rank_order():
    cols = ["label", "ngram", "marker"]
    full = pd.DataFrame([("warning", "lơ xe", ""), ("warning", "ty trống", "empty"), ("clean", "a", ""),
                         ("seeding", "b", "")], columns=cols)
    dedup = pd.DataFrame([("warning", "ty trống", "empty"), ("warning", "thuế", ""), ("clean", "a", ""),
                          ("seeding", "b", "")], columns=cols)
    row = compare_tops(full, dedup).loc["warning"]
    assert row["kept"] == 1
    assert row["left the top list"] == "lơ xe" and row["entered the top list"] == "thuế"
    assert row["(trống) n-grams in the new list"] == 1


def test_phrase_by_length_splits_by_quartile_and_label():
    labels = ["clean", "warning", "seeding"] * 4
    # bốn nhóm độ dài rõ rệt, mỗi nhóm đủ ba nhãn; chỉ tin seeding có cụm từ
    texts = [("tuyển gấp" if lab == "seeding" else "nhân viên") + " từ" * (10 * (i // 3))
             for i, lab in enumerate(labels)]
    out = phrase_by_length(pd.Series(texts), pd.Series(labels), phrases=("tuyển gấp",))
    assert len(out) == 4
    assert set(out["seeding"]) == {"100.0"} and set(out["clean"]) == {"0.0"}
