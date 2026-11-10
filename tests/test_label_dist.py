"""Test label_dist.py trên vài dòng tự tạo, không cần dữ liệu thật."""
import pandas as pd
import pytest

from src.eda.label_dist import ASPECT_ORDER, aspect_table, imbalance_ratio, label_table


def make(labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"label": labels})


def test_label_table_keeps_label_order_and_fills_missing_label():
    counts = label_table({"train": make(["seeding", "clean", "clean", "warning"]), "val": make(["clean"])})
    assert list(counts.columns) == ["clean", "warning", "seeding"]
    assert counts.loc["train"].tolist() == [2, 1, 1]
    assert counts.loc["val"].tolist() == [1, 0, 0]


def test_imbalance_ratio_is_largest_over_smallest_class():
    counts = pd.DataFrame({"clean": [3654], "warning": [2767], "seeding": [2016]}, index=["train"])
    assert imbalance_ratio(counts)["train"] == pytest.approx(1.8125, abs=1e-4)


def test_aspect_table_fills_values_that_never_appear_with_zero():
    df = pd.DataFrame({
        "title_aspect": ["positive", "positive", "negative", "neutral"],
        "desc_aspect": ["positive", "negative", "negative", "negative"],          # không có neutral, not_mentioned
        "company_aspect": ["not_mentioned", "positive", "positive", "negative"],
        "other_aspect": ["positive"] * 4,
    })
    t = aspect_table(df)
    assert list(t.columns) == list(ASPECT_ORDER)
    assert not t.isna().any().any()
    assert t.sum(axis=1).tolist() == pytest.approx([100.0] * 4)
    assert t.loc["desc_aspect"].tolist() == [75.0, 0.0, 25.0, 0.0]
