"""Test descriptive.py (B11 + H7, #72) trên dữ liệu giả, không cần dữ liệu thật."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.data.load import EXPECTED_COLS
from src.data.text import DEFAULT_ORDER
from src.eda.descriptive import (EMPTY, FIELD_KIND, NUMERIC, category_counts, describe, field_summary,
                                 missing_overview, numeric_by_label, numeric_frame, numeric_table,
                                 plot_attribute_dist, read_funnel, report, split_sizes, top_tie_note)

FUNNEL = """| step | train | val | test | total |
|---|---|---|---|---|
| raw (ViReCAX) | 6 | 3 | 4 | 13 |
| removed: exact duplicate within split | 0 | 0 | 0 | 0 |
| removed: train neighbor (cosine >= 0.7) | 0 | -1 | -1 | -2 |
| kept (v2) | 6 | 2 | 3 | 11 |
"""


def make_df() -> pd.DataFrame:
    """6 tin, mọi cột dạng chuỗi như load_data đọc ra."""
    n = 6
    df = pd.DataFrame({c: ["x"] * n for c in EXPECTED_COLS})
    df["label"] = ["clean", "clean", "warning", "warning", "seeding", "seeding"]
    df["vacancy"] = ["2", " 5", "", "7.500.000", "999", "1"]          # "7.500.000": số tiền gõ nhầm ô
    df["min_age"] = ["18", "20", "", "18", "25", "18"]
    df["max_age"] = ["35", "40", "", "", "55", "30"]
    df["min_salary"] = ["8.000.000", "7 triệu", "", "Thỏa thuận", "10", "6.5"]
    df["max_salary"] = ["10.000.000", "9 triệu", "", "", "", "8"]
    df["salary_type"] = ["Theo tháng"] * 5 + [""]
    df["education"] = ["Khác", "Đại học", "", "Trung học", "Khác", "Trung học"]
    df["experience"] = ["< 1 năm", "Không yêu cầu", "> 10 năm", "", "< 1 năm", "1-2 năm"]
    df["job_type"] = ["Bán hàng", "Bán hàng", "Kinh doanh", "", "Kế toán, thu ngân", "Bán hàng"]
    return df


def test_field_kinds_cover_the_19_input_fields_and_26_columns():
    assert set(FIELD_KIND) == set(DEFAULT_ORDER) and len(FIELD_KIND) == 19
    assert len(EXPECTED_COLS) == 26


def test_numeric_frame_coerces_counts_and_parses_salary_with_salary_py():
    num = numeric_frame(make_df())
    assert num["vacancy"].tolist()[:2] == [2.0, 5.0]                     # " 5" ép được
    assert np.isnan(num.loc[2, "vacancy"]) and np.isnan(num.loc[3, "vacancy"])   # trống, số tiền gõ nhầm
    assert num.loc[0, "salary_lo"] == 8 and num.loc[0, "salary_hi"] == 10
    assert num.loc[1, "salary_lo"] == 7 and num.loc[1, "salary_hi"] == 9
    assert np.isnan(num.loc[3, "salary_lo"])                             # "Thỏa thuận" không có số
    assert num.loc[5, "salary_lo"] == 6.5 and num.loc[5, "salary_hi"] == 8


def test_describe_matches_hand_computed_statistics():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    raw = pd.Series(["1", "2", "3", "4", "abc"])
    row = describe(values, raw)
    assert row["values"] == 4 and row["% empty"] == 0.0 and row["% missing"] == 20.0
    assert row["mean"] == 2.5 and row["median"] == 2.5
    assert row["variance"] == pytest.approx(5 / 3)                      # phương sai mẫu, chia n - 1
    assert (row["min"], row["max"]) == (1.0, 4.0)
    assert (row["Q1"], row["Q3"], row["IQR"]) == (1.75, 3.25, 1.5)


def test_numeric_tables_overall_and_by_label():
    df = make_df()
    overall = numeric_table(df)
    assert list(overall.index) == list(NUMERIC)
    assert overall.loc["vacancy", "values"] == "4" and overall.loc["vacancy", "max"] == "999"
    assert overall.loc["vacancy", "% empty"] == "16.7" and overall.loc["vacancy", "% missing"] == "33.3"
    by_label = numeric_by_label(df)
    assert len(by_label) == len(NUMERIC) * 3
    assert by_label.loc["min_age / clean", "mean"] == "19"
    assert by_label.loc["salary_lo / warning", "values"] == "0" and by_label.loc["salary_lo / warning", "mean"] == ""


def test_missing_overview_counts_empty_cells():
    df = make_df()
    table = missing_overview(df)
    n_empty = int((df[list(DEFAULT_ORDER)] == "").to_numpy().sum())
    assert table.loc["19 input fields", "% empty cells"] == round(n_empty / (6 * 19) * 100, 1)
    assert table.loc["6 label columns", "% empty cells"] == 0.0


def test_category_counts_order_empty_last_and_top_k():
    df = make_df()
    edu = category_counts(df["education"], "education")
    assert list(edu.index) == ["Trung học", "Đại học", "Khác", EMPTY]      # thứ tự tự nhiên, trống cuối
    exp = category_counts(df["experience"], "experience")
    assert list(exp.index) == ["Không yêu cầu", "< 1 năm", "1-2 năm", "> 10 năm", EMPTY]
    jobs = category_counts(df["job_type"], k=2)
    assert jobs.to_dict() == {"Bán hàng": 3, "Kinh doanh": 1} and EMPTY not in jobs.index
    assert EMPTY not in category_counts(pd.Series(["a", "b", "a"])).index


def test_equal_counts_are_ordered_by_name_and_tie_at_rank_k_is_noted():
    s = pd.Series(["Quận 7", "Quận 10", "Quận 7", "Quận 10", "Quận 1", "Quận 1", "Quận 1", "Quận 2"])
    # Quận 7 và Quận 10 cùng 2 tin: xếp theo tên ("Quận 10" < "Quận 7" theo Unicode), bất kể thứ tự xuất hiện
    assert category_counts(s, k=2).index.tolist() == ["Quận 1", "Quận 10"]
    assert category_counts(s[::-1], k=2).index.tolist() == ["Quận 1", "Quận 10"]
    note = top_tie_note(s, k=2)
    assert '"Quận 10", "Quận 7" each have 2 posts' in note and 'so "Quận 10" is shown' in note
    assert top_tie_note(s, k=3) is None                       # hạng 3 (2 tin) khác hạng 4 (1 tin)


def test_job_type_is_multi_select_in_summary_and_notes(tmp_path):
    df = make_df()
    df["job_type"] = ["Bán hàng", "Bán hàng; Thợ in", "Thợ in", "", "Bán hàng", "Y dược"]
    assert field_summary(df).loc["job_type", "kind"] == "multi-select, 3 groups (B13)"
    path = tmp_path / "B2.md"
    path.write_text(FUNNEL, encoding="utf-8")
    text = report(df, "v2", read_funnel(path))
    assert '1 posts join several of the 3 job groups' in text
    assert '"Bán hàng" has 2 posts as a string but 3 once the strings are split' in text


def test_read_funnel_and_split_sizes(tmp_path):
    path = tmp_path / "B2.md"
    path.write_text(FUNNEL, encoding="utf-8")
    funnel = read_funnel(path)
    assert funnel.loc["kept (v2)", "val"] == 2
    sizes = split_sizes(funnel)
    assert sizes.loc["train"].tolist() == [6, 6] and sizes.loc["total", "kept (v2)"] == 11


def test_report_checks_train_size_and_has_sections(tmp_path):
    path = tmp_path / "B2.md"
    path.write_text(FUNNEL, encoding="utf-8")
    df = make_df()
    text = report(df, "v2", read_funnel(path))
    for part in ("## Overview", "## Numeric variables", "By label:", "## Categorical attributes", "## Nhận xét",
                 "| vacancy / clean |", "| education | (trống) | 1 | 16.7 |"):
        assert part in text
    with pytest.raises(ValueError, match="train posts"):
        report(df.iloc[:5], "v2", read_funnel(path))


def test_plot_has_12_panels_and_log_salary_axes():
    fig = plot_attribute_dist(make_df(), k=2)
    axes = fig.axes
    assert len(axes) == 12
    assert axes[3].get_xscale() == "log" and axes[4].get_xscale() == "log"
    assert axes[0].get_xscale() == "linear"
    assert "> 30" in [t.get_text() for t in axes[0].get_xticklabels()]     # cột gộp vacancy > 30
    assert len(axes[10].patches) == 2                                       # top-k job_type
    plt.close(fig)
