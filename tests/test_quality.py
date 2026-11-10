"""Test quality.py (B13, #73) trên dữ liệu giả, không cần dữ liệu thật."""
import numpy as np
import pandas as pd
import pytest

from src.eda.quality import (AGE_RANGE, VACANCY_PLACEHOLDER, iqr_fences, iqr_outliers, job_group_table, job_groups,
                             location_key, location_variant, no_province, numeric_values, prepare, report,
                             run_checks, salary_format, salary_inverted, salary_zero)


def make_df() -> pd.DataFrame:
    """8 tin, mọi cột dạng chuỗi như load_data đọc ra."""
    return pd.DataFrame({
        "recruitment_id": [f"id{i}" for i in range(8)],
        "label": ["clean", "clean", "clean", "warning", "warning", "warning", "seeding", "seeding"],
        "vacancy": ["2", "3", "", "999", "7.500.000", "4", "5", "1"],
        "min_age": ["18", "20", "16", "30", "", "25", "18", "40"],
        "max_age": ["35", "70", "40", "30", "", "20", "45", ""],
        "min_salary": ["7.000.000", "7.000.000", "28", "", "250", "25", "0", "8.000.000"],
        "max_salary": ["9.000.000", "5.500.000", "7.000.000", "", "450", "", "8.000.000", "10.000.000"],
        "salary_type": ["Theo tháng", "Theo tháng", "Theo tháng", "", "Theo tháng", "Theo giờ", "Theo tháng",
                        "Theo giờ"],
        "job_type": ["Bán hàng", "Bán hàng; Thợ in", "Kinh doanh", "Thợ in; Thợ in; Bán hàng", "", "Bán hàng",
                     "Kinh doanh", "Y dược"],
        "location": ["Quận 1, TP.HCM", "quận 1, TP.HCM", "Quận 1, TP.HCM", "Quận <XXX>", "Thành phố Dĩ An, Bình Dương",
                     "TP. Dĩ An, Bình Dương", "Quận 9, TP.HCM", "Huyện X, <XXX>"],
    })


def test_iqr_fences_and_outlier_rates_by_label():
    assert iqr_fences(pd.Series([1.0, 2.0, 3.0, 4.0, 100.0, np.nan])) == (2.0, 4.0, -1.0, 7.0)
    num = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0, np.nan]})
    labels = pd.Series(["clean", "clean", "warning", "warning", "warning", "seeding"])
    table, flags = iqr_outliers(num, labels)
    assert flags["x"].tolist() == [False, False, False, False, True, False]
    assert table.loc["x", "above"] == "1" and table.loc["x", "% of values"] == "20"
    assert table.loc["x", "% warning"] == "33.3" and table.loc["x", "% clean"] == "0"
    assert table.loc["x", "% seeding"] == ""                     # nhãn không có giá trị nào


def test_numeric_values_coerce_and_use_salary_py():
    num = numeric_values(prepare(make_df()))
    assert num.loc[0, "vacancy"] == 2 and np.isnan(num.loc[4, "vacancy"])       # "7.500.000" không ép được
    assert num.loc[0, "salary_lo"] == 7 and num.loc[0, "salary_hi"] == 9


def test_salary_inverted_reads_each_field_before_the_swap():
    flag = salary_inverted(make_df())
    # id1: 7.000.000 > 5.500.000; id2: "28" theo tháng = 28 triệu > 7 triệu; id0 đúng thứ tự; tin trống không ngược
    assert flag.tolist() == [False, True, True, False, False, False, False, False]


def test_salary_zero_and_format():
    assert salary_zero(make_df()).tolist() == [False] * 6 + [True, False]
    assert [salary_format(x) for x in ["", "7.000.000", "25", "7,5", "250", "2500", "8 triệu"]] == [
        "empty", "grouped VND (7.000.000)", "bare < 100", "bare < 100", "bare 100-999", "bare >= 1000",
        "text or unit"]


def test_job_groups_split_and_count_each_group_once_per_post():
    df = make_df()
    assert job_groups(df).iloc[3] == ["Thợ in", "Thợ in", "Bán hàng"] and job_groups(df).iloc[4] == []
    table = job_group_table(df)
    assert table.loc["Bán hàng", "posts"] == 4 and table.loc["Thợ in", "posts"] == 2
    assert len(table) == 4


def test_location_spelling_and_province():
    assert location_key("Thành Phố  Dĩ An, Bình Dương") == location_key("TP. Dĩ An, Bình Dương")
    df = make_df()
    variant = location_variant(df)
    assert variant.iloc[1] and not variant.iloc[0] and not variant.iloc[2]     # "quận 1" là cách viết ít hơn
    assert variant.iloc[4] != variant.iloc[5]                                    # đúng một trong hai bị đánh dấu
    assert no_province(df).tolist() == [False, False, False, True, False, False, False, True]


def test_run_checks_counts():
    df = prepare(make_df())
    table, flags = run_checks(df)
    posts = table["posts"]
    assert posts["vacancy is not a number"] == 1
    assert posts[f"vacancy = {VACANCY_PLACEHOLDER} (placeholder)"] == 1
    assert posts[f"age outside [{AGE_RANGE[0]}, {AGE_RANGE[1]}]"] == 1          # max_age 70
    assert posts["min_age 15-17 (minor worker)"] == 1
    assert posts["min_age > max_age"] == 1 and posts["min_age = max_age"] == 1
    assert posts["salary min > max after normalization"] == 2
    assert posts["salary unreadable: bare 100-999 per month (unit unknown)"] == 1
    assert posts["job_type: several groups joined by ';'"] == 2
    assert posts["job_type: same group listed twice"] == 1
    assert posts["location: old district name (Quận 2 / Quận 9 without TP. Thủ Đức)"] == 1
    assert posts["salary_type hour/day but amount is a monthly salary"] == 1   # id7: 8–10 triệu "Theo giờ"
    assert table.loc["vacancy = 999 (placeholder)", "clean / warning / seeding"] == "0 / 1 / 0"
    assert set(flags) == set(table.index)


def test_report_has_sections_ids_and_does_not_change_the_data():
    df = make_df()
    before = df.copy()
    text = report(df, "v2")
    for part in ("## B13 table", "## 1. Outliers", "## 2. Invalid values", "## 3. Inconsistent values",
                 "## Posts to report to the data owner", "- vacancy = 999 (placeholder) (1): id3", "## Nhận xét"):
        assert part in text
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("bad", ["min_salary", "location"])
def test_missing_column_fails_loudly(bad):
    with pytest.raises(KeyError):
        report(make_df().drop(columns=bad), "v2")
