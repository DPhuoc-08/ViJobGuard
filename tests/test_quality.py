"""Test quality.py (B13, #73) trên dữ liệu giả, không cần dữ liệu thật."""
import numpy as np
import pandas as pd
import pytest

from src.eda.quality import (AGE_RANGE, VACANCY_PLACEHOLDER, flagged_ids, iqr_fences, iqr_one_per_cluster,
                             iqr_outliers, job_group_table, job_groups, location_key, location_variant, no_province,
                             numeric_values, prepare, report, run_checks, salary_format, salary_inverted, salary_zero,
                             write_flagged_ids)

IDS = [f"id{i}" for i in range(8)]


def make_df() -> pd.DataFrame:
    """8 tin, mọi cột dạng chuỗi như load_data đọc ra (trừ cluster_id là số nguyên). id3 và id7 cùng một cụm."""
    return pd.DataFrame({
        "recruitment_id": IDS,
        "label": ["clean", "clean", "clean", "warning", "warning", "warning", "seeding", "seeding"],
        "cluster_id": [0, 1, 2, 3, 4, 5, 6, 3],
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


def test_iqr_one_per_cluster_keeps_the_first_post_of_each_cluster():
    df = pd.DataFrame({"label": ["warning"] * 4 + ["clean"] * 2, "cluster_id": [7, 7, 7, 8, 9, 10]})
    num = pd.DataFrame({"x": [999.0, 999.0, 999.0, 2.0, 3.0, 4.0]})
    flags = pd.DataFrame({"x": [True, True, True, False, False, False]})
    table = iqr_one_per_cluster(num, flags, df)
    assert table.loc["x", "% warning"] == "50"                   # cụm 7 chỉ còn 1 tin: 1/2, không phải 3/4
    assert table.loc["x", "% clean"] == "0"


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


def test_location_spelling_skips_masked_strings_and_breaks_ties_by_name():
    assert location_key("Thành Phố  Dĩ An, Bình Dương") == location_key("TP. Dĩ An, Bình Dương")
    df = make_df()
    # id1 "quận 1" là cách viết ít hơn; id4/id5 bằng nhau (1-1), theo tên "TP. Dĩ An" < "Thành phố Dĩ An" nên id4
    # bị đánh dấu; id3, id7 có <XXX> nên không xét
    assert location_variant(df).tolist() == [False, True, False, False, True, False, False, False]
    assert location_variant(df.iloc[::-1]).sort_index().tolist() == location_variant(df).tolist()
    masked = pd.DataFrame({"location": ["TP. <XXX>", "Thành phố <XXX>", "Thành phố <XXX>"]})
    assert not location_variant(masked).any()                    # tên đã che: không biết có cùng nơi không
    assert no_province(df).tolist() == [False, False, False, True, False, False, False, True]


def test_run_checks_counts_and_clusters():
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
    assert posts["location: other spelling of the same place (unmasked strings only)"] == 2
    assert posts["location: old district name (Quận 2 / Quận 9 without TP. Thủ Đức)"] == 1
    assert posts["salary_type hour/day but amount is a monthly salary"] == 1   # id7: 8–10 triệu "Theo giờ"
    # id3 và id7 không rõ tỉnh nhưng cùng một cụm
    assert posts["location: province unknown (masked or missing)"] == 2
    assert table.loc["location: province unknown (masked or missing)", "clusters"] == 1
    assert table.loc["vacancy = 999 (placeholder)", "clean / warning / seeding"] == "0 / 1 / 0"
    # id2: "28" ở min_salary theo tháng -> sau khi đổi chỗ thành lương cao 28 triệu
    assert "In 1 of 2 posts a bare number (28-28)" in table.loc["salary min > max after normalization",
                                                                "handling / plan"]
    assert set(flags) == set(table.index)


def test_flagged_ids_go_to_csv_not_to_the_report(tmp_path):
    df = make_df()
    before = df.copy()
    text = report(df, "v2")
    for part in ("## B13 table", "## 1. Outliers", "## 2. Invalid values", "## 3. Inconsistent values",
                 "## Flagged posts kept as is", "- vacancy = 999 (placeholder): 1", "## Nhận xét"):
        assert part in text
    assert not any(rid in text for rid in IDS)                    # file .md chỉ có số đếm, không có mã tin
    pd.testing.assert_frame_equal(df, before)                     # không sửa dữ liệu đầu vào
    ids = flagged_ids(prepare(df))
    assert list(ids.columns) == ["check", "recruitment_id"]
    assert set(ids["recruitment_id"]) == {"id1", "id2", "id3", "id4", "id5", "id6"}
    assert ("vacancy = 999 (placeholder)", "id3") in set(map(tuple, ids.to_numpy()))
    path = write_flagged_ids(prepare(df), tmp_path / "interim" / "b13_flagged_ids.csv")
    pd.testing.assert_frame_equal(pd.read_csv(path, dtype=str), ids.astype(str))


@pytest.mark.parametrize("bad", ["min_salary", "location", "cluster_id"])
def test_missing_column_fails_loudly(bad):
    with pytest.raises(KeyError):
        report(make_df().drop(columns=bad), "v2")
