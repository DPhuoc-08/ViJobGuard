"""Test salary_deviation.py (B10 c, #22) trên dữ liệu giả, không cần dữ liệu thật."""
import numpy as np
import pandas as pd
import pytest

from src.features.salary_deviation import (MIN_POSTS, chosen_table, count_table, deviation_flags, fit_job_stats,
                                           rate_table, reference, report, wilson_ci)

NAN = np.nan


def small() -> pd.DataFrame:
    """A: lương 8, 10, 12 (trung vị 10); B: 4, 6 (trung vị 5); C chỉ 1 tin; 1 tin trống ngành; 1 tin không lương."""
    return pd.DataFrame({
        "label": ["clean", "clean", "warning", "seeding", "warning", "clean", "warning", "seeding"],
        "job_type": ["A", "A", "A", "B", "B", "C", "", "A"],
        "salary_mid": [8, 10, 12, 4, 6, 30, 25, NAN],
    })


def test_fit_job_stats_uses_posts_with_salary_and_drops_small_or_empty_job_types():
    stats = fit_job_stats(small(), min_posts=2)
    assert stats.table.index.tolist() == ["A", "B"]                      # C (1 tin) và "" bị bỏ
    assert stats.table.loc["A", "median"] == 10 and stats.table.loc["A", "posts"] == 3   # tin NaN không tính
    assert stats.table.loc["B", "median"] == 5
    assert stats.overall["median"] == 10 and stats.overall["posts"] == 7
    with pytest.raises(ValueError):
        fit_job_stats(small().assign(salary_mid=NAN), min_posts=2)


def test_reference_falls_back_to_overall_median_for_small_or_unknown_job_types():
    stats = fit_job_stats(small(), min_posts=2)
    ref = reference(small(), stats)
    assert ref["median"].tolist() == [10, 10, 10, 5, 5, 10, 10, 10]
    assert ref["fallback"].tolist() == [False] * 5 + [True, True, False]


def test_deviation_flags_ratio_and_thresholds():
    stats = fit_job_stats(small(), min_posts=2)
    f = deviation_flags(small(), stats)
    assert f["salary_ratio"].iloc[:7].tolist() == pytest.approx([0.8, 1.0, 1.2, 0.8, 1.2, 3.0, 2.5])
    assert np.isnan(f["salary_ratio"].iloc[7])
    assert f["high"].tolist() == [False] * 5 + [True, True, False]       # > 2 × trung vị; NaN → False
    assert not f["low"].any()
    assert f["high_global"].tolist() == [False] * 5 + [True, True, False]
    # đúng bằng 2 × trung vị thì chưa lệch (ngưỡng là "lớn hơn")
    edge = pd.DataFrame({"label": ["clean"], "job_type": ["A"], "salary_mid": [20.0]})
    assert not deviation_flags(edge, stats)["high"].iloc[0]
    low = pd.DataFrame({"label": ["clean"], "job_type": ["A"], "salary_mid": [4.0]})
    assert deviation_flags(low, stats)["low"].iloc[0]


def test_stats_fit_on_train_are_applied_unchanged_to_another_set():
    stats = fit_job_stats(small(), min_posts=2)
    other = pd.DataFrame({"label": ["clean", "warning"], "job_type": ["B", "Z"], "salary_mid": [11.0, 15.0]})
    f = deviation_flags(other, stats)
    assert f["salary_ratio"].tolist() == pytest.approx([11 / 5, 15 / 10])   # B: trung vị train 5; Z: chung 10
    assert f["high"].tolist() == [True, False]


def test_rate_count_and_chosen_tables():
    df = small()
    f = deviation_flags(df, fit_job_stats(df, min_posts=2))
    with_salary = rate_table(f, df["label"], among_salary=True)
    row = with_salary.iloc[0]                                            # cờ chính
    assert row.to_dict() == {"clean": pytest.approx(33.3), "warning": pytest.approx(33.3), "seeding": 0.0,
                             "all": pytest.approx(28.6)}
    all_posts = rate_table(f, df["label"], among_salary=False).iloc[0]
    assert all_posts["seeding"] == 0.0 and all_posts["all"] == 25.0       # 2 / 8, tin không lương ở mẫu số
    counts = count_table(f, df["label"])
    assert counts.loc["all"].tolist() == [8, 7, 2, 2]
    chosen = chosen_table(f, df["label"])
    assert chosen.loc["clean", "high / with salary"] == "1 / 3" and chosen.loc["all", "%"] == 28.6


def test_wilson_ci():
    lo, hi = wilson_ci(5, 10)
    assert lo == pytest.approx(23.66, abs=0.01) and hi == pytest.approx(76.34, abs=0.01)
    lo, hi = wilson_ci(0, 50)
    assert lo == pytest.approx(0.0, abs=1e-9) and 0 < hi < 10             # k = 0 vẫn có cận trên dương
    assert all(np.isnan(wilson_ci(0, 0)))


def test_report_has_b10_cell_threshold_and_sensitivity():
    rng = np.random.default_rng(0)
    n = MIN_POSTS + 5
    df = pd.DataFrame({
        "label": ["clean"] * n + ["warning"] * n,
        "job_type": ["A"] * n + ["B"] * n,
        "salary_mid": np.r_[rng.uniform(8, 10, n), rng.uniform(8, 10, n - 5), [40, 50, 60, 70, 80]],
    })
    text = report(df, "v2")
    assert "## Cell for the B10 table" in text and "| warning | 5 / 25 | 20.0 |" in text
    assert "the example given in #22, not selected by comparing label rates" in text
    assert 'without "B"' in text and "## Nhận xét" in text
