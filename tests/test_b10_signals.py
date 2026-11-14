"""B10 table assembly on self-created posts; the frozen splits are never opened."""
import numpy as np
import pandas as pd
import pytest

from src.eda.b10_signals import PENDING, PENDING_TEXT, ROWS, SIGNALS, rate_cell, signal_flags, signal_table
from src.features.obfuscation import fit_vocabulary
from src.features.salary_deviation import fit_job_stats


def test_rate_cell_reports_percent_wilson_interval_and_counts():
    cell = rate_cell(pd.Series([True, False, False, False]))
    assert cell.startswith("25,0 [") and cell.endswith("(1/4)")
    assert rate_cell(pd.Series([], dtype=bool)) == "–"


def test_signal_table_uses_each_signal_own_denominator_and_keeps_pending_rows():
    labels = pd.Series(["clean", "clean", "warning", "warning", "seeding", "seeding"])
    flags = pd.DataFrame({"a_any": [True, False, True, True, False, False],
                          "a_except_styled": [False, False, True, False, False, False],
                          "b_pressure": [False, False, True, False, True, True],
                          "c_salary_high": [False, False, True, False, True, False],
                          "has_salary": [True, True, True, False, True, False]})
    table = signal_table(flags, labels)
    assert list(table.columns) == ["clean", "warning", "seeding", "all"]
    assert table.loc[SIGNALS["a_any"], "warning"].startswith("100,0")
    # (b) dùng mọi tin làm mẫu số
    assert table.loc[SIGNALS["b_pressure"], "seeding"].endswith("(2/2)")
    assert table.loc[SIGNALS["b_pressure"], "all"].endswith("(3/6)")
    # (c) chỉ tính trên tin có lương: warning có 1 tin có lương và tin đó lệch
    assert table.loc[SIGNALS["c_salary_high"], "warning"].endswith("(1/1)")
    assert table.loc[SIGNALS["c_salary_high"], "all"].endswith("(2/4)")
    for row in PENDING.values():
        assert set(table.loc[row]) == {PENDING_TEXT}
    # thứ tự dòng theo (a), (b), (c), (d)
    assert [r[:3] for r in table.index] == ["(a)", "(a)", "(b)", "(c)", "(d)"]


def test_unknown_signal_column_is_rejected():
    with pytest.raises(KeyError):
        signal_table(pd.DataFrame({"x": [True]}), pd.Series(["clean"]))


def test_signal_flags_combine_obfuscation_and_salary_deviation():
    train = pd.DataFrame({
        "text_base": ["Liên hệ z.a.l.o", "𝐓𝐔𝐘𝐄̂̉𝐍 gấp", "bình thường, đi làm ngay", "bình thường"],
        "job_type": ["A", "A", "A", "A"],
        "salary_mid": [10.0, 10.0, 30.0, np.nan],
        "label": ["warning", "clean", "seeding", "clean"],
    })
    vocab = fit_vocabulary(["liên hệ zalo"] * 30)
    flags = signal_flags(train, vocab, fit_job_stats(train, min_posts=2))
    assert set(flags.columns) == {*ROWS_FLAGS(), "has_salary"}
    assert flags["a_any"].tolist() == [True, True, False, False]
    assert flags["a_except_styled"].tolist() == [True, False, False, False]
    # "gấp" và "đi làm ngay" thuộc nhóm urgency của risk.py v1
    assert flags["b_pressure"].tolist() == [False, True, True, False]
    assert flags["c_salary_high"].tolist() == [False, False, True, False]     # 30 > 2 × trung vị 10
    assert flags["c_salary_high_all"].tolist() == flags["c_salary_high"].tolist()
    assert flags["has_salary"].tolist() == [True, True, True, False]


def ROWS_FLAGS():
    return [row for row in ROWS if row in SIGNALS]
