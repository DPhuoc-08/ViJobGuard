"""Bảng tần suất dấu hiệu của lớp giải thích (src/eda/explain_rates.py), trên văn bản tự đặt."""
from app.explain import load_advice
from src.eda.explain_rates import signal_flags, table

TEXTS = ["Công ty ABC tuyển kế toán, lương 8 triệu", "Công ty ABC tuyển gấp, lương 8 triệu, đóng phí hồ sơ 200k"]


def test_flags_have_one_column_per_signal_plus_summary():
    flags = signal_flags(TEXTS)
    assert list(flags) == [*load_advice(), "any", "n"]
    assert flags["any"].tolist() == [False, True]
    assert flags.loc[1, ["fee_request", "urgency"]].all() and flags.loc[1, "n"] == 2


def test_table_counts_by_label():
    t = table(signal_flags(TEXTS), ["clean", "warning"])
    assert "(0/1)" in t.loc["`urgency`", "clean"] and "(1/1)" in t.loc["`urgency`", "warning"]
    assert "(1/2)" in t.loc["at least one signal", "all"]
