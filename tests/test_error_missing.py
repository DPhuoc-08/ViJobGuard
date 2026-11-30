import numpy as np
import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER
from src.eval.error_missing import count_empty, render, table


def _df(empties, labels):
    rows = []
    for k, lab in zip(empties, labels):
        r = {f: "x" for f in DEFAULT_ORDER}
        for f in DEFAULT_ORDER[:k]:
            r[f] = ""
        rows.append({**r, "label": lab})
    return pd.DataFrame(rows)


def test_count_empty_blank_and_nan():
    df = _df([0, 2], ["clean", "clean"])
    df.loc[0, DEFAULT_ORDER[5]] = np.nan
    df.loc[0, DEFAULT_ORDER[6]] = "   "
    assert count_empty(df).tolist() == [2, 2]


def test_count_empty_missing_column_raises():
    with pytest.raises(ValueError):
        count_empty(_df([0], ["clean"]).drop(columns=[DEFAULT_ORDER[0]]))


def test_table_buckets_and_rate():
    df = _df([0, 1, 3, 7, 7], ["warning"] * 5)
    pred = np.array(["clean", "warning", "clean", "warning", "clean"], dtype=object)
    rows = {r["bucket"]: r for r in table(df, count_empty(df), pred, "warning")}
    assert [rows[b]["n"] for b in ("0", "1-2", "3-5", "6+")] == [1, 1, 1, 2]
    assert [rows[b]["to_clean"] for b in ("0", "1-2", "3-5", "6+")] == [1, 0, 1, 1]
    assert rows["6+"]["rate"] == 0.5


def test_render_contains_tables():
    df = _df([0, 8], ["warning", "clean"])
    text = render(df, count_empty(df), np.array(["clean", "clean"], dtype=object))
    assert "## Nhãn gốc WARNING" in text and "WARNING bị đoán CLEAN" in text and "Ma trận nhầm lẫn OOF" in text


def test_group_row_rates():
    from src.eval.error_missing import group_row

    df = _df([0] * 6, ["warning", "warning", "seeding", "seeding", "clean", "warning"])
    df["cluster_id"] = [1, 2, 3, 4, 5, 6]
    pred = np.array(["clean", "warning", "clean", "seeding", "clean", "warning"], dtype=object)
    group = np.array([True, True, False, False, False, False])
    r = group_row(df, pred, group)
    assert (r["n_a"], r["n_b"]) == (2, 3)
    assert r["rate_a"] == 0.5 and abs(r["rate_b"] - 1 / 3) < 1e-9
