import pandas as pd
import pytest

from src.data.review import band_table, repeat_agreement, wilson


def test_wilson_matches_known_values():
    lo, hi = wilson(10, 10)
    assert lo == pytest.approx(0.722, abs=1e-3) and hi == 1.0
    lo, hi = wilson(0, 4)
    assert lo == 0.0 and hi == pytest.approx(0.490, abs=1e-3)


def make_reviews():
    return pd.DataFrame({
        "id_a": ["1", "2", "3", "4", "5", "1"],
        "id_b": ["9", "8", "7", "6", "5b", "9"],
        "sim": [0.92, 0.85, 0.75, 0.65, 0.55, 0.92],
        "same": [1, 1, 1, 0, 0, 1],
        "round": ["round1", "round1", "blind", "blind", "blind", "blind"],
        "repeat": [0, 0, 0, 0, 0, 1],
    })


def test_band_table_counts_each_pair_once_and_pools_above_07():
    t = band_table(make_reviews())
    assert t.loc[">= 0.70 (pooled)", "same_post"] == "3/3"
    assert t.loc["[0.60, 0.70)", "same_post"] == "0/1"


def test_repeat_agreement_ignores_pair_order():
    df = make_reviews()
    df.loc[5, ["id_a", "id_b"]] = ["9", "1"]
    assert repeat_agreement(df) == (1, 1)
