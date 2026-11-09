import pandas as pd
import pytest

from src.data.review import (band_table, loose_hash_stats, neighbor_agreement, parse_f1_table, precision_at,
                             repeat_agreement, wilson)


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


def test_parse_f1_table_reads_only_the_threshold_section():
    md = ("## 1. Before\n| Before | 1,205 | 0.1 [0.0, 0.2] |\n## 2. Kept\n| Threshold | n_val | Macro F1 |\n|---|---|---|\n"
          "| none (original val) | 1,205 | 0.6574 [0.6291, 0.6839] | 0.7 |\n"
          "| >= 0.7 (frozen, = after) | 1,000 | 0.6548 [0.6246, 0.6846] | 0.7 |\n## 3. Removed\n| >= 0.9 | 5 | 0.9 [0.8, 1.0] |\n")
    assert parse_f1_table(md) == {"none": (1205, "0.6574 [0.6291, 0.6839]"),
                                  ">= 0.7": (1000, "0.6548 [0.6246, 0.6846]")}


def test_precision_at_skips_repeats_and_reports_unsampled():
    df = make_reviews()
    assert precision_at(df, 0.7).startswith("3/3")
    assert precision_at(df, 0.95) == "not sampled"


def test_loose_hash_stats_counts_leak_and_label_mismatch():
    out = pd.DataFrame({"split": ["train", "val", "test", "train"], "loose_hash": ["a", "a", "b", "c"],
                        "label": ["clean", "warning", "clean", "clean"]})
    r = loose_hash_stats(out)
    assert (r["val"], r["test"], r["pairs"]) == (1, 0, 1)
    assert r["mismatch"] == 1.0


def test_neighbor_agreement_uses_the_nearest_train_post():
    out = pd.DataFrame({"split": ["train", "train", "val", "val"], "label": ["clean", "warning", "warning", "clean"],
                        "drop_reason": ["", "", "train_neighbor", ""]})
    pairs = pd.DataFrame({"i": [0, 1, 0], "j": [2, 2, 3], "sim": [0.75, 0.95, 0.8]})
    assert neighbor_agreement(out, pairs) == (1, 1)
