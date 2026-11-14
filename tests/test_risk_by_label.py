import math

import numpy as np
import pandas as pd
import pytest

from src.data.text import DEFAULT_ORDER, build_text
from src.eda.risk_by_label import (
    PLOT_FEATURES,
    PRESSURE,
    binary_features,
    chi2_test,
    one_per_cluster,
    rates_by_label,
    render,
    significance_table,
)

FILLED = {f: "x" for f in DEFAULT_ORDER}


def texts(bodies):
    return pd.Series([build_text({**FILLED, "body": b}) for b in bodies])


def test_binary_features_pressure_any():
    flags = binary_features(texts(["Tuyển gấp, tuyển gấp", "Thu nhập thụ động", "Bán hàng"]))
    assert flags["urgency"].tolist() == [1, 0, 0]          # 2 lần khớp vẫn là 1
    assert flags["promise"].tolist() == [0, 1, 0]
    assert flags[PRESSURE].tolist() == [1, 1, 0]
    assert flags["n_missing"].tolist() == [0, 0, 0]


def test_chi2_and_cramers_v():
    # liên hệ hoàn toàn: chỉ warning có đặc trưng → V = 1 (bảng 2 × 3, min(2, 3) − 1 = 1)
    labels = pd.Series(["clean"] * 10 + ["warning"] * 10 + ["seeding"] * 10)
    flag = pd.Series([0] * 10 + [1] * 10 + [0] * 10)
    r = chi2_test(flag, labels)
    assert r["v"] == pytest.approx(1.0) and r["p"] < 1e-5 and r["n"] == 30
    # độc lập: cùng tỉ lệ ở ba nhãn → chi² = 0, V = 0
    flag = pd.Series(([1] * 5 + [0] * 5) * 3)
    r = chi2_test(flag, labels)
    assert r["chi2"] == pytest.approx(0.0) and r["v"] == pytest.approx(0.0) and r["p"] == pytest.approx(1.0)
    # tính tay: chi² = Σ (O − E)² / E
    flag = pd.Series([1] * 2 + [0] * 8 + [1] * 6 + [0] * 4 + [1] * 4 + [0] * 6)
    obs = np.array([[8, 4, 6], [2, 6, 4]])
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    chi2 = ((obs - exp) ** 2 / exp).sum()
    r = chi2_test(flag, labels)
    assert r["chi2"] == pytest.approx(chi2) and r["v"] == pytest.approx(math.sqrt(chi2 / 30))
    assert r["min_expected"] == pytest.approx(exp.min())


def test_constant_feature_is_not_tested():
    labels = pd.Series(["clean", "warning", "seeding"] * 3)
    r = chi2_test(pd.Series([0] * 9), labels)
    assert math.isnan(r["p"]) and math.isnan(r["v"])


def test_rates_by_label_denominators():
    labels = pd.Series(["clean", "clean", "warning", "seeding"])
    flags = pd.DataFrame({f: [1, 0, 1, 0] for f in PLOT_FEATURES})
    r = rates_by_label(flags, labels).set_index(["feature", "label"])
    assert (r.loc[("urgency", "clean"), "k"], r.loc[("urgency", "clean"), "n"]) == (1, 2)
    assert r.loc[("urgency", "clean"), "pct"] == pytest.approx(50.0)
    assert r.loc[("urgency", "all"), "n"] == 4
    lo, hi = r.loc[("urgency", "warning"), ["lo", "hi"]]
    assert 0 < lo < 100 and hi == pytest.approx(100.0)


def test_one_per_cluster_keeps_first_in_file_order():
    df = pd.DataFrame({"cluster_id": [5, 5, 7, 5, 9]}, index=[10, 11, 12, 13, 14])
    assert list(one_per_cluster(df)) == [10, 12, 14]


def test_table_bonferroni_and_render():
    labels = pd.Series(["clean"] * 10 + ["warning"] * 10 + ["seeding"] * 10)
    flags = pd.DataFrame({f: [0] * 10 + [1] * 10 + [0] * 10 for f in PLOT_FEATURES})
    flags["missing_title"] = 0                              # hằng: không kiểm định
    tests = significance_table(flags, labels, labels.index, list(PLOT_FEATURES) + ["missing_title"])
    assert tests["bonferroni"].iloc[0] == pytest.approx(0.05 / len(PLOT_FEATURES))
    assert tests.set_index("feature").loc["urgency", "significant"]
    assert not tests.set_index("feature").loc["missing_title", "significant"]
    rates = rates_by_label(flags, labels)
    md = render(rates, tests, labels.value_counts().reindex(["clean", "warning", "seeding"]),
                pd.Series({"clean": 1.0, "warning": 2.0, "seeding": 3.0}), 30, notes="Ghi chú tay.")
    assert "| `urgency` | 0,0 [" in md and "Ghi chú tay." in md
    assert "| `missing_title` | – | – | – |" in md
