"""Test correlation.py (B12 + H10, #77) trên dữ liệu giả, không cần dữ liệu thật."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.data.load import EXPECTED_COLS
from src.data.text import DEFAULT_ORDER
from src.eda.correlation import (JOB_PREFIX, MAX_GROUPS, NOTES_HEADING, NUM_VARS, categorical_data, categorical_vs_label,
                                 cramers_v, kruskal, numeric_data, numeric_vs_label, one_per_cluster, plot_heatmap,
                                 ranking, render, run, spearman_matrix, vif)


def make_df(n=60, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: ["x"] * n for c in EXPECTED_COLS})
    df["label"] = (["clean", "warning", "seeding"] * n)[:n]
    df["cluster_id"] = [i // 2 for i in range(n)]            # mỗi cụm 2 tin
    df["vacancy"] = [str(int(v)) for v in rng.integers(1, 20, n)]
    df["min_age"] = [str(int(v)) for v in rng.integers(18, 30, n)]
    df["max_age"] = [str(int(v)) for v in rng.integers(35, 60, n)]
    df["min_salary"] = [f"{int(v)} triệu" for v in rng.integers(6, 12, n)]
    df["max_salary"] = [f"{int(v)} triệu" for v in rng.integers(12, 20, n)]
    df["salary_type"] = "Theo tháng"
    df["body"] = ["một hai ba bốn năm"] * n
    df["job_type"] = ["Bán hàng"] * (n // 2) + ["Bán hàng; Kinh doanh"] * (n - n // 2 - 3) + ["Hiếm"] * 3
    return df


def test_numeric_data_counts_body_words_and_empty_fields():
    df = make_df(6)
    df.loc[0, "body"] = "một hai  ba\nbốn"
    df.loc[1, ["min_age", "max_age"]] = ""
    num = numeric_data(df)
    assert list(num.columns) == list(NUM_VARS)
    assert num.loc[0, "body_words"] == 4                      # tách theo khoảng trắng, nhiều dấu cách không tính thêm
    assert num.loc[1, "n_missing"] == 2 and num.loc[0, "n_missing"] == 0
    assert np.isnan(num.loc[1, "min_age"])


def test_spearman_is_one_for_monotone_pairs_and_counts_pairs():
    x = np.arange(10, dtype=float)
    num = pd.DataFrame({"a": x, "b": x ** 3, "c": np.where(x < 4, np.nan, x[::-1])})
    rho, npairs = spearman_matrix(num)
    assert rho.loc["a", "b"] == pytest.approx(1.0)
    assert npairs.loc["a", "c"] == 6 and npairs.loc["a", "a"] == 10
    assert rho.loc["a", "c"] == pytest.approx(-1.0)
    assert rho.loc["a", "c"] == rho.loc["c", "a"]
    const = pd.DataFrame({"a": x, "k": 1.0})
    assert np.isnan(spearman_matrix(const)[0].loc["a", "k"])  # biến hằng: không có tương quan


def test_vif_is_one_for_independent_large_for_collinear_inf_for_duplicates():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=500), rng.normal(size=500)
    ind, n = vif(pd.DataFrame({"a": a, "b": b}))
    assert n == 500 and ind["a"] == pytest.approx(1.0, abs=0.05)
    col, _ = vif(pd.DataFrame({"a": a, "b": a + 0.05 * b}))
    assert col["a"] > 100 and col["b"] > 100
    dup, _ = vif(pd.DataFrame({"a": a, "b": a}))
    assert np.isinf(dup["a"])
    with pytest.raises(ValueError, match="complete rows"):
        vif(pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 3.0]}))


def test_vif_drops_incomplete_rows_and_supports_ranks():
    rng = np.random.default_rng(2)
    a = rng.normal(size=200)
    num = pd.DataFrame({"a": a, "b": np.exp(a)})
    num.loc[:9, "b"] = np.nan
    raw, n = vif(num)
    ranks, n_r = vif(num, ranks=True)
    assert n == n_r == 190
    assert ranks["a"] > 1e3                                   # exp là hàm đơn điệu: hạng trùng nhau
    assert raw["a"] < ranks["a"]                              # Pearson trên giá trị gốc ít chặt hơn


def test_cramers_v_known_tables():
    perfect = cramers_v(pd.DataFrame([[10, 0, 0], [0, 10, 0], [0, 0, 10]]))
    assert perfect["V"] == pytest.approx(1.0) and perfect["dof"] == 4
    indep = cramers_v(pd.DataFrame([[10, 20, 30], [10, 20, 30]]))
    assert indep["V"] == pytest.approx(0.0, abs=1e-9) and indep["V_adj"] == pytest.approx(0.0)
    assert indep["p"] == pytest.approx(1.0)
    one_row = cramers_v(pd.DataFrame([[5, 6, 7], [0, 0, 0]]))     # hàng toàn 0 bị bỏ, còn một hàng
    assert np.isnan(one_row["V"]) and one_row["dof"] == 0 and one_row["n"] == 18


def test_cramers_v_adjusted_is_smaller_for_many_levels_by_chance():
    rng = np.random.default_rng(3)
    s = pd.Series(rng.integers(0, 40, 400).astype(str))
    lab = pd.Series(rng.choice(["clean", "warning", "seeding"], 400))
    res = cramers_v(pd.crosstab(s, lab))
    assert res["V"] > 0.2 and res["V_adj"] < res["V"] / 2     # V thô dương giả khi nhiều nhóm; V hiệu chỉnh sửa lại


def test_kruskal_eta2_and_degenerate_cases():
    labels = pd.Series(["clean"] * 20 + ["warning"] * 20 + ["seeding"] * 20)
    separated = pd.Series(np.r_[np.arange(20), np.arange(20) + 100, np.arange(20) + 200], dtype=float)
    res = kruskal(separated, labels)
    assert res["n"] == 60 and res["eta2"] == pytest.approx(0.885, abs=0.001) and res["p"] < 1e-6
    assert np.isnan(kruskal(pd.Series(1.0, index=labels.index), labels)["H"])       # giá trị hằng
    with_nan = separated.copy()
    with_nan.iloc[:20] = np.nan                                                      # nhãn clean không còn giá trị nào
    assert kruskal(with_nan, labels)["n"] == 40


def test_categorical_data_splits_job_groups_and_makes_missing_flags():
    df = make_df(100)
    df.loc[0, "company_name"] = ""
    df.loc[1, "job_type"] = "Kinh doanh; Kinh doanh"                      # nhóm lặp chỉ tính một lần
    df.loc[2, "job_type"] = "; ".join(f"G{i}" for i in range(MAX_GROUPS))  # chọn quá nhiều nhóm → không xác định
    df.loc[3, "job_type"] = ""
    cats = categorical_data(df)
    assert "job_type" not in cats                                           # không còn kiểm định theo chuỗi gốc
    assert {k for k in cats if k.startswith(JOB_PREFIX)} == {f"{JOB_PREFIX}{g}" for g in ("Bán hàng", "Kinh doanh", "Hiếm")}
    assert cats[f"{JOB_PREFIX}Kinh doanh"].iloc[1] == "1" and cats[f"{JOB_PREFIX}Bán hàng"].iloc[1] == "0"
    assert cats[f"{JOB_PREFIX}Bán hàng"].iloc[4] == "1"                    # tin 4: "Bán hàng"
    assert all(cats[k].iloc[2] == "0" and cats[k].iloc[3] == "0" for k in cats if k.startswith(JOB_PREFIX))
    assert set(cats[f"{JOB_PREFIX}Hiếm"]) == {"0", "1"}
    assert cats["missing_company_name"].iloc[0] == "1" and cats["missing_company_name"].iloc[1] == "0"
    assert f"missing_{DEFAULT_ORDER[0]}" in cats and len([k for k in cats if k.startswith("missing_")]) == 19


def test_one_per_cluster_keeps_first_post():
    df = make_df(10)
    assert list(one_per_cluster(df)) == [0, 2, 4, 6, 8]


def test_categorical_and_numeric_vs_label_on_planted_effects():
    n = 300
    df = make_df(n, seed=4)
    df["cluster_id"] = range(n)
    df["education"] = np.where(df["label"] == "warning", "", "Đại học")     # trống chỉ ở WARNING: quan hệ rất mạnh
    df["max_age"] = np.where(df["label"] == "seeding", "35", "50")
    num = numeric_data(df)
    cat = categorical_vs_label(df).set_index("variable")
    assert cat.loc["missing_education", "V_adj"] > 0.9
    assert cat.loc["education", "V_adj"] > 0.9
    assert np.isnan(cat.loc["missing_title", "V"]) and cat.loc["missing_title", "levels"] == 1     # trường không bao giờ trống
    numeric = numeric_vs_label(df, num).set_index("variable")
    assert numeric.loc["max_age", "eta2"] > numeric.loc["vacancy", "eta2"]
    assert numeric.loc["body_words", "H"] != numeric.loc["body_words", "H"]            # body hằng → NaN


def test_ranking_orders_by_strength_and_applies_bonferroni():
    cat = pd.DataFrame({"variable": ["a", "b"], "kind": "categorical", "V_adj": [0.2, 0.5], "V_adj_cluster": [0.1, 0.4],
                        "p": [0.0001, 0.2], "n": [10, 10]})
    numeric = pd.DataFrame({"variable": ["c"], "eta2": [0.16], "eta2_cluster": [0.09], "p": [1e-5], "n": [10]})
    rank = ranking(cat, numeric)
    assert list(rank["variable"]) == ["b", "c", "a"] and list(rank["rank"]) == [1, 2, 3]
    assert rank.loc[rank["variable"] == "c", "strength"].iloc[0] == pytest.approx(0.4)
    assert rank["bonferroni"].iloc[0] == pytest.approx(0.05 / 3)
    assert list(rank["significant"]) == [False, True, True]


def test_run_render_and_heatmap_smoke():
    df = make_df(200, seed=5)
    df["cluster_id"] = range(len(df))
    res = run(df)
    md = render(df, res["num"], res["rho"], res["npairs"], res["vifs"], res["cat"], res["numeric"], res["rank"],
                notes="Ghi chú tay.")
    assert "## B12a" in md and "## B12e" in md and NOTES_HEADING in md and "Ghi chú tay." in md
    assert "Not ranked (constant" in md and "missing_title" in md
    assert "recruitment_id" not in md
    fig = plot_heatmap(res["rho"])
    assert len(fig.axes) == 2
    plt.close(fig)
