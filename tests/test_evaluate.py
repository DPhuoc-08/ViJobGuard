import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from src.data.load import LABELS
from src.eval.evaluate import (
    append_result,
    bootstrap_ci,
    confusion,
    evaluate,
    f1_per_class,
    format_report,
    macro_f1,
    paired_bootstrap,
    plot_confusion,
)

HEADER = ("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
          "f1_clean,f1_warning,f1_seeding,ghi_chu\n")


def noisy(n=400, acc=0.7, seed=0):
    """Nhãn thật ngẫu nhiên và dự đoán đúng với xác suất acc."""
    rng = np.random.default_rng(seed)
    y = rng.choice(LABELS, n, p=[0.43, 0.33, 0.24])
    pred = np.where(rng.random(n) < acc, y, rng.choice(LABELS, n))
    return y, pred


def test_f1_and_confusion_match_sklearn():
    y, pred = noisy()
    expected = f1_score(y, pred, labels=list(LABELS), average=None, zero_division=0)
    assert list(f1_per_class(y, pred).values()) == pytest.approx(expected)
    assert macro_f1(y, pred) == pytest.approx(f1_score(y, pred, labels=list(LABELS), average="macro"))
    cm = confusion(y, pred)
    assert list(cm.index) == list(cm.columns) == list(LABELS)
    np.testing.assert_array_equal(cm.to_numpy(), confusion_matrix(y, pred, labels=list(LABELS)))


def test_confusion_normalize():
    y, pred = noisy()
    assert confusion(y, pred, "true").sum(axis=1).to_numpy() == pytest.approx(1)
    assert confusion(y, pred, "pred").sum(axis=0).to_numpy() == pytest.approx(1)
    assert confusion(y, pred, "all").to_numpy().sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="normalize"):
        confusion(y, pred, "rows")


def test_missing_class_counts_as_zero_in_macro_average():
    y = ["clean", "clean", "warning", "warning"]
    pred = ["clean", "clean", "warning", "warning"]
    assert f1_per_class(y, pred) == {"clean": 1.0, "warning": 1.0, "seeding": 0.0}
    assert macro_f1(y, pred) == pytest.approx(2 / 3)


def test_rejects_unknown_labels_and_bad_lengths():
    with pytest.raises(ValueError, match="unknown labels"):
        macro_f1(["clean", "CLEAN"], ["clean", "clean"])
    with pytest.raises(ValueError, match="length mismatch"):
        macro_f1(["clean", "warning"], ["clean"])
    with pytest.raises(ValueError, match="empty"):
        macro_f1([], [])


def test_accepts_series_with_any_index():
    y, pred = noisy(50)
    ys = pd.Series(y, index=range(100, 150))
    assert macro_f1(ys, pd.Series(pred)) == pytest.approx(macro_f1(y, pred))


def test_bootstrap_matches_naive_loop():
    y, pred = noisy(120)
    n_boot, seed = 200, 7
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    scores = [f1_score(y[i], pred[i], labels=list(LABELS), average="macro", zero_division=0) for i in idx]
    expected = np.quantile(scores, [0.025, 0.975])
    assert bootstrap_ci(y, pred, n_boot=n_boot, seed=seed) == pytest.approx(tuple(expected))


def test_bootstrap_ci_is_deterministic_and_brackets_estimate():
    y, pred = noisy()
    lo, hi = bootstrap_ci(y, pred)
    assert (lo, hi) == bootstrap_ci(y, pred)
    assert lo < macro_f1(y, pred) < hi
    assert bootstrap_ci(y, y) == (1.0, 1.0)
    y_big, pred_big = noisy(4000)
    lo_big, hi_big = bootstrap_ci(y_big, pred_big)
    assert hi_big - lo_big < hi - lo


def test_paired_bootstrap():
    y, pred = noisy(acc=0.8, seed=1)
    same = paired_bootstrap(y, pred, pred, n_boot=200)
    assert same["delta"] == same["ci_low"] == same["ci_high"] == 0
    _, worse = noisy(acc=0.4, seed=1)
    d = paired_bootstrap(y, pred, worse, n_boot=200)
    assert d["delta"] == pytest.approx(macro_f1(y, pred) - macro_f1(y, worse))
    assert 0 < d["ci_low"] < d["delta"] < d["ci_high"]
    assert d["p_value"] < 0.05


def test_evaluate_report_and_format():
    y, pred = noisy()
    _, base = noisy(acc=0.5)
    rep = evaluate(y, pred, base, n_boot=200)
    assert rep["n"] == len(y)
    assert rep["macro_f1"] == pytest.approx(macro_f1(y, pred))
    assert rep["ci_low"] < rep["macro_f1"] < rep["ci_high"]
    assert {"f1_clean", "f1_warning", "f1_seeding", "delta", "delta_ci_low", "delta_p_value"} <= set(rep)
    assert rep["confusion"].to_numpy().sum() == len(y)
    text = format_report(rep)
    assert "Macro F1" in text and "Delta" in text and "seeding" in text
    assert "delta" not in evaluate(y, pred, n_boot=50)


def test_append_result_writes_row_in_header_order(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text(HEADER, encoding="utf-8")
    y, pred = noisy()
    _, base = noisy(acc=0.5)
    rep = evaluate(y, pred, base, n_boot=100)
    row = append_result(rep, path=path, nguoi="Hiệp", ma="B5", mo_ta="TF-IDF + LR, ngưỡng 0,7",
                        phien_ban_du_lieu="v2", che_do="val")
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(out) == 1 and list(out.columns) == HEADER.strip().split(",")
    assert out.loc[0, "nguoi"] == "Hiệp" and out.loc[0, "mo_ta"] == "TF-IDF + LR, ngưỡng 0,7"
    assert float(out.loc[0, "macro_f1"]) == pytest.approx(rep["macro_f1"], abs=1e-4)
    assert out.loc[0, "ktc95"] == row["ktc95"] and "-" in row["ktc95"]
    assert out.loc[0, "delta_f1_p0"].startswith("+")
    with pytest.raises(ValueError, match="unknown columns"):
        append_result(rep, path=path, nguoi_lam="Hiệp")
    assert len(pd.read_csv(path)) == 1


def test_plot_confusion_draws_annotated_matrix():
    y, pred = noisy()
    ax = plot_confusion(y, pred)
    assert [t.get_text() for t in ax.get_xticklabels()] == list(LABELS)
    assert len(ax.texts) == 9
    plt.close(ax.figure)
