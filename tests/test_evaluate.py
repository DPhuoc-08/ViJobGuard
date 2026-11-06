import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from src.data.load import LABELS
from src.eval.evaluate import (
    append_result,
    bootstrap_ci,
    check_aligned,
    confusion,
    evaluate,
    f1_per_class,
    format_report,
    macro_f1,
    paired_bootstrap,
    plot_confusion,
)

HEADER = ("ngay,nguoi,ma,mo_ta,gia_thuyet,phien_ban_du_lieu,che_do,macro_f1,ktc95,delta_f1_p0,"
          "f1_clean,f1_warning,f1_seeding,ghi_chu")
META = dict(nguoi="Hiệp", ma="B5", mo_ta="TF-IDF + LR, ngưỡng 0,7", phien_ban_du_lieu="v2", che_do="val")


def noisy(n=400, acc=0.7, seed=0):
    """Nhãn thật ngẫu nhiên và dự đoán đúng với xác suất acc."""
    rng = np.random.default_rng(seed)
    y = rng.choice(LABELS, n, p=[0.43, 0.33, 0.24])
    pred = np.where(rng.random(n) < acc, y, rng.choice(LABELS, n))
    return y, pred


@pytest.fixture
def results_csv(tmp_path):
    path = tmp_path / "results.csv"
    path.write_bytes((HEADER + "\n").encode("utf-8"))
    return path


def n_rows(path):
    return len(pd.read_csv(path, dtype=str, keep_default_na=False))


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


def test_series_must_share_index():
    y, pred = noisy(50)
    ys = pd.Series(y, index=range(100, 150))
    assert macro_f1(ys, pd.Series(pred, index=ys.index)) == pytest.approx(macro_f1(y, pred))
    assert macro_f1(ys, pred) == pytest.approx(macro_f1(y, pred))         # array: ghép theo vị trí
    shuffled = ys.sample(frac=1, random_state=0)
    with pytest.raises(ValueError, match="different index"):
        macro_f1(ys, shuffled)
    assert macro_f1(ys, shuffled.loc[ys.index]) == 1.0


def test_bootstrap_matches_naive_loop():
    y, pred = noisy(120)
    n, seed = 200, 7
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    scores = [f1_score(y[i], pred[i], labels=list(LABELS), average="macro", zero_division=0) for i in idx]
    expected = np.quantile(scores, [0.025, 0.975])
    assert bootstrap_ci(y, pred, n=n, seed=seed) == pytest.approx(tuple(expected))


def test_bootstrap_ci_is_deterministic_and_brackets_estimate():
    y, pred = noisy()
    lo, hi = bootstrap_ci(y, pred)
    assert (lo, hi) == bootstrap_ci(y, pred, n=1000, seed=42)
    assert lo < macro_f1(y, pred) < hi
    assert bootstrap_ci(y, y) == (1.0, 1.0)
    y_big, pred_big = noisy(4000)
    lo_big, hi_big = bootstrap_ci(y_big, pred_big)
    assert hi_big - lo_big < hi - lo


def test_paired_bootstrap_delta_is_b_minus_a():
    y, better = noisy(acc=0.8, seed=1)
    _, worse = noisy(acc=0.4, seed=1)
    same = paired_bootstrap(y, better, better, n=200)
    assert same == {"delta": 0, "ci_low": 0, "ci_high": 0}
    d = paired_bootstrap(y, worse, better, n=1000, seed=42)              # A = worse, B = better
    assert d["delta"] == pytest.approx(macro_f1(y, better) - macro_f1(y, worse))
    assert 0 < d["ci_low"] < d["delta"] < d["ci_high"]
    r = paired_bootstrap(y, better, worse, n=1000, seed=42)
    assert r["delta"] == pytest.approx(-d["delta"]) and r["ci_high"] < 0


def test_evaluate_report_and_format():
    y, pred = noisy()
    _, base = noisy(acc=0.5)
    rep = evaluate(y, pred, base, n=200)
    assert rep["n_samples"] == len(y) and rep["alpha"] == 0.05
    assert rep["macro_f1"] == pytest.approx(macro_f1(y, pred))
    assert rep["ci_low"] < rep["macro_f1"] < rep["ci_high"]
    assert rep["delta"] == pytest.approx(macro_f1(y, pred) - macro_f1(y, base)) and rep["delta"] > 0
    assert rep["confusion"].to_numpy().sum() == len(y)
    text = format_report(rep)
    assert "95% CI" in text and "Delta vs base" in text and "seeding" in text
    assert text.isascii()
    assert "delta" not in evaluate(y, pred, n=50)
    assert "90% CI" in format_report(evaluate(y, pred, n=50, alpha=0.1))


def test_append_result_writes_row_in_header_order(results_csv):
    y, pred = noisy()
    _, base = noisy(acc=0.5)
    rep = evaluate(y, pred, base, n=100)
    row = append_result(rep, path=results_csv, ghi_chu="thử", **META)
    out = pd.read_csv(results_csv, dtype=str, keep_default_na=False)
    assert len(out) == 1 and list(out.columns) == HEADER.split(",")
    assert out.loc[0, "nguoi"] == "Hiệp" and out.loc[0, "mo_ta"] == META["mo_ta"]
    assert float(out.loc[0, "macro_f1"]) == pytest.approx(rep["macro_f1"], abs=1e-4)
    assert out.loc[0, "ktc95"] == row["ktc95"]
    assert out.loc[0, "delta_f1_p0"] == ""                              # hệ gốc không khai là P0
    assert out.loc[0, "ghi_chu"].startswith("thử; delta vs base +") and "95% CI [" in out.loc[0, "ghi_chu"]

    append_result(rep, path=results_csv, delta_vs_p0=True, **META)
    out = pd.read_csv(results_csv, dtype=str, keep_default_na=False)
    assert out.loc[1, "delta_f1_p0"].startswith("+") and "delta vs P0" in out.loc[1, "ghi_chu"]
    assert b"\r\n" not in results_csv.read_bytes()


@pytest.mark.parametrize("bad, match", [
    (dict(nguoi_lam="Hiệp"), "unknown columns"),
    (dict(ma=""), "missing required"),
    (dict(mo_ta=None), "missing required"),
    (dict(macro_f1=float("nan")), "missing required"),
    (dict(che_do="test"), "che_do"),
])
def test_append_result_rejects_bad_rows_without_writing(results_csv, bad, match):
    rep = evaluate(*noisy(), n=50)
    before = results_csv.read_bytes()
    with pytest.raises(ValueError, match=match):
        append_result(rep, path=results_csv, **{**META, **bad})
    assert results_csv.read_bytes() == before


def test_append_result_requires_metrics_and_95_ci(results_csv):
    with pytest.raises(ValueError, match="missing required.*macro_f1"):
        append_result(path=results_csv, **META)
    y, pred = noisy()
    with pytest.raises(ValueError, match="alpha"):
        append_result(evaluate(y, pred, n=50, alpha=0.1), path=results_csv, **META)
    with pytest.raises(ValueError, match="no delta"):
        append_result(evaluate(y, pred, n=50), path=results_csv, delta_vs_p0=True, **META)
    assert n_rows(results_csv) == 0


def test_append_result_cv_row_needs_no_ci_or_per_class_f1(results_csv):
    cv = {**META, "che_do": "cv"}
    row = append_result(path=results_csv, macro_f1="0.7000", delta_f1_p0="+0.0100", ghi_chu="std 0.0100", **cv)
    out = pd.read_csv(results_csv, dtype=str, keep_default_na=False)
    assert len(out) == 1 and out.loc[0, "che_do"] == "cv" and row["ktc95"] == out.loc[0, "ktc95"] == ""
    assert out.loc[0, "f1_clean"] == "" and out.loc[0, "ghi_chu"] == "std 0.0100"
    with pytest.raises(ValueError, match="missing required.*macro_f1"):
        append_result(path=results_csv, **cv)
    assert n_rows(results_csv) == 1


@pytest.mark.parametrize("drop", ["ktc95", "f1_clean", "f1_warning", "f1_seeding"])
def test_append_result_val_row_needs_ci_and_per_class_f1(results_csv, drop):
    values = dict(macro_f1="0.7000", ktc95="0.6800-0.7200", f1_clean="0.7", f1_warning="0.7", f1_seeding="0.7")
    with pytest.raises(ValueError, match=f"missing required.*{drop}"):
        append_result(path=results_csv, **META, **{k: v for k, v in values.items() if k != drop})
    assert n_rows(results_csv) == 0
    append_result(path=results_csv, **META, **values)
    assert n_rows(results_csv) == 1


def test_append_result_handles_missing_trailing_newline(tmp_path):
    path = tmp_path / "results.csv"
    path.write_bytes(HEADER.encode("utf-8"))                             # không có newline cuối
    rep = evaluate(*noisy(), n=50)
    append_result(rep, path=path, **META)
    append_result(rep, path=path, **META)
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(out.columns) == HEADER.split(",") and len(out) == 2
    assert b"\r\n" not in path.read_bytes()


def test_check_aligned():
    df = pd.DataFrame({"recruitment_id": ["1", "2", "3"], "label": ["clean", "clean", "warning"]})
    check_aligned(df, df.copy())
    swapped = df.iloc[[1, 0, 2]].reset_index(drop=True)                  # nhãn giống nhau, tin khác thứ tự
    with pytest.raises(ValueError, match="recruitment_id"):
        check_aligned(df, swapped)
    with pytest.raises(ValueError, match="row count"):
        check_aligned(df, df.iloc[:2])
    no_id = df.drop(columns="recruitment_id")
    with pytest.raises(ValueError, match="label"):
        check_aligned(no_id, no_id.iloc[[2, 1, 0]].reset_index(drop=True))


def test_plot_confusion_draws_annotated_matrix():
    y, pred = noisy()
    ax = plot_confusion(y, pred)
    assert [t.get_text() for t in ax.get_xticklabels()] == list(LABELS)
    assert len(ax.texts) == 9
    plt.close(ax.figure)
