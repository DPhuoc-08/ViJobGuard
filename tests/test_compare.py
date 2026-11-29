import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.data.load import LABELS
from src.eval.compare import (aligned_labels, compare_table, oof_table, paired_table, per_class_prf, plot_confusion_grid,
                              to_markdown)
from src.eval.evaluate import bootstrap_ci, macro_f1, paired_bootstrap
from src.eval.preds import write_preds

N = 300


def make_truth(n=N, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(LABELS, n, p=[0.43, 0.33, 0.24])
    return pd.DataFrame({"recruitment_id": [str(5000 + i) for i in range(n)], "label": y, "fold": np.arange(n) % 5})


def fake_proba(y, acc, seed):
    """Xác suất giả: lớp đúng có xác suất cao với xác suất acc, ngược lại một lớp ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    cls = np.where(rng.random(len(y)) < acc, y, rng.choice(LABELS, len(y)))
    p = np.full((len(y), 3), 0.1)
    p[np.arange(len(y)), [LABELS.index(c) for c in cls]] = 0.8
    return p, cls


def test_per_class_prf_matches_sklearn():
    t = make_truth()
    _, pred = fake_proba(t["label"].to_numpy(), 0.7, 1)
    got = per_class_prf(t["label"], pred)
    p, r, f, _ = precision_recall_fscore_support(t["label"], pred, labels=list(LABELS), zero_division=0)
    for j, lab in enumerate(LABELS):
        assert got[f"p_{lab}"] == pytest.approx(p[j])
        assert got[f"r_{lab}"] == pytest.approx(r[j])
        assert got[f"f1_{lab}"] == pytest.approx(f[j])
    assert got["accuracy"] == pytest.approx(accuracy_score(t["label"], pred))
    assert np.mean([got[f"f1_{lab}"] for lab in LABELS]) == pytest.approx(
        f1_score(t["label"], pred, average="macro", labels=list(LABELS)))


def test_per_class_prf_missing_class_is_zero():
    got = per_class_prf(["clean", "warning", "seeding"], ["clean", "clean", "clean"])
    assert got["p_warning"] == 0 and got["r_warning"] == 0 and got["f1_seeding"] == 0


def test_compare_table_columns_and_ci():
    t = make_truth()
    y = t["label"].to_numpy()
    preds = {"a": fake_proba(y, 0.8, 1)[1], "b": fake_proba(y, 0.6, 2)[1]}
    tab = compare_table(y, preds, n=200, seed=3)
    assert list(tab["model"]) == ["a", "b"]
    assert tab.loc[0, "macro_f1"] == pytest.approx(macro_f1(y, preds["a"]))
    lo, hi = bootstrap_ci(y, preds["a"], n=200, seed=3)
    assert (tab.loc[0, "ci_low"], tab.loc[0, "ci_high"]) == (lo, hi)
    assert tab.loc[0, "ci_low"] < tab.loc[0, "macro_f1"] < tab.loc[0, "ci_high"]


def test_paired_table_uses_paired_bootstrap_and_flags_significance():
    t = make_truth(600)
    y = t["label"].to_numpy()
    preds = {"base": fake_proba(y, 0.55, 1)[1], "better": fake_proba(y, 0.9, 2)[1], "same": fake_proba(y, 0.55, 1)[1]}
    tab = paired_table(y, preds, "base", n=300, seed=4)
    assert list(tab["model"]) == ["better", "same"]
    ref = paired_bootstrap(y, preds["base"], preds["better"], n=300, seed=4)
    assert tab.loc[0, "delta"] == pytest.approx(ref["delta"])
    assert (tab.loc[0, "ci_low"], tab.loc[0, "ci_high"]) == (ref["ci_low"], ref["ci_high"])
    assert bool(tab.loc[0, "significant"]) and not bool(tab.loc[1, "significant"])
    assert tab.loc[1, "delta"] == 0
    with pytest.raises(ValueError, match="base model"):
        paired_table(y, preds, "missing")


def test_oof_table_mean_std_over_folds():
    t = make_truth()
    y = t["label"].to_numpy()
    pred = fake_proba(y, 0.7, 5)[1]
    row = oof_table(t, {"m": pred}).iloc[0]
    scores = [macro_f1(y[t["fold"] == f], pred[t["fold"] == f]) for f in range(5)]
    assert row["macro_f1"] == pytest.approx(np.mean(scores))
    assert row["std"] == pytest.approx(np.std(scores, ddof=1))
    assert "ci_low" not in oof_table(t, {"m": pred}).columns


def test_aligned_labels_handles_shuffled_file_rows(tmp_path):
    t = make_truth()
    proba, cls = fake_proba(t["label"].to_numpy(), 0.75, 6)
    order = np.random.default_rng(7).permutation(N)
    write_preds("m1", "val", t["recruitment_id"].to_numpy()[order], proba[order], preds_dir=tmp_path)
    assert list(aligned_labels("m1", "val", t, tmp_path)) == list(cls)
    folds = t["fold"].to_numpy()
    write_preds("m1", "oof", t["recruitment_id"], proba, fold=folds, preds_dir=tmp_path)
    assert list(aligned_labels("m1", "oof", t, tmp_path)) == list(cls)


def test_aligned_labels_rejects_missing_posts(tmp_path):
    t = make_truth()
    proba, _ = fake_proba(t["label"].to_numpy(), 0.75, 6)
    write_preds("m1", "val", t["recruitment_id"][:-1], proba[:-1], preds_dir=tmp_path)
    with pytest.raises(ValueError, match="ids differ"):
        aligned_labels("m1", "val", t, tmp_path)


def test_grid_figure_and_markdown(tmp_path):
    t = make_truth()
    y = t["label"].to_numpy()
    preds = {m: fake_proba(y, a, s)[1] for m, a, s in [("a", 0.8, 1), ("b", 0.6, 2), ("c", 0.7, 3), ("d", 0.5, 4)]}
    fig = plot_confusion_grid(y, preds)
    assert len([ax for ax in fig.axes if ax.get_visible() and ax.images]) == 4
    fig.savefig(tmp_path / "h12.png")
    assert (tmp_path / "h12.png").stat().st_size > 0
    md = to_markdown(compare_table(y, preds, n=50), paired_table(y, preds, "a", n=50), "val", len(y), 50, 42, "H12.png")
    assert "# B18" in md and "![H12" in md and md.count("| `a` |") >= 2
    md_cv = to_markdown(oof_table(t, preds), None, "oof", len(y), 50, 42)
    assert "±" in md_cv and "KTC" in md_cv


def test_b8_val_number_from_prediction_file():
    """Sinh lại đúng số val của B8 (0,6548) từ preds/b8_lr/val.csv; bỏ qua nếu thiếu dữ liệu v2 hoặc file dự đoán."""
    from src.data.split import SPLITS_DIR, VERSION, load_data
    from src.eval.preds import PREDS_DIR

    if not (SPLITS_DIR / VERSION / "val.csv").exists() or not (PREDS_DIR / "b8_lr" / "val.csv").exists():
        pytest.skip("data v2 or preds/b8_lr not available")
    val = load_data("val")
    pred = aligned_labels("b8_lr", "val", val)
    assert round(macro_f1(val["label"].to_numpy(), pred), 4) == 0.6548
    row = compare_table(val["label"].to_numpy(), {"b8_lr": pred}, n=1000, seed=42).iloc[0]
    assert (round(row["ci_low"], 4), round(row["ci_high"], 4)) == (0.6246, 0.6846)


# ---- Dạng đầu vào (kế hoạch v4, mục 5) ----
from src.eval.compare import formats_markdown, formats_table  # noqa: E402


def test_aligned_labels_reads_format_kinds(tmp_path):
    truth = make_truth()
    for kind, acc in (("oof", 0.8), ("oof_page", 0.6)):
        p, _ = fake_proba(truth["label"].to_numpy(), acc, seed=3)
        write_preds("m", kind, truth["recruitment_id"], p, fold=truth["fold"], preds_dir=tmp_path)
    page = aligned_labels("m", "oof_page", truth, tmp_path)
    assert len(page) == len(truth)
    assert set(page) <= set(LABELS)


def test_formats_table_pairs_folds_and_matches_oof_table():
    truth = make_truth()
    y = truth["label"].to_numpy()
    _, s = fake_proba(y, 0.85, seed=1)
    _, p = fake_proba(y, 0.60, seed=2)
    table = formats_table(truth, {"m": {"oof": s, "oof_page": p}})
    assert list(table["input_format"]) == ["structured", "page"]
    base = oof_table(truth, {"m": s}).iloc[0]
    assert table.iloc[0]["macro_f1"] == pytest.approx(base["macro_f1"])
    assert np.isnan(table.iloc[0]["delta"])
    fold = truth["fold"].to_numpy()
    d = [macro_f1(y[fold == f], p[fold == f]) - macro_f1(y[fold == f], s[fold == f]) for f in range(5)]
    assert table.iloc[1]["delta"] == pytest.approx(np.mean(d))
    assert table.iloc[1]["delta"] < 0 and table.iloc[1]["folds_worse"] == sum(x < 0 for x in d)
    md = formats_markdown(table, len(truth), 5)
    assert "| `m` | page |" in md and "—" in md


def test_formats_table_needs_structured():
    truth = make_truth()
    _, p = fake_proba(truth["label"].to_numpy(), 0.6, seed=2)
    with pytest.raises(ValueError, match="structured oof.csv"):
        formats_table(truth, {"m": {"oof_page": p}})


def test_markdown_describes_known_models_and_marks_base():
    from src.eval.compare import MODEL_NOTES
    t = make_truth()
    y = t["label"].to_numpy()
    preds = {m: fake_proba(y, a, s)[1] for m, a, s in [("svm", 0.8, 1), ("phobert", 0.6, 2), ("phobert_ens", 0.7, 3), ("other", 0.5, 4)]}
    md = to_markdown(compare_table(y, preds, n=50), paired_table(y, preds, "svm", n=50), "val", len(y), 50, 42)
    for m in ("svm", "phobert", "phobert_ens"):
        assert f"- `{m}`: {MODEL_NOTES[m]}" in md
    assert "mô hình gốc của paired bootstrap" in md and md.count("mô hình gốc của paired bootstrap") == 1
    assert "- `other`:" not in md                      # id không có mô tả thì không có dòng ghi chú
    assert "seed 42" in md and "ensemble 3 seed (42, 43, 44)" in md and "số chính cho RQ1" in md
