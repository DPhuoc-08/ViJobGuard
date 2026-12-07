import pytest

from src.eval.cv_accuracy import fold_metrics


def test_fold_metrics_averages_over_folds():
    y = ["clean", "warning", "seeding", "clean", "warning", "seeding"]
    pred = ["clean", "warning", "seeding", "clean", "clean", "clean"]
    r = fold_metrics(y, pred, [0, 0, 0, 1, 1, 1])
    assert r["accuracy"] == pytest.approx((1 + 1 / 3) / 2)
    assert r["accuracy_std"] == pytest.approx(0.4714045, abs=1e-6)
    # fold 0: Macro F1 = 1; fold 1: chỉ clean có F1 = 0,5
    assert r["macro_f1"] == pytest.approx((1 + 0.5 / 3) / 2)
