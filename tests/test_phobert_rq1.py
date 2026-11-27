import numpy as np
import pytest

from src.eval.phobert_rq1 import (cv_markdown, epoch_stats, last_epochs_markdown, lr_markdown, mean_over_folds,
                                  seed_markdown, val_markdown)


def log(offset):
    return [{"loss": 1.0 + offset, "epoch": 0.5}, {"loss": 0.8 + offset, "epoch": 1.0},
            {"eval_loss": 0.7 + offset, "eval_macro_f1": 0.5 + offset, "epoch": 1.0},
            {"loss": 0.4 + offset, "epoch": 1.5},
            {"eval_loss": 0.6 + offset, "eval_macro_f1": 0.6 + offset, "epoch": 2.0},
            {"train_loss": 0.9, "epoch": 2.0}]


def test_epoch_stats_groups_train_loss_by_epoch():
    s = epoch_stats(log(0.0))
    assert s[1]["train_loss"] == pytest.approx(0.9)
    assert s[2]["train_loss"] == pytest.approx(0.4)
    assert (s[2]["eval_loss"], s[2]["f1"]) == (0.6, 0.6)


def test_mean_over_folds_reports_sample_sd():
    mean = mean_over_folds([epoch_stats(log(0.0)), epoch_stats(log(0.1))])
    assert mean[1]["f1"] == pytest.approx(0.55)
    assert mean[1]["f1_sd"] == pytest.approx(np.std([0.5, 0.6], ddof=1))


def test_mean_over_folds_rejects_different_epochs():
    with pytest.raises(ValueError):
        mean_over_folds([epoch_stats(log(0.0)), epoch_stats(log(0.0)[:3])])


def test_cv_and_val_tables():
    y = np.array(["clean", "warning", "seeding"] * 4)
    fold = np.repeat([0, 1], 6)
    wrong = np.array(["clean"] * 12)
    cv = "\n".join(cv_markdown(y, fold, wrong, y))
    assert "Số fold PhoBERT cao hơn: 2/2." in cv
    val = "\n".join(val_markdown(y, {"b8_lr": wrong, "phobert_ens": y}))
    assert "| `b8_lr`, warning | 4 (100.0%) | 0 (0.0%) | 0 (0.0%) |" in val
    assert "| `phobert_ens`, seeding | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) |" in val


def test_lr_seed_and_last_epoch_tables():
    y = np.array(["clean", "warning", "seeding"] * 4)
    fold = np.repeat([0, 1], 6)
    wrong = np.array(["clean"] * 12)
    assert "Số fold lr 3e-5 cao hơn: 2/2." in "\n".join(lr_markdown(y, fold, wrong, y))
    seeds = "\n".join(seed_markdown(y, wrong, {42: y, 43: wrong}))
    assert "| 43 | " in seeds and "| +0.0000 | +0.0000 | +0.0000 |" in seeds
    tail = "\n".join(last_epochs_markdown([epoch_stats(log(0.0)), epoch_stats(log(0.1))]))
    assert "Số fold loss tăng: 0/2; số fold Macro F1 tăng: 2/2." in tail
