"""Test bước gộp đường train / fold giữ lại (#204) với log giả; không cần torch, dữ liệu hay Kaggle."""
import numpy as np
import pytest

from src.eval import phobert_curve as pc
from src.eval.phobert_rq1 import mean_over_folds


def log(offset, fit=True):
    out = []
    for e in (1, 2):
        out.append({"loss": 1.0 / e + offset, "epoch": e - 0.5})
        out.append({"eval_loss": 0.8 / e + offset, "eval_macro_f1": 0.5 + 0.1 * e + offset, "epoch": float(e)})
        if fit:
            out.append({"fit_loss": 0.6 / e + offset, "fit_macro_f1": 0.6 + 0.15 * e + offset, "epoch": float(e)})
    return out + [{"train_loss": 0.9, "train_runtime": 1.0, "epoch": 2.0}]


def test_fold_stats_keeps_train_and_held_out_apart():
    s = pc.fold_stats(log(0.0))
    assert s[2] == pytest.approx({"train_loss": 0.5, "eval_loss": 0.4, "f1": 0.7, "fit_loss": 0.3, "fit_f1": 0.9})


def test_old_log_without_fit_entries_is_rejected():
    with pytest.raises(ValueError, match="eval_train"):
        pc.fold_stats(log(0.0, fit=False))


def test_means_figure_and_markdown(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz.style import save_fig

    stats = [pc.fold_stats(log(0.0)), pc.fold_stats(log(0.02))]
    mean = mean_over_folds(stats)
    assert mean[2]["fit_f1"] == pytest.approx(0.91) and mean[2]["fit_f1_sd"] == pytest.approx(np.std([0.9, 0.92], ddof=1))
    fig = pc.plot_curve(mean)
    assert [len(ax.get_legend().get_texts()) for ax in fig.axes] == [2, 2]       # mỗi ô: một đường train, một fold giữ lại
    assert save_fig(fig, f"{pc.NAME}.png", figures_dir=tmp_path, close=True).stat().st_size > 0
    md = pc.curve_markdown(mean, stats, rerun=np.array([0.70, 0.72]), base=np.array([0.71, 0.71]))
    assert "| 1 | +0.1500 | | | |" in md and "| 2 | +0.2000 | +0.1500 | +0.1000 | -0.4000 |" in md
    assert "Số fold loss tăng: 0/2; số fold Macro F1 tăng: 2/2." in md
    assert "| 0 | 0.7100 | 0.7000 | -0.0100 |" in md and "## Nhận xét" in md
    assert "+0.2000" in md                                                       # khoảng cách train − giữ lại ở epoch 2
    assert pc.NAME != "H6_phobert_loss_cv" and pc.MODEL != pc.BASE


def test_kaggle_runner_does_not_send_curve_runs_to_phobert_cv():
    """phobert_cv ghi đè B19, nên lần chạy eval_train phải được chỉ sang phobert_curve."""
    from scripts.run_phobert_cv_kaggle import next_step
    from src.models import train_phobert as tp

    curve = tp.load_config(tp.ROOT / "configs" / "phobert_cv_lr3e5_curve.json")
    base = tp.load_config(tp.ROOT / "configs" / "phobert_cv_lr3e5.json")
    assert "phobert_curve" in next_step([curve]) and "phobert_cv " not in next_step([curve])
    assert "src.models.phobert_cv" in next_step([base])
