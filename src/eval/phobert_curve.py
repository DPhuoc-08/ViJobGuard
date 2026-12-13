"""H6 hai ô (Loss, Macro F1), mỗi ô một đường train và một đường fold giữ lại, trung bình 5 fold (#204). Không huấn luyện.

Đầu vào: log và dự đoán của lần CV chạy lại với `eval_train` (`configs/phobert_cv_lr3e5_curve.json`, Kaggle):
    <logs-dir>/<model>_f<k>/train_log.json     khóa `fit_loss`, `fit_macro_f1` là số đo trên phần train, dropout tắt
    <preds-dir>/<model>_f<k>/oof.csv           để tính lại Macro F1 fold giữ lại và so với lần CV gốc
    <base-preds-dir>/phobert_lr3e5/oof.csv     lần CV gốc (đã commit), số trích trong báo cáo vẫn lấy từ đây

Đầu ra: reports/progress2/figures/H6_phobert_curve_cv.{png,md} (tên riêng, không ghi đè H6_phobert_loss_cv, B19, preds).
Chỉ đọc train: không đọc val và test.

    python -m src.eval.phobert_curve --logs-dir <.../checkpoints> --preds-dir <.../preds> [--splits-dir data/splits/v2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.phobert_rq1 import epoch_stats, last_epochs_markdown, mean_over_folds
from src.eval.preds import N_FOLDS, PREDS_DIR, read_preds
from src.models.phobert_cv import (CHECKPOINTS_DIR, FIGURES_DIR, check_last_epoch, fold_id, fold_scores,
                                   load_fold_logs)
from src.models.train_phobert import curves

MODEL = "phobert_lr3e5_curve"
BASE = "phobert_lr3e5"
NAME = "H6_phobert_curve_cv"


def fold_stats(log_history: list[dict]) -> dict[int, dict]:
    """Mỗi epoch: loss Trainer ghi (dropout bật), loss + Macro F1 fold giữ lại, và loss + Macro F1 train đo cuối epoch."""
    stats = epoch_stats(log_history)
    fit = {round(e): (loss, f1) for e, loss, f1 in curves(log_history)["fit"]}
    if sorted(fit) != sorted(stats):
        raise ValueError(f"log needs fit_loss/fit_macro_f1 for every epoch (run with eval_train=true): "
                         f"fit epochs {sorted(fit)}, held-out epochs {sorted(stats)}")
    return {e: {**v, "fit_loss": fit[e][0], "fit_f1": fit[e][1]} for e, v in stats.items()}


def plot_curve(mean: dict[int, dict]):
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style

    apply_style()
    blue, pink = "#2a78d6", "#d55181"        # cặp màu tách bạch cho người mù màu
    epochs = list(mean)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, train_key, held_key in ((ax1, "fit_loss", "eval_loss"), (ax2, "fit_f1", "f1")):
        ax.errorbar(epochs, [mean[e][train_key] for e in epochs], yerr=[mean[e][f"{train_key}_sd"] for e in epochs],
                    color=blue, marker="s", capsize=3, label="Train")
        ax.errorbar(epochs, [mean[e][held_key] for e in epochs], yerr=[mean[e][f"{held_key}_sd"] for e in epochs],
                    color=pink, marker="o", capsize=3, label="Fold giữ lại")
        ax.set(xlabel="Epoch", xticks=epochs)
        ax.legend()
    ax1.set(ylabel="Loss (cross-entropy)", title="Loss")
    ax2.set(ylabel="Macro F1", title="Macro F1")
    fig.suptitle("PhoBERT, cấu hình đã chọn: trung bình 5 fold, đo cuối mỗi epoch khi dropout tắt")
    fig.tight_layout()
    return fig


def gap_markdown(mean: dict[int, dict]) -> list[str]:
    """Khoảng cách Macro F1 train − fold giữ lại ở mỗi epoch và thay đổi của fold giữ lại so với epoch trước."""
    lines = ["## Khoảng cách và thay đổi theo epoch (trung bình 5 fold)", "",
             "| Epoch | Macro F1 train - fold giữ lại | Đổi Macro F1 train | Đổi Macro F1 fold giữ lại "
             "| Đổi loss fold giữ lại |",
             "|---|---|---|---|---|"]
    prev = None
    for e, v in mean.items():
        step = ("| | | |" if prev is None else
                f"| {v['fit_f1'] - prev['fit_f1']:+.4f} | {v['f1'] - prev['f1']:+.4f} | "
                f"{v['eval_loss'] - prev['eval_loss']:+.4f} |")
        lines.append(f"| {e} | {v['fit_f1'] - v['f1']:+.4f} {step}")
        prev = v
    return lines


def curve_markdown(mean: dict[int, dict], stats: list[dict[int, dict]], rerun: np.ndarray, base: np.ndarray) -> str:
    """Bảng theo epoch, bảng so với lần CV gốc và nhận xét; mọi số tính từ tham số truyền vào."""
    first, last = min(mean), max(mean)
    prev = sorted(mean)[-2]
    lines = [f"# H6 (CV, có đường train): `{BASE}` chạy lại, trung bình 5 fold", "",
             "| Epoch | Loss train (± sd) | Loss fold giữ lại (± sd) | Macro F1 train (± sd) | Macro F1 fold giữ lại (± sd) "
             "| Loss Trainer ghi |",
             "|---|---|---|---|---|---|"]
    for e, v in mean.items():
        cells = " | ".join(f"{v[k]:.4f} ± {v[k + '_sd']:.4f}" for k in ("fit_loss", "eval_loss", "fit_f1", "f1"))
        lines.append(f"| {e} | {cells} | {v['train_loss']:.4f} |")
    lines += ["", "Hình vẽ loss và Macro F1 train đo ở cuối mỗi epoch trên toàn bộ phần train của fold khi dropout tắt, cùng "
              "cách đo với fold giữ lại. Cột \"Loss Trainer ghi\" là trung bình các mốc ghi log (mỗi 50 bước) trong epoch, "
              "đo khi dropout bật và trọng số còn đang đổi; chỉ để đối chiếu, không vẽ.", "",
              f"![Loss và Macro F1 theo epoch]({NAME}.png)", "", *gap_markdown(mean), "",
              *last_epochs_markdown(stats), "",
              "## So với lần CV gốc (Macro F1 fold giữ lại, epoch cuối, tính từ `oof.csv`)", "",
              "| Fold | Lần gốc | Chạy lại | Hiệu số |", "|---|---|---|---|"]
    lines += [f"| {k} | {b:.4f} | {r:.4f} | {r - b:+.4f} |" for k, (b, r) in enumerate(zip(base, rerun))]
    lines += [f"| Trung bình | {base.mean():.4f} | {rerun.mean():.4f} | {rerun.mean() - base.mean():+.4f} |",
              f"| Độ lệch chuẩn | {base.std(ddof=1):.4f} | {rerun.std(ddof=1):.4f} | |", "", "## Nhận xét", "",
              f"Khoảng cách Macro F1 giữa train và fold giữ lại là {mean[first]['fit_f1'] - mean[first]['f1']:+.4f} ở epoch "
              f"{first} và {mean[last]['fit_f1'] - mean[last]['f1']:+.4f} ở epoch {last}; ở epoch cuối Macro F1 train là "
              f"{mean[last]['fit_f1']:.4f}, fold giữ lại là {mean[last]['f1']:.4f}. Từ epoch {prev} sang epoch {last}, "
              f"Macro F1 train đổi {mean[last]['fit_f1'] - mean[prev]['fit_f1']:+.4f} còn fold giữ lại đổi "
              f"{mean[last]['f1'] - mean[prev]['f1']:+.4f}. Lần chạy lại chỉ để vẽ đường train: "
              f"số CV trích trong báo cáo vẫn là của lần gốc ({base.mean():.4f}), lần này lệch "
              f"{rerun.mean() - base.mean():+.4f}.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from src.data.split import load_data
    from src.viz.style import save_fig

    ap = argparse.ArgumentParser(description="Train and held-out curves (loss, Macro F1) from the 5-fold rerun.")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--base", default=BASE, help="original CV predictions to compare held-out scores with")
    ap.add_argument("--logs-dir", type=Path, default=CHECKPOINTS_DIR, help="folder holding <model>_f0..f4/train_log.json")
    ap.add_argument("--preds-dir", type=Path, default=PREDS_DIR, help="folder holding <model>_f0..f4/oof.csv")
    ap.add_argument("--base-preds-dir", type=Path, default=PREDS_DIR)
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    args = ap.parse_args(argv)

    train = load_data("train", splits_dir=args.splits_dir)             # chỉ train
    ids = train["recruitment_id"].astype(str)
    folds = train.set_index(ids)["fold"]
    logs = load_fold_logs(args.model, args.logs_dir)
    stats = [fold_stats(logs[k]["log_history"]) for k in range(N_FOLDS)]
    rerun = pd.concat([read_preds(fold_id(args.model, k), "oof", folds[folds == k].index, folds[folds == k],
                                  args.preds_dir) for k in range(N_FOLDS)], ignore_index=True)
    scores = fold_scores(rerun, train)["macro_f1"].to_numpy()
    for k in range(N_FOLDS):
        logged = {e: v["f1"] for e, v in stats[k].items()}
        if not check_last_epoch(logged, scores[k]):
            raise ValueError(f"fold {k}: log says {logged[max(logged)]:.4f} at the last epoch but oof.csv gives "
                             f"{scores[k]:.4f}")
    base = fold_scores(read_preds(args.base, "oof", ids, folds, args.base_preds_dir), train)["macro_f1"].to_numpy()

    mean = mean_over_folds(stats)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{NAME}.md").write_text(curve_markdown(mean, stats, scores, base), encoding="utf-8")
    save_fig(plot_curve(mean), f"{NAME}.png", figures_dir=args.out_dir, close=True)
    print(f"held-out Macro F1: rerun {scores.mean():.4f}, original {base.mean():.4f}; saved {NAME} to {args.out_dir}")


if __name__ == "__main__":
    main()
