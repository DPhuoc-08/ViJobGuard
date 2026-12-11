"""Bảng và hình cho phần kết quả RQ1 (#133): PhoBERT so với TF-IDF + LR (B8). Chỉ đọc file đã có, không huấn luyện.

Đầu vào: preds/{b8_lr,phobert_lr3e5}/oof.csv, preds/{b8_lr,phobert_ens}/val.csv, nhãn của v2 (train, val), và
train_log.json của 5 fold cấu hình đã chọn (output kernel Kaggle vijobguard-phobert-cv, không commit).

Đầu ra trong reports/progress2/figures/:
    B19_phobert_rq1.md          hiệu số CV từng fold và từng lớp, hiệu số val (paired bootstrap), ma trận nhầm lẫn
    B19_phobert_confusion.png   ma trận nhầm lẫn val của hai mô hình
    H6_phobert_loss_cv.md/.png  loss và Macro F1 theo epoch, trung bình 5 fold của cấu hình đã chọn

    python -m src.eval.phobert_rq1 --logs-dir <thư mục chứa phobert_lr3e5_f0..f4> [--splits-dir data/splits/v2]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.data.load import LABELS
from src.eval.compare import OUT_DIR, aligned_labels, plot_confusion_grid
from src.eval.evaluate import bootstrap_ci, confusion, f1_per_class, macro_f1, paired_bootstrap

BASE, CV_MODEL, VAL_MODEL = "b8_lr", "phobert_lr3e5", "phobert_ens"
TABLE_NAME = "B19_phobert_rq1.md"
CONFUSION_NAME = "B19_phobert_confusion.png"
LOSS_NAME = "H6_phobert_loss_cv"
FOLDS = range(5)
SEEDS = (42, 43, 44)
LOW_LR_MODEL = "phobert_lr2e5"
TITLES = {BASE: "TF-IDF + LR", VAL_MODEL: "PhoBERT (gộp 3 seed)"}       # tên trên hình, không dùng mã nội bộ
NOTES = (
    "PhoBERT có Macro F1 cao hơn ở cả năm fold khi cross-validation. Trên val, kết quả phụ thuộc hạt giống và cách "
    "gộp: KTC của hiệu số không chứa 0 với hạt giống 42 nhưng chứa 0 với hạt giống 43, 44 và mô hình gộp. PhoBERT gộp "
    "nhận ra WARNING ít tin hơn, nên bước phân tích lỗi cần xem riêng lớp này."
)
LOSS_NOTES = (
    "Loss huấn luyện giảm đều, còn loss giữ lại ở epoch cuối tăng ở phần lớn fold trong khi Macro F1 vẫn tăng ở mọi "
    "fold (bảng trên). Hai dấu hiệu ngược chiều nên chưa kết luận được huấn luyện thêm có lợi hay hại; xác suất nên "
    "được hiệu chuẩn."
)


def epoch_stats(log_history: list[dict]) -> dict[int, dict]:
    """Mỗi epoch: loss huấn luyện (trung bình các mốc ghi log rơi vào epoch đó), loss và Macro F1 của fold giữ lại."""
    out = {}
    for h in log_history:
        if "eval_loss" in h:
            e = round(h["epoch"])
            train = [t["loss"] for t in log_history if "loss" in t and e - 1 < t["epoch"] <= e]
            out[e] = {"train_loss": float(np.mean(train)), "eval_loss": h["eval_loss"], "f1": h["eval_macro_f1"]}
    return out


def mean_over_folds(stats: list[dict[int, dict]]) -> dict[int, dict]:
    """Trung bình giữa các fold theo từng epoch; Macro F1 và loss giữ lại kèm độ lệch chuẩn (ddof=1)."""
    epochs = sorted(stats[0])
    if any(sorted(s) != epochs for s in stats):
        raise ValueError("folds do not have the same epochs")
    out = {}
    for e in epochs:
        col = {k: np.array([s[e][k] for s in stats]) for k in stats[0][e]}    # train_loss, eval_loss, f1 (+ fit_*)
        out[e] = {k: float(v.mean()) for k, v in col.items()}
        out[e].update({f"{k}_sd": float(v.std(ddof=1)) for k, v in col.items()})
    return out


def fold_scores(y, pred, fold) -> tuple[np.ndarray, dict[str, float]]:
    """Macro F1 từng fold và F1 từng lớp trung bình qua fold."""
    folds = sorted(set(fold))
    macro = np.array([macro_f1(y[fold == f], pred[fold == f]) for f in folds])
    per = [f1_per_class(y[fold == f], pred[fold == f]) for f in folds]
    return macro, {lab: float(np.mean([p[lab] for p in per])) for lab in LABELS}


def cv_markdown(y, fold, base_pred, model_pred) -> list[str]:
    base, base_cls = fold_scores(y, base_pred, fold)
    model, model_cls = fold_scores(y, model_pred, fold)
    delta = model - base
    lines = ["## CV: Macro F1 từng fold", "",
             f"| Fold | `{BASE}` | `{CV_MODEL}` | Hiệu số (PhoBERT - LR) |", "|---|---|---|---|"]
    lines += [f"| {i} | {b:.4f} | {m:.4f} | {m - b:+.4f} |" for i, (b, m) in enumerate(zip(base, model))]
    lines += [f"| Trung bình | {base.mean():.4f} | {model.mean():.4f} | {delta.mean():+.4f} |",
              f"| Độ lệch chuẩn | {base.std(ddof=1):.4f} | {model.std(ddof=1):.4f} | {delta.std(ddof=1):.4f} |",
              "", f"Số fold PhoBERT cao hơn: {int((delta > 0).sum())}/{len(delta)}.", "",
              "## CV: F1 từng lớp (trung bình qua fold)", "",
              f"| Lớp | `{BASE}` | `{CV_MODEL}` | Hiệu số |", "|---|---|---|---|"]
    lines += [f"| {lab} | {base_cls[lab]:.4f} | {model_cls[lab]:.4f} | {model_cls[lab] - base_cls[lab]:+.4f} |"
              for lab in LABELS]
    return lines


def seed_markdown(y, base_pred, preds: dict[int, np.ndarray]) -> list[str]:
    """Từng hạt giống trên val: Macro F1 và hiệu số so với gốc, kèm KTC bootstrap theo tin; trung bình và sd (ddof=1)."""
    scores = np.array([macro_f1(y, p) for p in preds.values()])
    lines = ["## Val: từng hạt giống so với gốc", "",
             "| Hạt giống | Macro F1 val | KTC 95% dưới | KTC 95% trên | Hiệu số so với gốc | Hiệu số: dưới | Hiệu số: trên |",
             "|---|---|---|---|---|---|---|"]
    for seed, pred in preds.items():
        lo, hi = bootstrap_ci(y, pred)
        r = paired_bootstrap(y, base_pred, pred)
        lines.append(f"| {seed} | {macro_f1(y, pred):.4f} | {lo:.4f} | {hi:.4f} | {r['delta']:+.4f} | "
                     f"{r['ci_low']:+.4f} | {r['ci_high']:+.4f} |")
    return lines + ["", "| Qua ba hạt giống | Macro F1 val |", "|---|---|", f"| Trung bình | {scores.mean():.4f} |",
                    f"| Độ lệch chuẩn | {scores.std(ddof=1):.4f} |"]


def lr_markdown(y, fold, low_pred, high_pred) -> list[str]:
    """Hai tốc độ học của PhoBERT, so theo từng fold (cùng tin)."""
    low, _ = fold_scores(y, low_pred, fold)
    high, _ = fold_scores(y, high_pred, fold)
    delta = high - low
    lines = ["## CV: hai tốc độ học của PhoBERT theo từng fold", "",
             "| Fold | lr 2e-5 | lr 3e-5 | Hiệu số |", "|---|---|---|---|"]
    lines += [f"| {i} | {a:.4f} | {b:.4f} | {b - a:+.4f} |" for i, (a, b) in enumerate(zip(low, high))]
    lines += [f"| Trung bình | {low.mean():.4f} | {high.mean():.4f} | {delta.mean():+.4f} |",
              f"| Độ lệch chuẩn | {low.std(ddof=1):.4f} | {high.std(ddof=1):.4f} | {delta.std(ddof=1):.4f} |",
              "", f"Số fold lr 3e-5 cao hơn: {int((delta > 0).sum())}/{len(delta)}."]
    return lines


def last_epochs_markdown(stats: list[dict[int, dict]]) -> list[str]:
    """Loss và Macro F1 của fold giữ lại: hai epoch cuối, so trong từng fold."""
    prev, last = sorted(stats[0])[-2:]
    loss = np.array([s[last]["eval_loss"] - s[prev]["eval_loss"] for s in stats])
    f1 = np.array([s[last]["f1"] - s[prev]["f1"] for s in stats])
    lines = [f"## Thay đổi từ epoch {prev} sang epoch {last} trong từng fold", "",
             "| Fold | Đổi loss giữ lại | Đổi Macro F1 |", "|---|---|---|"]
    lines += [f"| {i} | {a:+.4f} | {b:+.4f} |" for i, (a, b) in enumerate(zip(loss, f1))]
    lines += [f"| Trung bình | {loss.mean():+.4f} | {f1.mean():+.4f} |", "",
              f"Số fold loss tăng: {int((loss > 0).sum())}/{len(loss)}; số fold Macro F1 tăng: "
              f"{int((f1 > 0).sum())}/{len(f1)}."]
    return lines


def val_markdown(y, preds: dict[str, np.ndarray]) -> list[str]:
    r = paired_bootstrap(y, preds[BASE], preds[VAL_MODEL])
    lines = ["## Val: hiệu số Macro F1 (paired bootstrap theo tin)", "",
             "| Hiệu số | Giá trị | KTC 95% dưới | KTC 95% trên |", "|---|---|---|---|",
             f"| `{VAL_MODEL}` - `{BASE}` | {r['delta']:+.4f} | {r['ci_low']:+.4f} | {r['ci_high']:+.4f} |", "",
             "## Val: ma trận nhầm lẫn", "",
             "Hàng là nhãn thật, cột là nhãn dự đoán; mỗi ô: số tin (tỉ lệ theo hàng).", "",
             "| Mô hình, nhãn thật | " + " | ".join(f"đoán {lab}" for lab in LABELS) + " |",
             "|---|" + "---|" * len(LABELS)]
    for name, pred in preds.items():
        counts, share = confusion(y, pred), confusion(y, pred, normalize="true")
        for lab in LABELS:
            cells = " | ".join(f"{int(counts.loc[lab, c])} ({share.loc[lab, c]:.1%})" for c in LABELS)
            lines.append(f"| `{name}`, {lab} | {cells} |")
    return lines + ["", f"![Ma trận nhầm lẫn]({CONFUSION_NAME})"]


def loss_markdown(mean: dict[int, dict], stats: list[dict[int, dict]]) -> str:
    lines = [f"# H6 (CV): loss và Macro F1 theo epoch, `{CV_MODEL}`, trung bình 5 fold", "",
             "| Epoch | Loss huấn luyện | Loss fold giữ lại (± sd) | Macro F1 fold giữ lại (± sd) |", "|---|---|---|---|"]
    lines += [f"| {e} | {v['train_loss']:.4f} | {v['eval_loss']:.4f} ± {v['eval_loss_sd']:.4f} | "
              f"{v['f1']:.4f} ± {v['f1_sd']:.4f} |" for e, v in mean.items()]
    lines += ["", "Loss huấn luyện của một epoch là trung bình các mốc ghi log (mỗi 50 bước) rơi vào epoch đó, nên là giá "
              "trị gần đúng. Nguồn: `train_log.json` của 5 fold (output kernel Kaggle, không commit).", "",
              f"![Loss theo epoch]({LOSS_NAME}.png)", "", *last_epochs_markdown(stats), "", "## Nhận xét", "", LOSS_NOTES, ""]
    return "\n".join(lines)


def plot_loss_cv(mean: dict[int, dict]):
    import matplotlib.pyplot as plt

    from src.viz.style import apply_style

    apply_style()
    blue, pink = "#2a78d6", "#d55181"        # cặp màu tách bạch cho người mù màu
    epochs = list(mean)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, [mean[e]["train_loss"] for e in epochs], color=blue, marker="s", label="Huấn luyện")
    ax1.errorbar(epochs, [mean[e]["eval_loss"] for e in epochs], yerr=[mean[e]["eval_loss_sd"] for e in epochs],
                 color=pink, marker="o", capsize=3, label="Fold giữ lại")
    ax2.errorbar(epochs, [mean[e]["f1"] for e in epochs], yerr=[mean[e]["f1_sd"] for e in epochs],
                 color=pink, marker="o", capsize=3)
    ax1.set(xlabel="Epoch", ylabel="Loss (cross-entropy)", title="Loss", xticks=epochs)
    ax2.set(xlabel="Epoch", ylabel="Macro F1", title="Macro F1 trên fold giữ lại", xticks=epochs)
    ax1.legend()
    fig.suptitle("PhoBERT, cấu hình đã chọn: trung bình 5 fold (thanh dọc: độ lệch chuẩn)")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> None:
    from src.data.split import load_data
    from src.viz.style import save_fig

    ap = argparse.ArgumentParser(description="RQ1 tables and figures from existing predictions and training logs.")
    ap.add_argument("--logs-dir", type=Path, required=True, help=f"folder holding {CV_MODEL}_f0..f4/train_log.json")
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    train = load_data("train", splits_dir=args.splits_dir)
    val = load_data("val", splits_dir=args.splits_dir)
    y_val = val["label"].to_numpy()
    val_preds = {m: aligned_labels(m, "val", val) for m in (BASE, VAL_MODEL)}

    lines = ["# B19 (RQ1): PhoBERT so với TF-IDF + LR", "",
             f"Sinh bởi `python -m src.eval.phobert_rq1` từ `preds/` (CV: `{CV_MODEL}`; val: `{VAL_MODEL}`, trung bình "
             f"xác suất ba seed; gốc so sánh: `{BASE}`). Không huấn luyện lại, không chọn gì trên val.", ""]
    lines += cv_markdown(train["label"].to_numpy(), train["fold"].to_numpy(),
                         aligned_labels(BASE, "oof", train), aligned_labels(CV_MODEL, "oof", train))
    lines += [""] + lr_markdown(train["label"].to_numpy(), train["fold"].to_numpy(),
                              aligned_labels(LOW_LR_MODEL, "oof", train), aligned_labels(CV_MODEL, "oof", train))
    lines += [""] + seed_markdown(y_val, val_preds[BASE], {s: aligned_labels(f"phobert_s{s}", "val", val) for s in SEEDS})
    lines += [""] + val_markdown(y_val, val_preds)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lines += ["", "## Nhận xét", "", NOTES]
    (args.out_dir / TABLE_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_fig(plot_confusion_grid(y_val, {TITLES[m]: p for m, p in val_preds.items()}), CONFUSION_NAME,
             figures_dir=args.out_dir, close=True)

    logs = [json.loads((args.logs_dir / f"{CV_MODEL}_f{f}" / "train_log.json").read_text(encoding="utf-8"))
            for f in FOLDS]
    stats = [epoch_stats(log["log_history"]) for log in logs]
    mean = mean_over_folds(stats)
    (args.out_dir / f"{LOSS_NAME}.md").write_text(loss_markdown(mean, stats), encoding="utf-8")
    save_fig(plot_loss_cv(mean), f"{LOSS_NAME}.png", figures_dir=args.out_dir, close=True)
    print(f"Saved RQ1 tables and figures to {args.out_dir}")


if __name__ == "__main__":
    main()
