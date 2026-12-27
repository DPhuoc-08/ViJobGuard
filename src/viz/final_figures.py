"""Vẽ lại các hình của Hiệp cho báo cáo cuối kỳ (#223): tiếng Việt, bỏ mã nội bộ.

Hình BC1 và BC2 trong `reports/progress1/figures/` và `reports/progress2/figures/` giữ nguyên.
Script chỉ đọc tập train (cho H2, H4, H7, H10), dự đoán validation đã lưu (cho H12 val) và
dự đoán test đã đóng băng từ `src.eval.lock` (cho H12 test); không huấn luyện hay mở test lại.

    python -m src.viz.final_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import FixedLocator, NullLocator

from src.data.load import LABELS
from src.data.text import ASPECT_FIELDS, MARKERS
from src.eda.correlation import numeric_data, spearman_matrix
from src.eda.descriptive import (CATEGORICAL, LOG_SCALE, NUMERIC, TOP_FIELDS, TOP_K,
                                 _bars, _int_hist, _log_hist, category_counts, numeric_frame)
from src.eda.missing import INK, INK_ON_DARK, SEQ_BLUE, missing_table
from src.eda.salary_jobtype import LOG_TICKS, TOP_JOBS, _vn, no_salary_rate, salary_frame, top_jobtype_shares
from src.eval.compare import aligned_labels
from src.eval.evaluate import K, confusion, macro_f1
from src.eval.test_report import aligned as aligned_test
from src.features.salary import add_salary_columns
from src.viz.style import LABEL_COLORS, LABEL_ORDER, apply_style, save_fig

OUT = Path("reports/final/figures")

MODEL_LABELS = {
    "b8_lr": "TF-IDF + LR",
    "svm": "TF-IDF + SVM",
    "phobert": "PhoBERT seed 42",
    "phobert_ens": "PhoBERT ensemble ba seed",
}
VAL_MODELS = ("b8_lr", "svm", "phobert", "phobert_ens")
UPPER_LABELS = [lab.upper() for lab in LABELS]

CORR_LABELS = {
    "min_age": "Tuổi tối thiểu",
    "max_age": "Tuổi tối đa",
    "vacancy": "Số lượng tuyển",
    "salary_lo": "Lương thấp",
    "salary_hi": "Lương cao",
    "body_words": "Số từ mô tả",
    "n_missing": "Số trường trống",
}


def vi_num(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def plot_h2(train: pd.DataFrame):
    apply_style()
    table = missing_table(train)
    n_by_label = train["label"].value_counts()
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    pct = table.to_numpy() * 100
    fig, ax = plt.subplots(figsize=(6.2, 8.2))
    im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.grid(False)

    ax.set_xticks(range(len(table.columns)),
                  [f"{lab.upper()}\n(n = {n_by_label[lab]:,})".replace(",", ".") for lab in table.columns])
    ax.set_yticks(range(len(table.index)), [f"{MARKERS[f]} ({f})" for f in table.index])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)

    for x in np.arange(-0.5, len(table.columns), 1):
        ax.axvline(x, color="white", lw=2)
    for y in np.arange(-0.5, len(table.index), 1):
        ax.axhline(y, color="white", lw=2)
    row = 0
    for group, fields in ASPECT_FIELDS.items():
        ax.axhline(row - 0.5, color="white", lw=6)
        ax.text(len(table.columns) - 0.35, row + (len(fields) - 1) / 2, group,
                va="center", ha="left", fontsize=9, color="#555555", fontweight="bold")
        row += len(fields)

    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            r, g, b = to_rgb(cmap(pct[i, j] / 100))
            dark = 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5
            ax.text(j, i, f"{pct[i, j]:.1f}".replace(".", ","), ha="center", va="center",
                    fontsize=9, color=INK_ON_DARK if dark else INK)

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.03, pad=0.03, aspect=30)
    cbar.set_label("Tỉ lệ ô trống (%)")
    cbar.outline.set_visible(False)
    ax.set_title("Tỉ lệ trường bị trống theo nhãn (tập huấn luyện)", pad=14)
    fig.tight_layout()
    return fig


def plot_h4(train: pd.DataFrame, k: int = TOP_JOBS):
    apply_style()
    df = salary_frame(train)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.5]})

    rate = no_salary_rate(df)
    data = [df.loc[(df["label"] == lab) & df["salary_mid"].notna(), "salary_mid"] for lab in LABEL_ORDER]
    box = ax_a.boxplot(data, widths=0.5, patch_artist=True,
                       medianprops={"color": "#1b1b1b", "lw": 1.5},
                       whiskerprops={"color": "#666666", "lw": 1}, capprops={"color": "#666666", "lw": 1},
                       flierprops={"marker": "o", "ms": 2, "mfc": "#999999", "mec": "none", "alpha": 0.5})
    for patch, lab in zip(box["boxes"], LABEL_ORDER):
        patch.set(facecolor=LABEL_COLORS[lab], alpha=0.35, edgecolor=LABEL_COLORS[lab], lw=1.2)
    ticks = [f"{lab.upper()}\n(có lương: {_vn(len(d), ',')})" for lab, d in zip(LABEL_ORDER, data)]
    ax_a.set_xticks(range(1, len(LABEL_ORDER) + 1), ticks)
    for i, lab in enumerate(LABEL_ORDER, start=1):
        ax_a.text(i, 1.02, f"không có lương\n{_vn(rate[lab], '.1f')}%", transform=ax_a.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=9, color=LABEL_COLORS[lab], fontweight="bold")
    ax_a.set_yscale("log")
    lo, hi = np.nanmin(df["salary_mid"]), np.nanmax(df["salary_mid"])
    shown = [t for t in LOG_TICKS if lo / 2 <= t <= hi * 2]
    ax_a.yaxis.set_major_locator(FixedLocator(shown))
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.set_yticklabels([_vn(t, "g") for t in shown])
    ax_a.set_ylabel("Lương trung điểm (triệu đồng/tháng, thang log)")
    ax_a.set_title("(a) Lương trung điểm theo nhãn", fontsize=11, pad=38)
    ax_a.grid(axis="x", visible=False)

    shares = top_jobtype_shares(df, k)
    y = np.arange(len(shares))[::-1]
    left = np.zeros(len(shares))
    for lab in LABEL_ORDER:
        vals = shares[lab].to_numpy()
        ax_b.barh(y, vals, left=left, color=LABEL_COLORS[lab], label=lab.upper(), height=0.7)
        for yi, l, v in zip(y, left, vals):
            if v >= 8:
                ax_b.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
        left += vals
    overall = df["label"].value_counts(normalize=True).reindex(LABEL_ORDER).cumsum()[:-1] * 100
    for x in overall:
        ax_b.axvline(x, color="#1b1b1b", lw=1, ls="--", alpha=0.7)
    names = [f"{name}  (n = {_vn(n, ',')})" for name, n in zip(shares.index, shares["posts"])]
    ax_b.set_yticks(y, names)
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Tỉ lệ nhãn trong ngành (%); vạch đứt = tỉ lệ chung của tập huấn luyện")
    ax_b.set_title(f"(b) {k} ngành nhiều tin nhất", fontsize=11)
    ax_b.grid(axis="y", visible=False)
    ax_b.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.06), frameon=False)

    fig.suptitle("Lương và ngành nghề theo nhãn (tập huấn luyện)")
    fig.tight_layout()
    return fig


def plot_h7(train: pd.DataFrame, k: int = TOP_K):
    apply_style()
    num = numeric_frame(train)
    n = len(train)
    fig, axes = plt.subplots(4, 3, figsize=(18, 20))
    axes = axes.ravel()
    letters = iter("abcdefghijkl")

    for ax, (c, (_, name)) in zip(axes, NUMERIC.items()):
        v = num[c]
        if c in LOG_SCALE:
            _log_hist(ax, v)
        else:
            _int_hist(ax, v, cap=30 if c == "vacancy" else None)
        med = v.median()
        ax.axvline(med, color=INK, lw=1.2)
        ax.text(med, 0.97, f" trung vị {_vn(med, 'g')}", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=9, color=INK)
        scale = ", thang log" if c in LOG_SCALE else ""
        ax.set_xlabel(f"{name}{scale}")
        ax.set_ylabel("Số tin")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"({next(letters)}) {c}: {_vn(int(v.notna().sum()), ',')} giá trị, "
                     f"thiếu {_vn(v.isna().mean() * 100, '.1f')}%", fontsize=11)

    panels = [(f, category_counts(train[f], f), f) for f in CATEGORICAL]
    for f in TOP_FIELDS:
        n_empty = int(train[f].fillna("").astype(str).str.strip().eq("").sum())
        panels.append((f, category_counts(train[f], k=k), f"{f}: {k} giá trị nhiều nhất (trống {_vn(n_empty, ',')})"))
    for ax, (_, counts, title) in zip(axes[len(NUMERIC):], panels):
        _bars(ax, counts, n)
        ax.set_title(f"({next(letters)}) {title}", fontsize=11)

    fig.suptitle(f"Phân bố theo từng thuộc tính (tập huấn luyện, {_vn(n, ',')} tin)", y=1.0)
    fig.tight_layout()
    return fig


def plot_h10(train: pd.DataFrame):
    apply_style()
    rho, _ = spearman_matrix(numeric_data(train))
    cols = list(rho.columns)
    labels = [CORR_LABELS.get(c, c) for c in cols]
    n = len(cols)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    data = rho.to_numpy(float).copy()
    data[np.triu_indices(n, k=1)] = np.nan
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), labels, rotation=35, ha="right")
    ax.set_yticks(range(n), labels)
    ax.grid(False)
    for i in range(n):
        for j in range(i + 1):
            v = rho.iloc[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color="#555555")
            else:
                ax.text(j, i, f"{v:.2f}".replace(".", ",").replace("-", "−"), ha="center", va="center",
                        fontsize=8, color="white" if abs(v) > 0.6 else "#1b1b1b")
    ax.set_title("Tương quan Spearman giữa 7 biến số (tập huấn luyện, theo từng cặp)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Hệ số tương quan Spearman ρ")
    fig.tight_layout()
    return fig


def plot_confusion_vi(y_true, preds: dict[str, np.ndarray]):
    apply_style()
    n_models = len(preds)
    cols = 2 if n_models == 4 else min(3, n_models)
    rows = -(-n_models // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.4 * rows), squeeze=False)
    for ax, (model_id, pred) in zip(axes.ravel(), preds.items()):
        counts = confusion(y_true, pred)
        shown = confusion(y_true, pred, normalize="true")
        im = ax.imshow(shown.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                v = shown.iat[i, j]
                ax.text(j, i, f"{counts.iat[i, j]}\n{v:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if v > 0.5 else "#222222")
        ax.set_xticks(range(K), UPPER_LABELS)
        ax.set_yticks(range(K), UPPER_LABELS)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.grid(False)
        name = MODEL_LABELS.get(model_id, model_id)
        ax.set_title(f"{name} (Macro F1 = {vi_num(macro_f1(y_true, pred))})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes.ravel()[n_models:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def main() -> None:
    from src.data.split import load_data
    from src.eval.lock import MANIFEST_PATH, read_test_labels, read_test_preds

    OUT.mkdir(parents=True, exist_ok=True)
    train = add_salary_columns(load_data("train"))
    val = load_data("val")

    figs = [
        ("H2_missing_heatmap.png", plot_h2(train)),
        ("H4_salary_jobtype.png", plot_h4(train)),
        ("H7_attribute_dist.png", plot_h7(train)),
        ("H10_correlation_heatmap.png", plot_h10(train)),
    ]

    val_preds = {m: aligned_labels(m, "val", val) for m in VAL_MODELS}
    figs.append(("H12_confusion.png", plot_confusion_vi(val["label"].to_numpy(), val_preds)))

    test_models = [m["model_id"] for m in yaml.safe_load(Path(MANIFEST_PATH).read_text(encoding="utf-8"))["models"]]
    test_truth = read_test_labels()
    test_preds = {m: aligned_test(test_truth, read_test_preds(m, "structured"), f"{m}/structured") for m in test_models}
    figs.append(("H12_confusion_test.png", plot_confusion_vi(test_truth["label"].to_numpy(), test_preds)))

    for fname, fig in figs:
        save_fig(fig, (OUT / fname).resolve(), close=True)
        print(f"wrote {OUT / fname}")


if __name__ == "__main__":
    main()
