"""Phân bố nhãn và mức mất cân bằng (#74, hình H8, mục 3.2 của báo cáo).

- Panel trái: % clean / warning / seeding theo từng tập train, val, test (v2).
- Tỉ số mất cân bằng = số tin của lớp nhiều nhất / lớp ít nhất, tính riêng từng tập.
- Panel phải: phân bố 4 nhãn khía cạnh (title, desc, company, other) trên train.

    python -m src.eda.label_dist     # ghi H8_label_dist.png, H8_label_dist.md
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.load import ASPECT_COLS
from src.eda.missing import md_table
from src.viz.style import FIGURES_DIR, LABEL_COLORS, LABEL_ORDER, apply_style, save_fig

SPLITS = ("train", "val", "test")
ASPECT_ORDER = ("negative", "neutral", "positive", "not_mentioned")
ASPECT_COLORS = {"negative": "#d55181", "neutral": "#b9b8b1", "positive": "#2a78d6", "not_mentioned": "#e4e3dd"}
NOTES = (
    "- Cả ba tập có cùng thứ tự CLEAN > WARNING > SEEDING (train 43,3% / 32,8% / 23,9%), tỉ số lớp nhiều nhất / "
    "ít nhất chỉ 1,81–1,87 và gần như giống nhau giữa train, val và test, nên dữ liệu mất cân bằng nhẹ và tỉ lệ "
    "nhãn được giữ đều khi chia tập.\n"
    "- Mức này không cần lấy mẫu lại, nhưng một mô hình đoán toàn bộ là CLEAN vẫn đúng khoảng 43–45% số tin "
    "trong khi Macro F1 chỉ 0,20 (B8), nên nhóm đánh giá bằng Macro F1 và thử `class_weight=\"balanced\"`; "
    "ở B8, cách này làm F1 SEEDING trên CV tăng từ 0,526 lên 0,578.\n"
    "- Ở nhãn khía cạnh, 12,9% tin train không nhắc đến công ty (`company_aspect = not_mentioned`), và 70,5% "
    "trong số đó là WARNING, khớp với định nghĩa WARNING là tin thiếu thông tin.\n"
)


def label_table(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Số tin mỗi nhãn theo tập (hàng: tập, cột: nhãn theo LABEL_ORDER)."""
    counts = pd.DataFrame({s: df["label"].value_counts() for s, df in splits.items()}).T
    return counts.reindex(columns=list(LABEL_ORDER)).fillna(0).astype(int)   # nhãn không có trong tập → 0


def imbalance_ratio(counts: pd.DataFrame) -> pd.Series:
    """Lớp nhiều nhất / lớp ít nhất, cho từng hàng."""
    return counts.max(axis=1) / counts.min(axis=1)


def aspect_table(df: pd.DataFrame) -> pd.DataFrame:
    """% từng giá trị của 4 cột nhãn khía cạnh (hàng: cột khía cạnh, cột: ASPECT_ORDER)."""
    shares = pd.DataFrame({c: df[c].value_counts(normalize=True) for c in ASPECT_COLS}).T
    return shares.reindex(columns=list(ASPECT_ORDER)).fillna(0) * 100   # giá trị không xuất hiện → 0


def plot_label_dist(counts: pd.DataFrame, aspects: pd.DataFrame):
    """H8: cột % nhãn theo tập (trái), thanh 100% nhãn khía cạnh trên train (phải)."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})

    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    ratio = imbalance_ratio(counts)
    x = np.arange(len(counts))
    width = 0.26
    for k, lab in enumerate(LABEL_ORDER):
        bars = ax1.bar(x + (k - 1) * width, pct[lab], width * 0.92, color=LABEL_COLORS[lab], label=lab.upper())
        for b, v in zip(bars, pct[lab]):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}".replace(".", ","),
                     ha="center", va="bottom", fontsize=8.5)
    ticks = [f"{s}\n(n = {counts.loc[s].sum():,})".replace(",", ".") + f"\nlớn/nhỏ = {ratio[s]:.2f}".replace(".", ",")
             for s in counts.index]
    ax1.set_xticks(x, ticks)
    ax1.set_ylabel("Tỉ lệ tin trong tập (%)")
    ax1.set_ylim(0, pct.to_numpy().max() * 1.25)
    ax1.grid(axis="x", visible=False)
    ax1.legend(ncols=3, loc="upper right", frameon=False)
    ax1.set_title("Nhãn theo tập", fontsize=11)

    left = np.zeros(len(aspects))
    y = np.arange(len(aspects))[::-1]
    for val in ASPECT_ORDER:
        w = aspects[val].to_numpy()
        ax2.barh(y, w, left=left, height=0.6, color=ASPECT_COLORS[val], edgecolor="white", lw=1.5,
                 label=val, hatch="///" if val == "not_mentioned" else None)
        for yi, li, wi in zip(y, left, w):
            if wi >= 6:
                dark = val in ("negative", "positive")
                ax2.text(li + wi / 2, yi, f"{wi:.0f}%", ha="center", va="center", fontsize=8.5,
                         color="white" if dark else "#1b1b1b")
        left += w
    ax2.set_yticks(y, [c.replace("_aspect", "") for c in aspects.index])
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Tỉ lệ tin train (%)")
    ax2.grid(axis="y", visible=False)
    ax2.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=9)
    ax2.set_title("Nhãn khía cạnh (train)", fontsize=11)

    fig.suptitle("H8. Phân bố nhãn và mức mất cân bằng")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    from src.data.split import VERSION, load_data

    splits = {s: load_data(s) for s in SPLITS}
    counts = label_table(splits)
    aspects = aspect_table(splits["train"])
    png = save_fig(plot_label_dist(counts, aspects), "H8_label_dist.png", close=True)

    table = counts.copy()
    table["total"] = counts.sum(axis=1)
    table["max / min"] = imbalance_ratio(counts).round(2)
    table.index.name = "split"
    asp = aspects.round(1)
    asp.index.name = "% of train posts"
    text = [f"# H8: label distribution and imbalance ({VERSION})\n\n", md_table(table), "\n", md_table(asp),
            "\n## Nhận xét\n\n", NOTES]
    (FIGURES_DIR / "H8_label_dist.md").write_text("".join(text), encoding="utf-8")
    print("".join(text))
    print(f"Saved {png.name} and H8_label_dist.md to {FIGURES_DIR}")
