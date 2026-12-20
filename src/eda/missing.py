"""EDA dữ liệu thiếu (#36, hình H2, mục 4.1 của báo cáo). Chỉ dùng train.

- Thiếu = ô "" sau làm sạch nền (`clean.py`). Giá trị như "Không yêu cầu", "Khác" là có điền, không tính thiếu.
- Heatmap 19 trường × 3 nhãn, trường xếp theo 4 nhóm khía cạnh TITLE, DESC, COMPANY, OTHER.
- Đối chiếu với nhãn khía cạnh: trống tên công ty ↔ company_aspect, trống lương tối thiểu ↔ other_aspect.
- Chỉ báo "đường tắt": LR chỉ dùng 19 cờ thiếu trường, CV 5-fold theo cột `fold` (chia theo cụm).
  Nếu chỉ riêng cờ thiếu đã cho Macro F1 cao thì mô hình đầy đủ có nguy cơ học đường tắt này.

    python -m src.eda.missing     # ghi H2_missing_heatmap.png, H2_missing.md, một dòng results.csv
"""
import csv
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import PredefinedSplit, cross_val_predict

from src.data.text import ASPECT_FIELDS, DEFAULT_ORDER, MARKERS
from src.viz.style import FIGURES_DIR, LABEL_ORDER, apply_style, save_fig

RESULTS_CSV = FIGURES_DIR.parent / "results.csv"
RUN_ID = "H2-missing-lr"
HYPOTHESIS = ("Cao hơn đoán lớp đa số rõ rệt, chủ yếu nhờ WARNING "
              "(WARNING được định nghĩa là thiếu thông tin); CLEAN và SEEDING khó tách bằng cờ thiếu")

# Thang tuần tự một sắc độ (xanh lam, nhạt → đậm), theo bảng màu tham chiếu của skill dataviz.
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
INK, INK_ON_DARK = "#1b1b1b", "#ffffff"


def missing_table(df: pd.DataFrame, fields=DEFAULT_ORDER) -> pd.DataFrame:
    """Tỷ lệ ô trống (0–1) của mỗi trường theo nhãn; hàng theo thứ tự `fields`, cột theo LABEL_ORDER."""
    empty = df[list(fields)].eq("")
    return empty.groupby(df["label"]).mean().T.reindex(columns=list(LABEL_ORDER))


def aspect_check(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Bảng chéo giữa việc trống một trường và nhãn khía cạnh tương ứng."""
    return {
        "company_name empty vs company_aspect":
            pd.crosstab(df["company_name"].eq("").map({True: "empty", False: "filled"}), df["company_aspect"]),
        "min_salary empty vs other_aspect":
            pd.crosstab(df["min_salary"].eq("").map({True: "empty", False: "filled"}), df["other_aspect"]),
    }


def shortcut_cv(df: pd.DataFrame, fields=DEFAULT_ORDER) -> dict:
    """LR chỉ dùng cờ thiếu trường; dự đoán out-of-fold theo cột `fold` có sẵn."""
    X = df[list(fields)].eq("").astype(int).to_numpy()
    y = df["label"].to_numpy()
    cv = PredefinedSplit(df["fold"].to_numpy())
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    pred = cross_val_predict(model, X, y, cv=cv)
    per_fold = [f1_score(y[df["fold"] == k], pred[df["fold"] == k], average="macro")
                for k in sorted(df["fold"].unique())]
    per_class = f1_score(y, pred, labels=list(LABEL_ORDER), average=None)
    majority = np.full_like(y, pd.Series(y).mode()[0])
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "fold_sd": float(np.std(per_fold)),
        "per_class": dict(zip(LABEL_ORDER, per_class)),
        "majority_macro_f1": f1_score(y, majority, average="macro"),
    }


def plot_heatmap(table: pd.DataFrame, n_by_label: pd.Series):
    """Heatmap % thiếu; vạch trắng tách 4 nhóm khía cạnh; số % ghi trong từng ô."""
    apply_style()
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

    # 2px khoảng trắng giữa các ô, vạch dày hơn giữa các nhóm khía cạnh.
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
    cbar.set_label("Tỷ lệ ô trống (%)")
    cbar.outline.set_visible(False)
    ax.set_title("H2. Tỷ lệ trường bị trống theo nhãn (train)", pad=14)
    fig.tight_layout()
    return fig


def _md_cell(value: object) -> str:
    if value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return ""
    return str(value)


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows = df.astype(object).to_numpy()
    lines += ["| " + " | ".join([_md_cell(i), *(_md_cell(v) for v in r)]) + " |" for i, r in zip(df.index, rows)]
    return "\n".join(lines) + "\n"


def append_result(res: dict, path: Path = RESULTS_CSV) -> bool:
    """Ghi một dòng vào results.csv; bỏ qua nếu hôm nay đã có dòng cùng mã."""
    today = date.today().isoformat()
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        header = rows[0].keys() if rows else None
    if any(r["ma"] == RUN_ID and r["ngay"] == today for r in rows):
        return False
    if header is None:
        with open(path, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
    pc = res["per_class"]
    row = {
        "ngay": today, "nguoi": "Phước", "ma": RUN_ID,
        "mo_ta": "LR (class_weight=balanced) chỉ dùng 19 cờ thiếu trường; chỉ báo đường tắt cho H2",
        "gia_thuyet": HYPOTHESIS, "phien_ban_du_lieu": "v2", "che_do": "cv",
        "macro_f1": f"{res['macro_f1']:.4f}", "ktc95": "", "delta_f1_p0": "",
        "f1_clean": f"{pc['clean']:.4f}", "f1_warning": f"{pc['warning']:.4f}", "f1_seeding": f"{pc['seeding']:.4f}",
        "ghi_chu": (f"Out-of-fold, cột fold của v2; sd giữa 5 fold {res['fold_sd']:.4f}; "
                    f"đoán lớp đa số {res['majority_macro_f1']:.4f}"),
    }
    with open(path, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=list(header), lineterminator="\n").writerow(row)
    return True


if __name__ == "__main__":
    from src.data.split import load_data

    train = load_data("train")
    table = missing_table(train)
    n_by_label = train["label"].value_counts()

    fig = plot_heatmap(table, n_by_label)
    png = save_fig(fig, "H2_missing_heatmap.png", close=True)

    shown = (table * 100).round(1)
    shown["all"] = (train[list(DEFAULT_ORDER)].eq("").mean() * 100).round(1)
    shown["warning - clean"] = (shown["warning"] - shown["clean"]).round(1)
    shown.index.name = "field (% empty)"
    res = shortcut_cv(train)

    text = ["# H2: missing fields by label (train, v2)\n\n",
            "Empty = cell is \"\" after base cleaning. Values such as \"Không yêu cầu\" count as filled.\n\n",
            md_table(shown)]
    for name, ct in aspect_check(train).items():
        ct.index.name = name
        text += ["\n", md_table(ct)]
    pc = res["per_class"]
    text.append(f"\nShortcut check: LR on the 19 missing-field flags only, out-of-fold over the 5 predefined folds: "
                f"Macro F1 = {res['macro_f1']:.3f} (fold sd {res['fold_sd']:.3f}); "
                f"F1 clean {pc['clean']:.3f}, warning {pc['warning']:.3f}, seeding {pc['seeding']:.3f}. "
                f"Majority-class baseline: {res['majority_macro_f1']:.3f}.\n")
    (FIGURES_DIR / "H2_missing.md").write_text("".join(text), encoding="utf-8")
    added = append_result(res)

    print("".join(text))
    print(f"Saved {png.name} and H2_missing.md to {FIGURES_DIR}")
    print("Appended a row to results.csv" if added else "results.csv already has today's row, not appended")
