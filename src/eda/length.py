"""EDA độ dài văn bản cho PhoBERT (#28, hình H3, bảng B4, mục 4.2 của báo cáo). Chỉ dùng train.

Trả lời câu hỏi: cắt ở 256 token thì mất những gì.
- Số từ = số từ sau khi tách từ (VnCoreNLP), không tính dấu phân cách </s>.
- Số token = số token PhoBERT trước khi cắt, gồm <s>, </s> và 18 dấu phân cách.
- Khi cắt ở 256, chỉ 255 token đầu (vị trí 0..254) được giữ, rồi thêm </s>. Một trường
  "mất hẳn" nếu token đầu của nó nằm từ vị trí 255 trở đi, "bị cắt" nếu không giữ được trọn.

    python -m src.eda.length     # ghi H3_length_by_label.png, B4_truncation.md
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.text import ASPECT_FIELDS, DEFAULT_ORDER
from src.eda.missing import md_table
from src.models.phobert_data import MAX_LEN, get_tokenizer, phobert_texts
from src.viz.style import FIGURES_DIR, LABEL_COLORS, LABEL_ORDER, apply_style, save_fig


THRESHOLDS = (128, 256, 384, 512)
NOTES = (
    "- Ở mốc 256 token, 41,8% tin train bị cắt, và tỷ lệ này khác nhau rõ theo nhãn: CLEAN 30,8%, "
    "WARNING 45,5%, SEEDING 56,9% (trung vị số token lần lượt 219, 243, 270).\n"
    "- Vì văn bản ghép theo thứ tự TITLE → DESC → COMPANY → OTHER, phần bị mất luôn nằm ở cuối: "
    "TITLE và DESC không bao giờ mất hẳn, nhưng 18,9% tin mất hẳn nhóm COMPANY và 26,3% mất hẳn nhóm OTHER "
    "(lương, tuổi); với nhóm OTHER, WARNING (32,2%) và SEEDING (35,0%) mất nhiều gần gấp đôi CLEAN (17,0%).\n"
    "- Đây lại là các trường giúp nhận ra WARNING (theo H2, WARNING trống tên công ty 29,1% và trống lương "
    "tối thiểu 28,9%, so với 4,8% và 5,5% ở CLEAN), nên ở Tuần 7 cần thử đưa COMPANY và OTHER lên trước DESC, "
    "hoặc chỉ cắt bớt phần mô tả, rồi so Macro F1 với cách cắt hiện tại.\n"
)


def field_spans(ids: list[int], sep_id: int) -> list[tuple[int, int]]:
    """(vị trí token đầu, vị trí </s> đóng) của từng trường, theo thứ tự ghép."""
    seps = [i for i, t in enumerate(ids) if t == sep_id]
    starts = [1] + [s + 1 for s in seps[:-1]]
    return list(zip(starts, seps))


def truncation_flags(ids: list[int], sep_id: int, max_len: int = MAX_LEN) -> tuple[list[bool], list[bool]]:
    """Với mỗi trường: (mất hẳn, bị cắt) khi cắt ở max_len."""
    kept = max_len - 1
    spans = field_spans(ids, sep_id)
    return [start >= kept for start, _ in spans], [sep > kept for _, sep in spans]


def length_frame(texts: pd.Series, labels) -> tuple[pd.DataFrame, list[list[int]]]:
    """Bảng số từ, số token theo từng tin, kèm token id để tìm vị trí các trường."""
    ids = get_tokenizer()(list(texts))["input_ids"]
    df = pd.DataFrame({
        "label": list(labels),
        "words": [len(t.split()) - t.count("</s>") for t in texts],
        "tokens": [len(x) for x in ids],
    })
    return df, ids


def over_table(df: pd.DataFrame, thresholds=THRESHOLDS) -> pd.DataFrame:
    """% tin có số token vượt từng mốc, theo nhãn và toàn bộ."""
    rows = {}
    for k in thresholds:
        over = df["tokens"] > k
        rows[f"> {k}"] = over.groupby(df["label"]).mean().reindex(LABEL_ORDER).tolist() + [over.mean()]
    return (pd.DataFrame(rows, index=[*LABEL_ORDER, "all"]).T * 100).round(1)


def group_table(df: pd.DataFrame, ids: list[list[int]], sep_id: int, max_len: int = MAX_LEN) -> pd.DataFrame:
    """% tin mất hẳn / bị cắt từng nhóm trường TITLE, DESC, COMPANY, OTHER, theo nhãn."""
    flags = [truncation_flags(x, sep_id, max_len) for x in ids]
    lost = np.array([f[0] for f in flags])
    cut = np.array([f[1] for f in flags])
    idx = {f: i for i, f in enumerate(DEFAULT_ORDER)}
    rows = {}
    for group, fields in ASPECT_FIELDS.items():
        for name, flag in (("fully lost", lost[:, idx[fields[0]]]), ("cut", cut[:, idx[fields[-1]]])):
            s = pd.Series(flag)
            rows[f"{group} {name}"] = s.groupby(df["label"]).mean().reindex(LABEL_ORDER).tolist() + [s.mean()]
    return (pd.DataFrame(rows, index=[*LABEL_ORDER, "all"]).T * 100).round(1)


def plot_lengths(df: pd.DataFrame, max_len: int = MAX_LEN):
    """H3: hai biểu đồ hộp (số từ, số token) theo nhãn, chung trục y, vạch đứt ở max_len."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    n = df["label"].value_counts()
    ticks = [f"{lab.upper()}\n(n = {n[lab]:,})".replace(",", ".") for lab in LABEL_ORDER]
    for ax, col, title in zip(axes, ("words", "tokens"), ("Số từ (sau tách từ)", "Số token PhoBERT (trước khi cắt)")):
        data = [df.loc[df["label"] == lab, col] for lab in LABEL_ORDER]
        box = ax.boxplot(data, widths=0.5, patch_artist=True,
                         medianprops={"color": "#1b1b1b", "lw": 1.5},
                         whiskerprops={"color": "#666666", "lw": 1}, capprops={"color": "#666666", "lw": 1},
                         flierprops={"marker": "o", "ms": 2, "mfc": "#999999", "mec": "none", "alpha": 0.5})
        for patch, lab in zip(box["boxes"], LABEL_ORDER):
            patch.set(facecolor=LABEL_COLORS[lab], alpha=0.35, edgecolor=LABEL_COLORS[lab], lw=1.2)
        ax.set_xticks(range(1, len(LABEL_ORDER) + 1), ticks)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[1].axhline(max_len, color="#1b1b1b", lw=1, ls="--")
    axes[1].text(1.01, max_len, f"giới hạn\n{max_len}", transform=axes[1].get_yaxis_transform(),
                 ha="left", va="center", fontsize=9)   # đặt ngoài khung để không đè lên hộp
    axes[0].set_ylabel("Độ dài mỗi tin")
    fig.suptitle("H3. Độ dài văn bản theo nhãn (train)")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    from src.data.split import VERSION, load_data

    train = load_data("train")
    df, ids = length_frame(phobert_texts(train), train["label"])
    png = save_fig(plot_lengths(df), "H3_length_by_label.png", close=True)

    median = df.groupby("label")[["words", "tokens"]].median().reindex(LABEL_ORDER).T.astype(int)
    median.index.name = "median"
    over = over_table(df)
    over.index.name = "% of posts over"
    groups = group_table(df, ids, get_tokenizer().sep_token_id)
    groups.index.name = f"% of posts at {MAX_LEN}"

    text = [f"# B4: PhoBERT input length and truncation (train, {VERSION})\n\n",
            "Words = words after VnCoreNLP segmentation, separators excluded. Tokens = PhoBERT tokens "
            "before truncation, including `<s>`, `</s>` and the 18 field separators.\n\n",
            md_table(median), "\n", md_table(over), "\n",
            f"At {MAX_LEN} tokens only the first {MAX_LEN - 1} are kept, then `</s>` is added. A group is "
            f"*fully lost* when its first field starts at position {MAX_LEN - 1} or later, "
            "and *cut* when its last field does not fit.\n\n",
            md_table(groups), "\n## Nhận xét\n\n", NOTES]
    (FIGURES_DIR / "B4_truncation.md").write_text("".join(text), encoding="utf-8")
    print("".join(text))
    print(f"Saved {png.name} and B4_truncation.md to {FIGURES_DIR}")
