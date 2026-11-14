"""B15 + H9: độ dài câu, tỉ lệ loại ký tự và nhiễu trong văn bản (#76, mục 3.5.1 của báo cáo). Chỉ dùng train.

- Độ dài câu: trên trường `body` (đã làm sạch nền, còn xuống dòng). Tách câu ở mỗi xuống dòng và sau
  . ! ? … ; khi theo sau là khoảng trắng; bỏ đoạn không có chữ cái (dòng trang trí "-----", "***").
  Số từ = số đoạn tách theo khoảng trắng. Hạn chế: viết tắt có dấu chấm ("TP. HCM") bị tách thành hai câu.
- Loại ký tự: trên nội dung của `text_base` (làm sạch nền, còn chữ hoa và emoji), dựng lại bằng
  build_texts(markers=False, empty="") để tên trường và "(trống)" không lẫn vào, và bỏ mã che ẩn danh
  (<XXX>, 09XXXXXX08) vì chúng chứa chữ X hoa và chữ số. Tỉ lệ tính trên ký tự khác khoảng trắng, mỗi tin
  một tỉ lệ rồi lấy trung bình theo nhãn. Dấu câu = nhóm Unicode P*; ký tự đặc biệt = nhóm S* (+ = < > ₫ ▪ ...)
  trừ emoji; chữ hoa gồm cả chữ kiểu 𝐊.
- Nhiễu: % tin có thẻ HTML (trên text_orig), URL (không tính email), emoji, chữ kiểu 𝐊, chưa ở dạng NFC.
  Đối chiếu với P2 (findings.md) bằng cách chạy cùng các hàm trên toàn bộ dữ liệu thô (load_all).

    python -m src.eda.text_noise     # ghi H9_sentence_noise.png, B15_text_noise.md
"""
import re
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.clean import BLOCK_TAG_RE, EMOJI_RE, INLINE_TAG_RE, STYLED_RE
from src.data.text import build_texts
from src.eda.missing import md_table
from src.viz.style import FIGURES_DIR, LABEL_COLORS, LABEL_ORDER, apply_style, save_fig

SENT_SPLIT_RE = re.compile(r"(?<=[.!?…;])\s+|\n")
LETTER_RE = re.compile(r"[^\W\d_]")
MASK_RE = re.compile(r"<XXX>|<PHONE_NUMBER>|\d{2}X{4,}\d{2}")
URL_RE = re.compile(r"(?:https?://|www\.)\S+|(?<![@\w.-])[\w-]+(?:\.[\w-]+)*\.(?:com|vn|net|org|me|info|biz)\b",
                    re.IGNORECASE)
CHAR_TYPES = ("digit", "punctuation", "special", "emoji", "upper")
NOISE = ("html", "url", "emoji", "styled", "not_nfc")
P2_COUNTS = {"html": 11329, "emoji": 3979, "styled": 297, "not_nfc": 38}   # findings.md, mục P2 (URL chưa đếm)
NOTES = (
    "- Tin WARNING và SEEDING dài hơn CLEAN vì có nhiều câu hơn, không phải vì câu dài hơn: phần mô tả có trung vị "
    "10 câu ở CLEAN, 12 ở WARNING, 16 ở SEEDING, trong khi số từ mỗi câu gần như bằng nhau ở cả ba nhãn "
    "(trung vị 8, trung bình 9,2–9,4); vậy độ dài tài liệu ở H3 đến từ số ý được liệt kê.\n"
    "- Tỉ lệ từng loại ký tự chênh nhau ít (dưới 1,5 điểm phần trăm): WARNING ít chữ số hơn (6,4% so với 7,5% ở "
    "CLEAN), có thể do hay thiếu lương và tuổi (H2), và nhiều chữ hoa hơn (13,4% so với 12,1%); rõ hơn là tỉ lệ "
    "tin có emoji tăng dần CLEAN 29,5% → WARNING 33,6% → SEEDING 40,5%, cùng chiều với chữ kiểu 𝐊 "
    "(2,0% → 2,8% → 3,3%), khớp với P2.\n"
    "- Nhiễu kỹ thuật đã được làm sạch nền xử lý (94,0% tin train có thẻ HTML, 0,3% chưa ở dạng NFC; URL chỉ có "
    "ở 0,9% tin), còn emoji và chữ hoa bị P0 bỏ hoặc đưa về chữ thường nên baseline và PhoBERT không thấy tín "
    "hiệu tăng dần này; nếu muốn dùng thì phải đưa vào thành đặc trưng đếm riêng ở các bước sau.\n"
)


def split_sentences(body: str) -> list[str]:
    """Các câu của một đoạn mô tả, theo quy tắc trong docstring của module."""
    return [s.strip() for s in SENT_SPLIT_RE.split(body) if LETTER_RE.search(s)]


def sentence_frames(bodies: pd.Series, labels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(mỗi tin: nhãn, số câu), (mỗi câu: nhãn, số từ)."""
    sents = [split_sentences(b) for b in bodies]
    posts = pd.DataFrame({"label": list(labels), "sentences": [len(s) for s in sents]})
    rows = [(lab, len(s.split())) for lab, ss in zip(labels, sents) for s in ss]
    return posts, pd.DataFrame(rows, columns=["label", "words"])


def describe_by_label(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Trung bình, trung vị, Q1, Q3 của `col` theo nhãn và toàn bộ (hàng: nhãn)."""
    def stats(s: pd.Series) -> dict:
        return {"mean": s.mean(), "median": s.median(), "Q1": s.quantile(0.25), "Q3": s.quantile(0.75)}
    rows = {lab: stats(df.loc[df["label"] == lab, col]) for lab in LABEL_ORDER}
    rows["all"] = stats(df[col])
    return pd.DataFrame(rows).T.round(1)


def char_shares(text: str) -> dict[str, float]:
    """% ký tự (khác khoảng trắng, sau khi bỏ mã che) thuộc từng loại trong CHAR_TYPES."""
    chars = [c for c in MASK_RE.sub(" ", text) if not c.isspace()]
    if not chars:
        return dict.fromkeys(CHAR_TYPES, 0.0)
    emoji = [bool(EMOJI_RE.match(c)) for c in chars]
    cats = [unicodedata.category(c) for c in chars]
    counts = {
        "digit": sum(c.isdigit() for c in chars),
        "punctuation": sum(cat.startswith("P") for cat in cats),
        "special": sum(cat.startswith("S") and not e for cat, e in zip(cats, emoji)),
        "emoji": sum(emoji),
        "upper": sum(c.isupper() for c in chars),
    }
    return {k: v / len(chars) * 100 for k, v in counts.items()}


def noise_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Cờ True/False cho từng loại nhiễu của mỗi tin; cần cột text_orig, text_base."""
    orig, base = df["text_orig"], df["text_base"]
    return pd.DataFrame({
        "html": orig.str.contains(BLOCK_TAG_RE) | orig.str.contains(INLINE_TAG_RE),
        "url": base.str.contains(URL_RE),
        "emoji": base.str.contains(EMOJI_RE),
        "styled": base.str.contains(STYLED_RE),
        "not_nfc": orig != orig.map(lambda s: unicodedata.normalize("NFC", s)),
    }, index=df.index)


def by_label(values: pd.DataFrame, labels: pd.Series, scale: float = 1.0) -> pd.DataFrame:
    """Trung bình từng cột theo nhãn và toàn bộ (hàng: cột của values, cột: nhãn + all)."""
    out = values.groupby(list(labels)).mean().reindex(LABEL_ORDER)
    out.loc["all"] = values.mean()
    return (out.T * scale).round(1)


def plot_h9(posts: pd.DataFrame, sents: pd.DataFrame, chars: pd.DataFrame):
    """H9: số câu mỗi tin, số từ mỗi câu (biểu đồ hộp), % loại ký tự (cột) theo nhãn."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for ax, df, col, title in ((axes[0], posts, "sentences", "Số câu mỗi tin (body)"),
                               (axes[1], sents, "words", "Số từ mỗi câu (body)")):
        data = [df.loc[df["label"] == lab, col] for lab in LABEL_ORDER]
        box = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                         medianprops={"color": "#1b1b1b", "lw": 1.5},
                         whiskerprops={"color": "#666666", "lw": 1}, capprops={"color": "#666666", "lw": 1})
        for patch, lab in zip(box["boxes"], LABEL_ORDER):
            patch.set(facecolor=LABEL_COLORS[lab], alpha=0.35, edgecolor=LABEL_COLORS[lab], lw=1.2)
        ax.set_xticks(range(1, len(LABEL_ORDER) + 1), [lab.upper() for lab in LABEL_ORDER])
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)

    shares = by_label(chars, posts["label"])
    x = np.arange(len(CHAR_TYPES))
    width = 0.26
    names = {"digit": "chữ số", "punctuation": "dấu câu", "special": "ký tự đặc biệt", "emoji": "emoji",
             "upper": "chữ hoa"}
    for k, lab in enumerate(LABEL_ORDER):
        vals = shares.loc[list(CHAR_TYPES), lab]
        bars = axes[2].bar(x + (k - 1) * width, vals, width * 0.92, color=LABEL_COLORS[lab], label=lab.upper())
        for b, v in zip(bars, vals):
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}".replace(".", ","),
                         ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(x, [names[c] for c in CHAR_TYPES])
    axes[2].set_ylabel("% ký tự của tin (trung bình)")
    axes[2].set_ylim(0, shares.loc[list(CHAR_TYPES), list(LABEL_ORDER)].to_numpy().max() * 1.2)
    axes[2].grid(axis="x", visible=False)
    axes[2].legend(ncols=3, loc="upper left", frameon=False, fontsize=9)
    axes[2].set_title("Loại ký tự (không tính khoảng trắng, mã che)", fontsize=11)

    fig.suptitle("H9. Độ dài câu và ký tự đặc biệt theo nhãn (train, không vẽ điểm ngoại lai)")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    from src.data.clean import preprocess
    from src.data.load import load_all
    from src.data.split import VERSION, load_data

    train = load_data("train")
    labels = train["label"]
    posts, sents = sentence_frames(train["body"], labels)
    content = build_texts(train, markers=False, empty="", sep="\n")
    chars = pd.DataFrame([char_shares(t) for t in content], index=train.index)
    flags = noise_flags(train)
    png = save_fig(plot_h9(posts, sents, chars), "H9_sentence_noise.png", close=True)

    per_post = describe_by_label(posts, "sentences")
    per_post.index.name = "sentences per post"
    per_sent = describe_by_label(sents, "words")
    per_sent.index.name = f"words per sentence (n = {len(sents)} sentences)"
    char_tab = by_label(chars, labels)
    char_tab.index.name = "% of characters (mean per post)"
    noise_tab = by_label(flags.astype(float), labels, scale=100)
    noise_tab["posts"] = flags.sum()
    noise_tab.index.name = "% of posts with"

    full = preprocess(load_all())                      # cùng phạm vi với P2: toàn bộ dữ liệu thô, trước khử trùng
    p2 = noise_flags(full).sum()
    p2_tab = pd.DataFrame({k: {"this script": int(p2[k]), "findings.md P2": P2_COUNTS.get(k, "-")} for k in NOISE}).T
    p2_tab.index.name = f"posts, all raw data (n = {len(full)})"

    text = [f"# B15: sentence length, character types and noise (train, {VERSION})\n\n",
            "Sentences: field `body`, split at line breaks and after . ! ? … ; followed by a space; pieces "
            "without letters are dropped. Words = whitespace-separated tokens. Abbreviations with a dot "
            "(\"TP. HCM\") are split too.\n\n",
            md_table(per_post), "\n", md_table(per_sent), "\n",
            "Characters: content of `text_base` without field names, \"(trống)\" and the anonymization masks "
            "`<XXX>` / `09XXXXXX08`; whitespace excluded. Punctuation = Unicode P*, special = Unicode S* "
            "except emoji (e.g. + = < > ₫ ▪), upper includes styled letters.\n\n",
            md_table(char_tab), "\n",
            "Noise: HTML on `text_orig`; URL (emails excluded), emoji, styled letters (e.g. 𝐊) on `text_base`; "
            "not NFC on `text_orig`.\n\n",
            md_table(noise_tab), "\n",
            "Check against P2 in `findings.md` (same functions on all raw posts from `load_all()`, before "
            "dedup and split; train above is a subset, so its counts are smaller).\n\n",
            md_table(p2_tab), "\n## Nhận xét\n\n", NOTES]
    (FIGURES_DIR / "B15_text_noise.md").write_text("".join(text), encoding="utf-8")
    print("".join(text))
    print(f"Saved {png.name} and B15_text_noise.md to {FIGURES_DIR}")
