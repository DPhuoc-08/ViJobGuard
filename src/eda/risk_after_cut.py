"""B10d (#29): câu có tín hiệu rủi ro nằm sau chỗ PhoBERT cắt văn bản. Chỉ dùng train, chỉ mô tả, không huấn luyện.

Câu và tín hiệu lấy từ risk_sentences() của src/features/risk.py (v1) trên `text_base`. Vị trí câu đổi sang vị trí token
PhoBERT bằng src/prep/token_map.py. Một câu "bị mất" khi token đầu của nó nằm ngoài 255 vị trí được giữ (0..254, như B4),
tức PhoBERT không đọc được chữ nào của câu đó.

    python -m src.eda.risk_after_cut     # ghi reports/progress2/figures/B10d_risk_after_cut.md
"""
from pathlib import Path

import pandas as pd

from src.data.clean import normalize_p0
from src.data.load import LABELS
from src.eda.b10_signals import rate_cell
from src.eda.missing import md_table
from src.features.risk import KEYWORD_FEATURES, risk_sentences
from src.models.phobert_data import MAX_LEN, phobert_texts
from src.prep.token_map import KEPT, align, solid, token_position

OUT = Path(__file__).resolve().parents[2] / "reports/progress2/figures/B10d_risk_after_cut.md"


def sentence_positions(text_base: str, text: str, segmented: str, tokenize=None) -> list[tuple[int, tuple]]:
    """(vị trí token đầu, các tín hiệu) của từng câu rủi ro trong một tin."""
    found = risk_sentences(text_base)
    if not found:
        return []
    ends = align(text, segmented, tokenize)
    return [(token_position(ends, len(solid(normalize_p0(text_base[:s.start])))), s.features) for s in found]


def post_flags(positions: list[tuple[int, tuple]]) -> dict[str, bool]:
    """Cờ của một tin: có câu rủi ro, mất ít nhất một câu, mất mọi câu; kèm cờ có/mất hết theo từng tín hiệu."""
    lost = [p > KEPT for p, _ in positions]
    out = {"any": bool(positions), "some_lost": any(lost), "all_lost": bool(positions) and all(lost)}
    for f in KEYWORD_FEATURES:
        mine = [x for x, (_, feats) in zip(lost, positions) if f in feats]
        out[f] = bool(mine)
        out[f"{f}_lost"] = bool(mine) and all(mine)
    return out


def tables(flags: pd.DataFrame, labels) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.Series(list(labels), index=flags.index)

    def row(col, base=None):
        keep = flags[base] if base else pd.Series(True, index=flags.index)
        return [rate_cell(flags.loc[keep & (labels == lab), col]) for lab in LABELS] + [rate_cell(flags.loc[keep, col])]

    cols = [*LABELS, "all"]
    main = pd.DataFrame({"has a risk sentence: % of posts": row("any"),
                         "at least one risk sentence lost: % of posts": row("some_lost"),
                         "every risk sentence lost: % of posts with one": row("all_lost", "any")}, index=cols).T
    by = pd.DataFrame({f"`{f}`: lost in % of posts with it": row(f"{f}_lost", f) for f in KEYWORD_FEATURES}, index=cols).T
    main.index.name = by.index.name = "train"
    return main, by


NOTES = (
    "- 4,8% tin train có ít nhất một câu rủi ro mà PhoBERT không đọc được: WARNING 8,6%, SEEDING 5,0%, CLEAN 1,8%. "
    "Phần bị cắt vì vậy lấy đi tín hiệu của WARNING nhiều hơn của CLEAN.\n"
    "- Trong các tin có câu rủi ro, 5,3% mất hết mọi câu đó. Đa số câu rủi ro nằm ở phần đầu nên vẫn được đọc.\n"
    "- Nhóm nhắc tới giấy tờ mất nhiều nhất: `doc_original` 17,7% và `doc_request` 14,8% số tin có nhóm này. Nhóm thúc giục "
    "chỉ 3,5%. `fee_request` ở WARNING là 5/33 tin, quá ít để kết luận.\n"
    "- Câu rủi ro tìm bằng luật từ khóa, có bắt nhầm (ví dụ \"ko thu phí\" vẫn tính là `fee_request`). KTC Wilson coi các tin là "
    "độc lập trong khi train có cụm tin gần trùng, nên hơi hẹp. Bảng không cho biết PhoBERT đoán sai vì mất các câu này.\n"
)


def main() -> None:
    from src.data.split import VERSION, load_data

    train = load_data("train")
    seg = phobert_texts(train)
    flags = pd.DataFrame([post_flags(sentence_positions(*x)) for x in zip(train["text_base"], train["text"], seg)])
    a, b = tables(flags, train["label"])
    text = (f"# B10d: risk sentences after the PhoBERT cut (train, {VERSION})\n\n"
            f"A risk sentence (`risk_sentences()`, `risk.py` v1) is *lost* when its first token is outside the {MAX_LEN - 1} "
            f"positions kept at {MAX_LEN} tokens, so PhoBERT reads none of it. Cells: % [95% Wilson CI] (posts).\n\n"
            + md_table(a) + "\nA keyword group is lost when every sentence that contains it is lost.\n\n" + md_table(b)
            + (f"\n## Nhận xét\n\n{NOTES}" if NOTES else ""))
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
