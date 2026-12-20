"""Tần suất của từng dấu hiệu trong lớp giải thích của app (#218). Chỉ dùng train, chỉ mô tả, không chọn gì từ bảng này.

Chạy app.explain.explain() trên hai dạng văn bản tự do `page` và `post`, đếm số tin có từng dấu hiệu theo nhãn.

    python -m src.eda.explain_rates     # ghi reports/final/tables/explain_rates.md
"""
from pathlib import Path

import pandas as pd

from app.explain import explain, load_advice
from src.data.load import LABELS
from src.data.text import build_texts
from src.eda.b10_signals import rate_cell
from src.eda.missing import md_table

OUT = Path(__file__).resolve().parents[2] / "reports/final/tables/explain_rates.md"
FORMATS = ("page", "post")


def signal_flags(texts) -> pd.DataFrame:
    """Một dòng mỗi tin: cờ của từng dấu hiệu, `any` và số dấu hiệu `n`."""
    keys = list(load_advice())
    rows = []
    for t in texts:
        found = {s.signal for s in explain(t)}
        rows.append({**{k: k in found for k in keys}, "any": bool(found), "n": len(found)})
    return pd.DataFrame(rows)


def table(flags: pd.DataFrame, labels) -> pd.DataFrame:
    labels = pd.Series(list(labels), index=flags.index)
    out = {}
    for col in [c for c in flags if c != "n"]:
        name = "at least one signal" if col == "any" else f"`{col}`"
        out[name] = [rate_cell(flags.loc[labels == lab, col]) for lab in LABELS] + [rate_cell(flags[col])]
    df = pd.DataFrame(out, index=[*LABELS, "all"]).T
    df.index.name = "train"
    return df


NOTES = (
    "- Có dấu hiệu không đồng nghĩa với tin xấu: ở dạng trang, 36,3% tin CLEAN có ít nhất một dấu hiệu; ở dạng bài đăng là "
    "70,9%.\n"
    "- Ở dạng trang, hai dấu hiệu lệch nhiều về WARNING là `doc_original` (6,6% so với 0,7% ở CLEAN) và `no_company` (7,3% so "
    "với 1,0%). `urgency` gặp ở khoảng một phần ba tin WARNING và SEEDING, 16,0% ở CLEAN.\n"
    "- `offplatform_contact` gần như bằng nhau ở ba nhãn (14,3–15,6%), nên chỉ là lời nhắc, không phân biệt được nhãn.\n"
    "- `no_company` và `no_salary` phụ thuộc vào phần tin người dùng dán: ở dạng bài đăng (không có trường công ty, lương) chúng "
    "tăng lên 30,4% và 23,0%, và `no_company` ở CLEAN còn cao hơn ở WARNING.\n"
    "- Bảng đo luật bật bao nhiêu lần, không đo luật đúng bao nhiêu: chưa có nhãn cho từng dấu hiệu. KTC Wilson coi các tin là độc "
    "lập trong khi train có cụm tin gần trùng, nên hơi hẹp.\n"
)


def main() -> None:
    from src.data.split import VERSION, load_data

    train = load_data("train")
    parts = [f"# Signals shown by the explanation layer (train, {VERSION})\n\n"
             "Share of posts where `app.explain.explain()` shows each signal. Cells: % [95% Wilson CI] (posts). Descriptive "
             "only: the rules were not tuned on this table, and a signal is not a label.\n"]
    for fmt in FORMATS:
        flags = signal_flags(build_texts(train, fmt))
        n = flags["n"]
        parts.append(f"\n## {fmt}\n\n{md_table(table(flags, train['label']))}\n"
                     f"Signals per post: median {n.median():.0f}, 90th percentile {n.quantile(.9):.0f}, max {n.max()}.\n")
    parts.append(f"\n## Nhận xét\n\n{NOTES}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(parts), encoding="utf-8")
    print("".join(parts))


if __name__ == "__main__":
    main()
