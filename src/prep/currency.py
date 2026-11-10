"""Chuẩn hóa cách viết tiền VND (#23): biến thể của P0 chỉ khác P0 đúng một điểm.

"15tr", "15 tr", "15 triệu", "15 triệu đồng", "15.000.000", "15,000,000đ", "15000000 vnd" → "15 triệu".
Dạng chuẩn: <số> <đơn vị>, đơn vị lớn nhất mà số còn ≥ 1 (tỷ / triệu / nghìn), phần thập phân
viết bằng dấu phẩy và bỏ số 0 thừa ("7tr5" → "7,5 triệu", "500k" → "500 nghìn", "1.500k" → "1,5 triệu").
Chữ chỉ tiền tệ đứng ngay sau số (đ, đồng, vnd, vnđ) bị bỏ, vì dạng chuẩn đã có đơn vị.

Hàm áp lên văn bản P0 (cột `text`: đã NFC, chữ thường). Không học gì từ dữ liệu: quy tắc cố định,
nên dùng trong CV không gây rò rỉ (luật 1 ở #4).

Các dạng được đổi:
- số + đơn vị: "15tr", "15 triệu", "7tr5", "500k", "2 tỷ", "1.500k" (đơn vị: tr, triệu, k, nghìn, ngàn, tỷ, tỉ);
  số chia nhóm ≥ 100.000 kèm tr/triệu/k/nghìn/ngàn là đã tính bằng đồng, đơn vị thừa không nhân thêm
  ("7.500.000 tr" → "7,5 triệu", "4.500.000k" → "4,5 triệu"); với tr/triệu, số chia nhóm < 100.000 là số
  thập phân ("8.500tr" → "8,5 triệu", giống salary.py), còn với k thì vẫn là nhóm nghìn ("1.500k" → "1,5 triệu");
- khoảng có đơn vị ở cuối: "8-10tr", "8 - 10 triệu", "8 đến 10 triệu" → "8 triệu - 10 triệu"
  (số đầu lớn hơn số sau, như "500-1tr", thì số đầu giữ nguyên vì đơn vị của nó không rõ);
- số chia nhóm nghìn ≥ 100.000: "15.000.000", "500.000", "15,000,000" (có hoặc không có "đ");
- số liền ≥ 5 chữ số CHỈ khi có chữ tiền tệ theo sau: "15000000đ", "500000 vnd".
Không đổi: số liền không có chữ tiền tệ (có thể là mã, năm, số điện thoại), số nhóm nghìn < 100.000
không có chữ tiền tệ ("1.000 đơn hàng"), USD, và "m" (dễ nhầm mét).

    python -m src.prep.currency            # trên train: tin nào bị đổi, dạng nào, 30 phép đổi hay gặp nhất
"""
import re
from collections import Counter
from decimal import Decimal

UNITS = {"tr": 10**6, "triệu": 10**6, "k": 10**3, "nghìn": 10**3, "ngàn": 10**3, "tỷ": 10**9, "tỉ": 10**9}
OUT_UNITS = ((10**9, "tỷ"), (10**6, "triệu"), (10**3, "nghìn"))
MIN_GROUPED = 100_000        # số chia nhóm không có chữ tiền tệ: từ mức này mới coi là tiền
MIN_PLAIN_DIGITS = 5         # số liền (không chia nhóm) phải có chữ tiền tệ và ít nhất 5 chữ số
MILLION_UNITS = ("tr", "triệu")
REDUNDANT_UNITS = MILLION_UNITS + ("k", "nghìn", "ngàn")   # số chia nhóm ≥ MIN_GROUPED kèm các đơn vị này: đơn vị thừa
_GROUPED_RE = re.compile(r"[1-9]\d{0,2}(?:\.\d{3})+|[1-9]\d{0,2}(?:,\d{3})+")

_NUM = r"\d+(?:[.,]\d+)*"
_UNIT = r"triệu|tr|tỷ|tỉ|nghìn|ngàn|k"
_CUR = r"(?:\s?(?:vnđ|vnd|đồng|đ)(?!\w))"
_START = r"(?<![\w.,])"      # không bắt giữa một từ hay giữa một số
# "7tr5" = 7,5 triệu; "7tr500" = 7,5 triệu: các chữ số ngay sau "tr" là phần thập phân.
_FRAC = r"(?:(?<=tr)\d{1,3})?"

MONEY_RE = re.compile(
    rf"{_START}(?P<a>{_NUM})\s?(?P<sep>-|–|~|đến|tới)\s?(?P<b>{_NUM})\s?(?P<ru>{_UNIT})(?P<rf>{_FRAC})(?!\w){_CUR}?"
    rf"|{_START}(?P<n>{_NUM})\s?(?P<u>{_UNIT})(?P<f>{_FRAC})(?!\w){_CUR}?"
    rf"|{_START}(?P<g>[1-9]\d{{0,2}}(?P<gs>[.,])\d{{3}}(?:(?P=gs)\d{{3}})*)(?![.,]?\d)(?P<gc>{_CUR})?"
    rf"|{_START}(?P<p>[1-9]\d{{{MIN_PLAIN_DIGITS - 1},}}){_CUR}"
)
KINDS = ("range", "unit", "grouped", "plain")


def parse_number(s: str) -> Decimal | None:
    """ "15" → 15; "15.000.000" / "15,000,000" → 15000000 (nhóm nghìn); "7,5" / "7.5" → 7,5 (thập phân).

    Dạng khác ("1.2.3", trộn dấu) → None.
    """
    if re.fullmatch(r"\d+", s):
        return Decimal(s)
    if re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+|[1-9]\d{0,2}(?:,\d{3})+", s):
        return Decimal(re.sub(r"[.,]", "", s))
    if re.fullmatch(r"\d+[.,]\d{1,2}", s):
        return Decimal(s.replace(",", "."))
    return None


def format_vnd(value: Decimal) -> str | None:
    """Số tiền (đồng) → dạng chuẩn "<số> <đơn vị>"; dưới 1.000 đồng → None (không đổi)."""
    for size, name in OUT_UNITS:
        if value >= size:
            x = (value / size).quantize(Decimal("0.001")).normalize()
            return f"{format(x, 'f').replace('.', ',')} {name}"
    return None


def _with_unit(num: str, unit: str, frac: str = "") -> Decimal | None:
    n = parse_number(num)
    if n is None:
        return None
    if unit in REDUNDANT_UNITS and _GROUPED_RE.fullmatch(num):
        if frac:                # "8.500tr5": không rõ nghĩa → không đổi
            return None
        if n >= MIN_GROUPED:    # "7.500.000 tr", "4.500.000k": số đã tính bằng đồng, đơn vị thừa → không nhân thêm
            return n
        if unit in MILLION_UNITS:
            # "8.500tr" (một nhóm, < 100.000): dấu chia là dấu thập phân → 8,5 triệu, giống salary.py
            return Decimal(num.replace(",", ".")) * UNITS[unit]
    if frac:
        n += Decimal("0." + frac)
    return n * UNITS[unit]


def _kind(m: re.Match) -> str:
    return "range" if m["a"] else "unit" if m["n"] else "grouped" if m["g"] else "plain"


def _replace(m: re.Match) -> str:
    kind, text = _kind(m), m.group(0)
    if kind == "range":
        a, b = _with_unit(m["a"], m["ru"]), _with_unit(m["b"], m["ru"], m["rf"])
        if a is None or b is None:
            return text
        b_out = format_vnd(b)
        if b_out is None:
            return text
        if a > b:   # "500-1tr": đơn vị của số đầu không rõ → giữ nguyên số đầu, chỉ đổi số sau
            return f"{m['a']} {m['sep']} {b_out}"
        a_out = format_vnd(a)
        return text if a_out is None else f"{a_out} {m['sep']} {b_out}"
    if kind == "unit":
        value = _with_unit(m["n"], m["u"], m["f"])
    elif kind == "grouped":
        value = parse_number(m["g"])
        if value is None or (value < MIN_GROUPED and not m["gc"]):
            return text
    else:
        value = Decimal(m["p"])
    out = format_vnd(value) if value is not None else None
    return text if out is None else out


def normalize_currency(text: str) -> str:
    """Văn bản P0 → cùng văn bản với mọi số tiền VND viết theo dạng chuẩn.

    Chỉ áp một lần (CV áp một lần). Áp lần hai không chắc cho kết quả như một lần: dạng chuẩn có ba chữ số
    thập phân ("123,456 nghìn") trùng với cách chia nhóm nghìn nên bị đọc lại thành số khác.
    """
    return MONEY_RE.sub(_replace, text)


def currency_changes(text: str) -> list[tuple[str, str, str]]:
    """Các phép đổi trong một văn bản: (đoạn gốc, đoạn sau khi đổi, loại). Chỉ trả đoạn tiền, không kèm ngữ cảnh."""
    out = []
    for m in MONEY_RE.finditer(text):
        new = _replace(m)
        if new != m.group(0):
            out.append((m.group(0), new, _kind(m)))
    return out


def preview(texts, labels, top: int = 30) -> str:
    """Báo cáo (tiếng Anh) cho văn bản train: tỷ lệ tin bị đổi theo nhãn, số phép đổi theo loại, các phép đổi hay gặp."""
    import pandas as pd

    changes = [currency_changes(t) for t in texts]
    changed = pd.Series([bool(c) for c in changes], index=getattr(labels, "index", None))
    kinds = Counter(k for c in changes for _, _, k in c)
    pairs = Counter((old, new) for c in changes for old, new, _ in c)
    rate = changed.groupby(pd.Series(list(labels), index=changed.index)).mean()
    lines = [f"Posts with at least one change: {changed.sum():,} / {len(changed):,} ({changed.mean():.1%})",
             "By label: " + ", ".join(f"{lab} {r:.1%}" for lab, r in rate.items()),
             "Changes by kind: " + ", ".join(f"{k} {kinds[k]:,}" for k in KINDS),
             f"Distinct changes: {len(pairs):,}. Most common {min(top, len(pairs))} (money spans only, no context):"]
    lines += [f"  {n:>6,}  {old!r} -> {new!r}" for (old, new), n in pairs.most_common(top)]
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    from src.data.split import VERSION, load_data

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Preview the currency normalization on train (no model is run).")
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    train = load_data("train", args.version, args.splits_dir)
    print(preview(train["text"], train["label"], args.top))
