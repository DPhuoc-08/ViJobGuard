"""Chuẩn hóa lương về triệu đồng/tháng (#17). Dùng cho H4 (#19) và độ lệch lương B10 (c) (#22).

Đầu vào: ba trường min_salary, max_salary, salary_type (đã làm sạch nền). Đầu ra: (lo, hi) theo
triệu đồng/tháng, NaN nếu không đọc được (ví dụ "thỏa thuận"). Kèm trạng thái để đếm theo nhãn:
    ok           đọc được ít nhất một mức lương
    empty        cả min_salary và max_salary đều trống
    negotiable   không có số, có chữ kiểu "thỏa thuận", "thương lượng", "cạnh tranh"; hoặc chỉ có số 0
    unparsed     có chữ nhưng không đọc ra số
    out_of_range đọc ra số nhưng sau khi quy đổi nằm ngoài PLAUSIBLE_RANGE, hoặc chỉ có số trần
                 100–999 theo tháng (không rõ nghìn hay triệu)

Quy tắc đọc một trường:
- Số "15.000.000", "15,000,000" (nhóm 3 chữ số) là số nguyên; "7,5", "7.5" là số thập phân.
- Đơn vị: tr/triệu/củ (×1e6), k/nghìn/ngàn (×1e3), đ/vnđ/đồng (×1), $/usd/đô (× USD_VND).
  "8tr5", "8 triệu 5" là 8,5 triệu. Khoảng "15–20 triệu": số thiếu đơn vị lấy đơn vị của số kế bên.
- Số trần (không đơn vị): ≥ 10.000 là đồng. Nhỏ hơn thì đoán theo kỳ trả: theo giờ/ngày → nghìn
  ("25" theo giờ là 25k/giờ); theo tuần/năm → dưới 1.000 là triệu, từ 1.000 là nghìn. Theo tháng:
  dưới 100 là triệu ("8"), từ 1.000 là nghìn ("8000"); từ 100 đến 999 ("500", "300–500") không biết là
  nghìn hay triệu nên mức đó là NaN (cả hai mức NaN thì trạng thái out_of_range).
- Kỳ trả: lấy từ chữ ngay sau số ("500k/ngày", "20k/1h", "120 triệu/năm"), nếu không có thì từ
  salary_type ("Theo giờ"...), mặc định là tháng.
- Kỳ trả không ghi ngay sau số mà lấy từ salary_type (hoặc chữ "theo giờ" trong trường) thì kiểm tra lại:
  theo giờ mà có mức ≥ MAX_HOURLY_VND, theo ngày mà có mức ≥ MAX_DAILY_VND, thì đó là lương tháng ghi
  nhầm loại ("9.000.000–15.000.000" với "Theo ngày") → đọc lại theo tháng, salary_period = month.
  "500k/ngày" (kỳ trả ghi ngay sau số) thì không đổi.
- Chỉ có một số và có chữ "lên đến/tới/dưới/tối đa" thì là cận trên, còn lại là cận dưới.
  Trường max_salary trống thì hi = NaN (trừ khi min_salary tự ghi một khoảng). lo > hi thì đổi chỗ.

    python -m src.features.salary            # train: value_counts 3 trường, giá trị không đọc được,
                                             # tỷ lệ theo nhãn → reports/progress1/figures/H4_salary_status.md
"""
import argparse
import math
import re
import sys
import unicodedata
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.data.load import LABELS

# --- Giả định quy đổi (khai báo ở đây để báo cáo ghi rõ) ---------------------------------------
WORK_DAYS_PER_MONTH = 26          # ngày công/tháng (làm 6 ngày/tuần)
HOURS_PER_DAY = 8                 # giờ công/ngày
WEEKS_PER_MONTH = 52 / 12         # ≈ 4,33 tuần/tháng
MONTHS_PER_YEAR = 12
USD_VND = 23_500                  # đồng/USD, mức trung bình 05/2022–07/2023 (thời gian đăng tin của ViReCAX)
PLAUSIBLE_RANGE = (0.5, 500.0)    # triệu đồng/tháng; ngoài khoảng này coi là nhập sai, trả NaN
# Lương theo giờ/ngày lấy từ salary_type mà đạt mức này (đồng) thì là lương tháng bị chọn nhầm loại
MAX_HOURLY_VND = 500_000
MAX_DAILY_VND = 1_000_000
# Số trần theo tháng trong khoảng này không xác định được đơn vị ("500": 500 nghìn hay 500 triệu?)
AMBIGUOUS_MONTH_BARE = (100, 1000)

STATUSES = ("ok", "empty", "negotiable", "unparsed", "out_of_range")
UNIT_SCALE = {"million": 1e6, "thousand": 1e3, "vnd": 1.0, "usd": float(USD_VND)}
PER_MONTH = {"hour": HOURS_PER_DAY * WORK_DAYS_PER_MONTH, "day": WORK_DAYS_PER_MONTH,
             "week": WEEKS_PER_MONTH, "month": 1.0, "year": 1 / MONTHS_PER_YEAR}

NEGOTIABLE_RE = re.compile(r"th(?:ỏa|oả|oa)\s*thu(?:ận|an)|thương\s*lượng|cạnh\s*tranh|\bdeal\b|"
                           r"hấp\s*dẫn|theo\s*năng\s*lực|\btt\b|liên\s*hệ")
NUM = r"\d+(?:[.,]\d+)*"
UNIT = r"triệu|trieu|tr|củ|nghìn|ngàn|ngan|nghin|k|vnđ|vnd|đồng|dong|đ|usd|\$|đô|m"
# "8tr5", "8 triệu 5", "1tr250": phần lẻ ghi sau đơn vị triệu
MILLION_FRACTION_RE = re.compile(r"(\d+)\s*(?:triệu|trieu|tr|củ)\s*(\d{1,3})(?![\d.,]|\s*(?:tr|triệu|k|đ|\$))")
AMOUNT_RE = re.compile(rf"(?P<pre>\$|usd\s*)?(?P<num>{NUM})\s*(?P<unit>(?:{UNIT})(?![a-zà-ỹ]))?")
PERIOD_WORDS = {"hour": r"giờ|gio|h|tiếng", "day": r"ngày|ngay|ca", "week": r"tuần|tuan",
                "month": r"tháng|thang", "year": r"năm|nam"}
# Kỳ trả ghi ngay sau số: "/ngày", "/1h", "một giờ", "mỗi tháng"
PER_RE = {p: re.compile(rf"(?:/|\bmỗi\b|\bmột\b|\bmoi\b)\s*1?\s*(?:{w})\b") for p, w in PERIOD_WORDS.items()}
TYPE_RE = {p: re.compile(rf"\b(?:{w})\b") for p, w in PERIOD_WORDS.items() if p != "hour"}
TYPE_RE["hour"] = re.compile(r"\b(?:giờ|gio|tiếng)\b")
PER_STRIP_RE = re.compile(rf"(?:/|\bmỗi\b|\bmột\b|\bmoi\b)\s*1?\s*(?:{'|'.join(PERIOD_WORDS.values())})\b")
UP_TO_RE = re.compile(r"lên\s*(?:đến|tới)|\btới\b|\bđến\b|dưới|tối\s*đa|up\s*to|upto|\bmax\b|<")


class Salary(NamedTuple):
    lo: float           # triệu đồng/tháng
    hi: float
    status: str
    period: str         # kỳ trả đã dùng để quy đổi: hour, day, week, month, year


def _norm(s) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = unicodedata.normalize("NFC", str(s)).lower().strip()
    return re.sub(r"[–—−~]", "-", s)


def _to_number(num: str, unit: str | None) -> float:
    parts = re.split(r"[.,]", num)
    if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
        value = float("".join(parts))
        if unit == "million" and value >= 1000 and len(parts) == 2:     # "1.500 triệu" → 1,5 triệu
            value = float(f"{parts[0]}.{parts[1]}")
        return value
    if len(parts) == 2:
        return float(f"{parts[0]}.{parts[1]}")
    return float("".join(parts)) if len(parts) == 1 else math.nan


def _unit_kind(token: str | None) -> str | None:
    if not token:
        return None
    token = token.strip()
    if token in ("triệu", "trieu", "tr", "củ", "m"):
        return "million"
    if token in ("nghìn", "ngàn", "ngan", "nghin", "k"):
        return "thousand"
    if token in ("vnđ", "vnd", "đồng", "dong", "đ"):
        return "vnd"
    return "usd"


def _period(text: str, salary_type: str) -> tuple[str, bool]:
    """(kỳ trả, có ghi ngay sau số hay không). Ghi ngay sau số ("500k/ngày") thì tin chắc chắn hơn salary_type."""
    for period, pattern in PER_RE.items():
        if pattern.search(text):
            return period, True
    for source in (salary_type, text):              # "Theo giờ" trong salary_type, rồi "25k theo giờ" trong trường
        for period, pattern in TYPE_RE.items():
            if pattern.search(source):
                return period, False
    return "month", False


def _infer_scale(value: float, period: str) -> float:
    """Hệ số cho số không có đơn vị; NaN nếu không xác định được (số 100–999 theo tháng)."""
    if value >= 10_000:
        return 1.0
    if period in ("hour", "day"):
        return 1e3
    if period == "month" and AMBIGUOUS_MONTH_BARE[0] <= value < AMBIGUOUS_MONTH_BARE[1]:
        return math.nan
    return 1e6 if value < 1000 else 1e3


def parse_field(text, period: str = "month") -> tuple[list[float], bool, bool, bool]:
    """Đọc một trường thành danh sách mức lương theo đồng (theo kỳ trả `period`, chưa quy về tháng).

    Trả về (các mức > 0, có chữ cận trên, có số 0, có số trần không rõ đơn vị). Số 0 bị bỏ vì
    thường là "không ghi"; số trần không rõ đơn vị (100–999 theo tháng) cũng bị bỏ.
    """
    text = PER_STRIP_RE.sub(" ", _norm(text))       # bỏ "/1h", "/ngày" để số 1 trong "/1h" không bị đọc thành lương
    text = MILLION_FRACTION_RE.sub(lambda m: f"{int(m[1]) + int(m[2]) / 10 ** len(m[2])} triệu", text)
    found = []
    for m in AMOUNT_RE.finditer(text):
        unit = "usd" if m["pre"] else _unit_kind(m["unit"])
        found.append([m["num"], unit])
    # Số thiếu đơn vị lấy đơn vị của số kế sau, nếu không có thì của số kế trước ("15-20 triệu", "$800-1000")
    for i, item in enumerate(found):
        if item[1] is None:
            later = [u for _, u in found[i + 1:] if u]
            earlier = [u for _, u in found[:i] if u]
            item[1] = later[0] if later else (earlier[-1] if earlier else None)
    values, saw_zero, saw_ambiguous = [], False, False
    for num, unit in found:
        v = _to_number(num, unit)
        if v == 0:
            saw_zero = True
        if math.isnan(v) or v <= 0:
            continue
        scale = UNIT_SCALE[unit] if unit else _infer_scale(v, period)
        if math.isnan(scale):
            saw_ambiguous = True
            continue
        values.append(v * scale)
    return values, bool(UP_TO_RE.search(text)), saw_zero, saw_ambiguous


def parse_salary(min_salary, max_salary, salary_type="") -> Salary:
    """Ba trường lương → Salary(lo, hi, status, period); lo, hi theo triệu đồng/tháng."""
    lo_text, hi_text, type_text = _norm(min_salary), _norm(max_salary), _norm(salary_type)
    period, explicit = _period(f"{lo_text} {hi_text}", type_text)
    lo_vals, lo_up_to, lo_zero, lo_amb = parse_field(lo_text, period)
    hi_vals, _, hi_zero, hi_amb = parse_field(hi_text, period)

    # Lương tháng ghi dưới salary_type "Theo giờ"/"Theo ngày": đọc lại theo tháng
    cap = {"hour": MAX_HOURLY_VND, "day": MAX_DAILY_VND}.get(period)
    if cap is not None and not explicit and max(lo_vals + hi_vals, default=0) >= cap:
        period = "month"
        lo_vals, lo_up_to, lo_zero, lo_amb = parse_field(lo_text, period)
        hi_vals, _, hi_zero, hi_amb = parse_field(hi_text, period)

    lo = hi = math.nan
    if lo_vals and hi_vals:
        lo, hi = min(lo_vals), max(hi_vals)
    elif lo_vals:
        if len(lo_vals) > 1:
            lo, hi = min(lo_vals), max(lo_vals)
        elif lo_up_to:
            hi = lo_vals[0]
        else:
            lo = lo_vals[0]
    elif hi_vals:
        hi = max(hi_vals)
        lo = min(hi_vals) if len(hi_vals) > 1 else math.nan

    if not (lo_vals or hi_vals):
        if not (lo_text or hi_text) and not NEGOTIABLE_RE.search(type_text):
            return Salary(math.nan, math.nan, "empty", period)
        if lo_amb or hi_amb:                            # chỉ có số trần 100–999 theo tháng
            return Salary(math.nan, math.nan, "out_of_range", period)
        if NEGOTIABLE_RE.search(f"{lo_text} {hi_text} {type_text}") or lo_zero or hi_zero:
            return Salary(math.nan, math.nan, "negotiable", period)
        return Salary(math.nan, math.nan, "unparsed", period)

    factor = PER_MONTH[period] / 1e6
    lo, hi = lo * factor, hi * factor
    if lo > hi:
        lo, hi = hi, lo
    low, high = PLAUSIBLE_RANGE
    lo = lo if low <= lo <= high else math.nan
    hi = hi if low <= hi <= high else math.nan
    if math.isnan(lo) and math.isnan(hi):
        return Salary(math.nan, math.nan, "out_of_range", period)
    return Salary(lo, hi, "ok", period)


def normalize_salary(min_salary, max_salary, salary_type="") -> tuple[float, float]:
    """(lo, hi) theo triệu đồng/tháng; NaN nếu không đọc được."""
    s = parse_salary(min_salary, max_salary, salary_type)
    return s.lo, s.hi


def add_salary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm salary_lo, salary_hi, salary_mid (trung điểm; chỉ có một cận thì lấy cận đó),
    salary_status, salary_period."""
    parsed = [parse_salary(a, b, c) for a, b, c in zip(df["min_salary"], df["max_salary"], df["salary_type"])]
    out = df.copy()
    out["salary_lo"] = [p.lo for p in parsed]
    out["salary_hi"] = [p.hi for p in parsed]
    out["salary_mid"] = out[["salary_lo", "salary_hi"]].mean(axis=1, skipna=True)
    out["salary_status"] = [p.status for p in parsed]
    out["salary_period"] = [p.period for p in parsed]
    return out


def status_by_label(df: pd.DataFrame) -> pd.DataFrame:
    """Tỷ lệ (%) từng trạng thái theo nhãn, thêm dòng unreadable = mọi trạng thái khác ok."""
    if "salary_status" not in df:
        df = add_salary_columns(df)
    table = pd.crosstab(df["salary_status"], df["label"], normalize="columns") * 100
    table = table.reindex(index=list(STATUSES), columns=list(LABELS), fill_value=0.0)
    table.loc["unreadable"] = 100 - table.loc["ok"]
    table["all"] = (pd.Series(df["salary_status"]).value_counts(normalize=True)
                    .reindex(STATUSES, fill_value=0) * 100)
    table.loc["unreadable", "all"] = 100 - table.loc["ok", "all"]
    table.index.name = "salary status (%)"
    return table.round(1)


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in zip(df.index, df.to_numpy())]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    from src.data.split import load_data
    from src.viz.style import FIGURES_DIR

    parser = argparse.ArgumentParser(description="Normalize salary to million VND/month and count unreadable posts.")
    parser.add_argument("--top", type=int, default=30, help="how many raw values to show per field")
    parser.add_argument("--no-write", action="store_true", help="print only, do not write H4_salary_status.md")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")    # giá trị lương thô là chữ tiếng Việt; console Windows cp1252 sẽ lỗi

    train = load_data("train")
    with pd.option_context("display.max_rows", None, "display.width", 120):
        for col in ("salary_type", "min_salary", "max_salary"):
            print(f"== {col}: {train[col].nunique()} distinct values, top {args.top}")
            print(train[col].value_counts().head(args.top).to_string(), "\n")
        df = add_salary_columns(train)
        bad = df[df["salary_status"].isin(["unparsed", "out_of_range"])]
        print(f"== unparsed / out_of_range: {len(bad)} posts, most common inputs")
        print(bad.groupby(["salary_type", "min_salary", "max_salary", "salary_status"]).size()
              .sort_values(ascending=False).head(args.top).to_string(), "\n")
        print("== period used:", df["salary_period"].value_counts().to_dict())
        print("== salary_mid (million VND/month) by label")
        print(df.groupby("label")["salary_mid"].describe().reindex(list(LABELS)).round(2).to_string(), "\n")
        q = df["salary_mid"].quantile([0.5, 0.9, 0.99])
        print(f"== salary_mid quantiles: median {q[0.5]:.1f}, p90 {q[0.9]:.1f}, p99 {q[0.99]:.1f} "
              "million VND/month (p99 above 100 suggests a conversion bug)\n")

    table = status_by_label(df)
    text = ("# H4: salary status by label (train, v2)\n\n"
            f"`src/features/salary.py`. Assumptions: {WORK_DAYS_PER_MONTH} work days/month, "
            f"{HOURS_PER_DAY} hours/day, {WEEKS_PER_MONTH:.2f} weeks/month, 1 USD = {USD_VND:,} VND, "
            f"plausible range {PLAUSIBLE_RANGE[0]}–{PLAUSIBLE_RANGE[1]} million VND/month. "
            f"Hourly/daily pay taken from salary_type but >= {MAX_HOURLY_VND:,} / {MAX_DAILY_VND:,} VND "
            "is read as monthly; bare numbers 100–999 under a monthly type are ambiguous (NaN).\n"
            "unreadable = every status other than ok.\n\n" + md_table(table))
    print(text)
    if not args.no_write:
        out = FIGURES_DIR / "H4_salary_status.md"
        out.write_text(text, encoding="utf-8")
        print(f"Saved {out}")
