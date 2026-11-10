"""Kiểm tra chất lượng dữ liệu: ngoại lệ, giá trị không hợp lệ và không đồng nhất (#73, bảng B13, mục 3.4).

Chỉ dùng train. Module chỉ **đánh dấu và đếm**, không xóa hay sửa tin nào trong dữ liệu v2; lỗi cần sửa thì
báo người giữ dữ liệu (Phước) kèm danh sách `recruitment_id` ở cuối file .md. Trùng lặp đã có ở B9 (#9).

1. Ngoại lệ: quy tắc IQR, ngoại lệ nếu x < Q1 − 1,5·IQR hoặc x > Q3 + 1,5·IQR, cho `vacancy`, `min_age`,
   `max_age` (ép số bằng `to_numeric`) và lương thấp / cao (`salary_lo` / `salary_hi` của `salary.py`, triệu
   đồng/tháng). Tỉ lệ theo nhãn = số tin bị đánh dấu / số tin có giá trị của nhãn đó. Thêm bảng giá trị cực đại.
2. Không hợp lệ:
   - tuổi ngoài AGE_RANGE = [15, 65]: 15 là tuổi lao động tối thiểu (Bộ luật Lao động 2019, người lao động từ
     đủ 15 tuổi); 65 là tuổi nghỉ hưu cao nhất (62, áp dụng từ 2028) cộng một khoảng. Tuổi 15–17 hợp lệ nhưng
     là lao động chưa thành niên nên ghi riêng để chú ý;
   - tuổi tối thiểu > tối đa; lương tối thiểu > tối đa sau chuẩn hóa: đọc riêng từng trường bằng `salary.py`
     (vì `parse_salary` tự đổi chỗ lo > hi), so mức nhỏ nhất của `min_salary` với mức lớn nhất của `max_salary`;
   - lương bằng 0 (trường chỉ có số 0) hoặc không đọc được (trạng thái khác "ok" và "empty" của `salary.py`);
   - `vacancy` có điền nhưng không ép được số, hoặc bằng giá trị giữ chỗ 999.
3. Không đồng nhất:
   - `job_type`: tách theo ";" để xem số nhóm ngành thật; tin chọn nhiều nhóm, chọn gần hết, lặp nhóm;
   - `location`: cùng địa điểm viết nhiều kiểu (hoa/thường, "TP." / "Thành phố"), tên quận cũ trước khi
     lập TP. Thủ Đức, tin không còn tỉnh/thành do bị che;
   - lương: đơn vị của số trong `min_salary` đổi theo `salary_type`, và tin có `salary_type` theo giờ/ngày
     nhưng mức lương là lương tháng (`salary.py` đã đọc lại theo tháng).

    python -m src.eda.quality      # ghi B13_outliers_invalid.md
"""
import re
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.eda.missing import md_table
from src.features.salary import add_salary_columns, parse_field, parse_salary
from src.viz.style import FIGURES_DIR, LABEL_ORDER

NUMERIC = ("vacancy", "min_age", "max_age", "salary_lo", "salary_hi")
TO_NUMERIC = ("vacancy", "min_age", "max_age")
IQR_K = 1.5
AGE_RANGE = (15, 65)
ADULT_AGE = 18
VACANCY_PLACEHOLDER = 999
MANY_GROUPS = 20          # tin chọn từ chừng này nhóm ngành trở lên coi như "chọn gần hết"
TOP_EXTREMES = 5
OLD_DISTRICT_RE = re.compile(r"^Quận (2|9), TP\.HCM$")      # Quận 2, 9 đã nhập vào TP. Thủ Đức (2021)
LABEL_SHORT = "clean / warning / seeding"


# --- Chuẩn bị ------------------------------------------------------------------------------------
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm cột lương của salary.py (nếu chưa có) và 3 biến số ép kiểu (`<cột>_num`)."""
    out = df if "salary_lo" in df else add_salary_columns(df)
    out = out.copy()
    for c in TO_NUMERIC:
        out[f"{c}_num"] = pd.to_numeric(out[c].astype(str).str.strip(), errors="coerce")
    return out


def numeric_values(df: pd.DataFrame) -> pd.DataFrame:
    """5 biến số dạng float (df đã qua prepare)."""
    return pd.DataFrame({c: df[f"{c}_num"] if c in TO_NUMERIC else df[c].astype(float) for c in NUMERIC},
                        index=df.index)


# --- 1. Ngoại lệ ---------------------------------------------------------------------------------
def iqr_fences(values: pd.Series, k: float = IQR_K) -> tuple[float, float, float, float]:
    """(Q1, Q3, rào dưới, rào trên) trên các giá trị có (bỏ NaN)."""
    v = values.dropna()
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    return q1, q3, q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def iqr_outliers(num: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bảng ngoại lệ IQR theo biến (kèm % theo nhãn) và DataFrame cờ (True = ngoại lệ)."""
    rows, flags = {}, {}
    for c in num:
        q1, q3, lo, hi = iqr_fences(num[c])
        below, above = num[c] < lo, num[c] > hi
        flag = below | above
        has = num[c].notna()
        row = {"values": int(has.sum()), "Q1": q1, "Q3": q3, "IQR": q3 - q1, "lower fence": lo, "upper fence": hi,
               "below": int(below.sum()), "above": int(above.sum()),
               "% of values": round(flag.sum() / has.sum() * 100, 1) if has.any() else np.nan}
        for lab in LABEL_ORDER:
            m = has & (labels == lab)
            row[f"% {lab}"] = round(flag[m].sum() / m.sum() * 100, 1) if m.any() else np.nan
        rows[c], flags[c] = row, flag
    table = pd.DataFrame(rows).T
    for c in ("values", "below", "above"):
        table[c] = table[c].astype(int)
    table.index.name = "variable (train)"
    return table.astype(object).map(_fmt), pd.DataFrame(flags)


def extremes(num: pd.DataFrame, df: pd.DataFrame, k: int = TOP_EXTREMES) -> pd.DataFrame:
    """k giá trị lớn nhất (khác nhau) của mỗi biến, thêm k giá trị nhỏ nhất của lương: số tin, số tin theo nhãn,
    job_type hay gặp nhất."""
    rows = []
    for c in num:
        col = num[c].round(2)           # 0,996 và 1,0 cùng hiện là "1" nên gộp trước khi lấy giá trị khác nhau
        v = col.dropna()
        ends = [("max", sorted(v.unique())[::-1][:k])]
        if c.startswith("salary"):
            ends.append(("min", sorted(v.unique())[:k]))
        for end, values in ends:
            for x in values:
                m = col == x
                rows.append((c, end, _fmt(x), int(m.sum()), _by_label(m, df["label"]),
                             df.loc[m, "job_type"].replace("", "(empty)").mode().iloc[0]))
    table = pd.DataFrame(rows, columns=["variable", "end", "value", "posts", LABEL_SHORT, "most common job_type"])
    return table.set_index("variable").rename_axis("variable (train)")


# --- 2, 3. Không hợp lệ, không đồng nhất ---------------------------------------------------------
def _field_range(text, salary_type) -> tuple[float, float]:
    """(nhỏ nhất, lớn nhất) mức đọc được của MỘT trường lương, triệu đồng/tháng; NaN nếu không đọc được."""
    s = parse_salary(text, "", salary_type)
    vals = [v for v in (s.lo, s.hi) if not np.isnan(v)]
    return (min(vals), max(vals)) if vals else (np.nan, np.nan)


def salary_inverted(df: pd.DataFrame) -> pd.Series:
    """Mức nhỏ nhất của min_salary > mức lớn nhất của max_salary (trước khi salary.py đổi chỗ)."""
    lo = [_field_range(a, t)[0] for a, t in zip(df["min_salary"], df["salary_type"])]
    hi = [_field_range(b, t)[1] for b, t in zip(df["max_salary"], df["salary_type"])]
    return pd.Series(np.array(lo) > np.array(hi), index=df.index)


def salary_zero(df: pd.DataFrame) -> pd.Series:
    """Có ít nhất một trường lương mà số duy nhất đọc được là 0."""
    def zero_only(text) -> bool:
        values, _, saw_zero, _ = parse_field(text)
        return saw_zero and not values
    return df["min_salary"].map(zero_only) | df["max_salary"].map(zero_only)


def salary_format(text) -> str:
    """Dạng ghi của một trường lương: trống, số đồng có nhóm nghìn, số trần theo độ lớn, hoặc có chữ/đơn vị."""
    x = str(text).strip().lower()
    if not x:
        return "empty"
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", x):
        return "grouped VND (7.000.000)"
    if re.fullmatch(r"\d+(?:[.,]\d{1,2})?", x):
        v = float(x.replace(",", "."))
        return "bare < 100" if v < 100 else ("bare 100-999" if v < 1000 else "bare >= 1000")
    return "text or unit"


def job_groups(df: pd.DataFrame) -> pd.Series:
    """Danh sách nhóm ngành của mỗi tin (tách job_type theo ";"); tin trống → danh sách rỗng."""
    return df["job_type"].fillna("").map(lambda s: [g.strip() for g in s.split(";") if g.strip()])


def location_key(s: str) -> str:
    """Khóa so khớp cách viết: chữ thường, gộp khoảng trắng, "thành phố" ≡ "tp."."""
    s = re.sub(r"\s+", " ", str(s).lower()).strip()
    return re.sub(r"(^|, |- )thành phố ", r"\1tp. ", s)


def location_canonical(df: pd.DataFrame) -> pd.Series:
    """Cách viết phổ biến nhất trong nhóm cùng khóa location_key, cho từng tin."""
    loc = df["location"].fillna("")
    key = loc.map(location_key)
    return key.map(loc.groupby(key).agg(lambda s: s.value_counts().index[0]))


def location_variant(df: pd.DataFrame) -> pd.Series:
    """True nếu location khác cách viết phổ biến nhất của cùng địa điểm."""
    loc = df["location"].fillna("")
    return (loc != location_canonical(df)) & (loc != "")


def no_province(df: pd.DataFrame) -> pd.Series:
    """Không xác định được tỉnh/thành: không có dấu phẩy, hoặc phần sau dấu phẩy cuối đã bị che (<XXX>)."""
    loc = df["location"].fillna("")
    last = loc.str.split(",").str[-1].str.strip()
    return (loc != "") & (~loc.str.contains(",") | last.str.contains("<XXX>", regex=False))


class Check(NamedTuple):
    kind: str                               # outlier / invalid / inconsistent / note
    flag: Callable[[pd.DataFrame], pd.Series]
    example: Callable[[pd.DataFrame], str]  # ví dụ từ tin bị đánh dấu đầu tiên (chỉ trường không có thông tin cá nhân)
    handling: str


def _first(cols: tuple[str, ...]) -> Callable[[pd.DataFrame], str]:
    def show(rows: pd.DataFrame) -> str:
        if rows.empty:
            return "-"
        r = rows.iloc[0]
        return "; ".join(f'{c}="{r[c]}"' for c in cols)
    return show


def _value_pair(rows: pd.DataFrame) -> str:
    return "-" if rows.empty else f'"{rows.iloc[0]["location"]}"'


def _variant_example(canonical: pd.Series) -> Callable[[pd.DataFrame], str]:
    """Ví dụ "cách viết khác" -> "cách viết phổ biến", ưu tiên địa điểm không bị che."""
    def show(rows: pd.DataFrame) -> str:
        if rows.empty:
            return "-"
        clear = rows[~rows["location"].str.contains("<XXX>", regex=False)]
        r = (clear if len(clear) else rows).iloc[0]
        return f'"{r["location"]}" vs "{canonical[r.name]}"'
    return show


def checks(df: pd.DataFrame) -> dict[str, Check]:
    """Các kiểm tra của bảng B13, theo thứ tự. Cờ ngoại lệ IQR lấy từ iqr_outliers."""
    num = numeric_values(df)
    _, out = iqr_outliers(num, df["label"])
    vac_filled = df["vacancy"].astype(str).str.strip() != ""
    age_lo, age_hi = AGE_RANGE
    ages = num[["min_age", "max_age"]]
    groups = job_groups(df)
    salary_cols = ("min_salary", "max_salary", "salary_type")
    bare_mid = (df["min_salary"].map(salary_format).eq("bare 100-999") | df["max_salary"].map(salary_format)
                .eq("bare 100-999"))
    unreadable = ~df["salary_status"].isin(["ok", "empty"])
    keep = "Keep (descriptive check, not a deletion rule)"
    raw = {"vacancy": ("vacancy",), "min_age": ("min_age",), "max_age": ("max_age",),
           "salary_lo": ("min_salary", "salary_type"), "salary_hi": ("max_salary", "salary_type")}
    return {
        **{f"IQR outlier: {c}": Check("outlier", lambda d, c=c: out[c], _first(raw[c]), keep) for c in NUMERIC},
        "vacancy is not a number": Check(
            "invalid", lambda d: vac_filled & num["vacancy"].isna(), _first(("vacancy",)),
            "Already NaN via to_numeric (looks like a salary typed into vacancy); reported to the data owner"),
        f"vacancy = {VACANCY_PLACEHOLDER} (placeholder)": Check(
            "invalid", lambda d: num["vacancy"] == VACANCY_PLACEHOLDER, _first(("vacancy", "job_type")),
            "Treat as missing if vacancy becomes a feature; reported to the data owner"),
        f"age outside [{age_lo}, {age_hi}]": Check(
            "invalid", lambda d: ((ages < age_lo) | (ages > age_hi)).any(axis=1), _first(("min_age", "max_age")),
            f"Keep; clip to {age_hi} or set missing if age becomes a feature"),
        f"min_age {age_lo}-{ADULT_AGE - 1} (minor worker)": Check(
            "note", lambda d: num["min_age"].between(age_lo, ADULT_AGE - 1), _first(("min_age", "max_age", "job_type")),
            "Valid by law (restricted work); keep"),
        "min_age > max_age": Check(
            "invalid", lambda d: num["min_age"] > num["max_age"], _first(("min_age", "max_age")), "Swap if any appear"),
        "min_age = max_age": Check(
            "note", lambda d: num["min_age"] == num["max_age"], _first(("min_age", "max_age")), "Valid (one exact age); keep"),
        "salary min > max after normalization": Check(
            "invalid", salary_inverted, _first(salary_cols),
            "salary.py swaps the bounds; most cases are a small bare number in min_salary, so the low bound is "
            "doubtful; reported to the data owner"),
        "salary = 0": Check("invalid", salary_zero, _first(salary_cols), "salary.py treats 0 as not given"),
        "salary unreadable: bare 100-999 per month (unit unknown)": Check(
            "invalid", lambda d: unreadable & bare_mid, _first(salary_cols),
            "NaN (status out_of_range): 500 could be 500 thousand or 500 million"),
        "salary unreadable: outside 0.5-500 million/month after conversion": Check(
            "invalid", lambda d: unreadable & ~bare_mid, _first(salary_cols), "NaN (status out_of_range)"),
        "job_type: several groups joined by ';'": Check(
            "inconsistent", lambda d: groups.map(len) > 1, _first(("job_type",)),
            "Split on ';' into the 27 groups (multi-hot) instead of using the joined string"),
        f"job_type: {MANY_GROUPS}+ groups selected": Check(
            "inconsistent", lambda d: groups.map(len) >= MANY_GROUPS, lambda r: "-" if r.empty else
            f"{len(job_groups(r.iloc[[0]]).iloc[0])} groups, starting \"{r.iloc[0]['job_type'][:40]}...\"",
            "Treat as 'unspecified' (selecting nearly every group carries no information)"),
        "job_type: same group listed twice": Check(
            "inconsistent", lambda d: groups.map(lambda g: len(g) != len(set(g))), lambda r: "-" if r.empty else
            ", ".join(g for g in pd.Series(job_groups(r.iloc[[0]]).iloc[0]).value_counts().loc[lambda s: s > 1].index)
            + " (twice)", "Deduplicate after splitting"),
        "location: other spelling of the same place": Check(
            "inconsistent", location_variant, _variant_example(location_canonical(df)),
            "Normalize case and 'Thành phố' -> 'TP.' before grouping"),
        "location: old district name (Quận 2 / Quận 9 without TP. Thủ Đức)": Check(
            "inconsistent", lambda d: d["location"].str.match(OLD_DISTRICT_RE), _value_pair,
            "Map to 'TP. Thủ Đức - Quận 2/9, TP.HCM'"),
        "location: province unknown (masked or missing)": Check(
            "inconsistent", no_province, _value_pair, "Use 'unknown' province; cannot be recovered (masked by ViReCAX)"),
        "salary_type hour/day but amount is a monthly salary": Check(
            "inconsistent",
            lambda d: d["salary_type"].isin(["Theo giờ", "Theo ngày"]) & d["salary_period"].eq("month"),
            _first(salary_cols), "salary.py re-reads these as monthly (see H4_salary_status.md)"),
    }


def run_checks(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Bảng B13 (mỗi dòng một loại vấn đề) và cờ của từng kiểm tra."""
    rows, flags = [], {}
    for name, chk in checks(df).items():
        flag = chk.flag(df).fillna(False).astype(bool)
        flags[name] = flag
        rows.append((name, chk.kind, int(flag.sum()), round(flag.mean() * 100, 2), _by_label(flag, df["label"]),
                     chk.example(df[flag]), chk.handling))
    table = pd.DataFrame(rows, columns=["problem", "type", "posts", "% of train", LABEL_SHORT,
                                       "example (fields only, no personal data)", "handling / plan"])
    return table.set_index("problem").rename_axis("problem (train)"), flags


# --- Bảng phụ ------------------------------------------------------------------------------------
def job_group_table(df: pd.DataFrame) -> pd.DataFrame:
    """Số tin chứa mỗi nhóm ngành (một tin nhiều nhóm thì đếm vào mỗi nhóm, mỗi nhóm một lần)."""
    counts = job_groups(df).map(lambda g: sorted(set(g))).explode().dropna().value_counts()
    table = counts.rename("posts").to_frame()
    table.index.name = "job group (train)"
    return table


def salary_format_table(df: pd.DataFrame) -> pd.DataFrame:
    """Dạng ghi của min_salary theo salary_type (số tin)."""
    table = pd.crosstab(df["salary_type"].replace("", "(empty)"), df["min_salary"].map(salary_format))
    table.index.name = "salary_type \\ min_salary format"
    return table


def summary_counts(df: pd.DataFrame) -> dict[str, int]:
    """Các con số dẫn chứng trong phần mô tả (số giá trị khác nhau trước/sau gộp)."""
    jt, loc = df["job_type"].fillna(""), df["location"].fillna("")
    return {"job_type values": jt.nunique(), "job_type values (non-empty)": jt[jt != ""].nunique(),
            "job groups": job_groups(df).explode().dropna().nunique(),
            "location values": loc[loc != ""].nunique(),
            "location values after case + TP. normalization": loc[loc != ""].map(location_key).nunique()}


def _by_label(flag: pd.Series, labels: pd.Series) -> str:
    counts = flag.groupby(labels).sum().reindex(LABEL_ORDER, fill_value=0)
    return " / ".join(str(int(n)) for n in counts)


def _fmt(x) -> str:
    if isinstance(x, (int, np.integer)):
        return str(x)
    if pd.isna(x):
        return ""
    return f"{x:.2f}".rstrip("0").rstrip(".")


# --- Báo cáo -------------------------------------------------------------------------------------
NOTES = (
    "- Quy tắc IQR chỉ dùng để sàng lọc, không để xóa: `min_age` dồn ở 18–20 (IQR = 2) nên mọi tuổi từ 24 trở lên "
    "bị đánh dấu (764 tin), dù đó là tuổi hợp lệ (ví dụ việc giúp việc nhận người 50–57 tuổi); ngược lại `max_age` "
    "trải rộng nên không có ngoại lệ nào. Ngoại lệ thật nằm ở `vacancy` (999 là giá trị giữ chỗ, 3 ô là số tiền) và "
    "ở hai đầu của lương. Tỉ lệ ngoại lệ cao hơn ở WARNING: 12,4% tin có `vacancy` và 19,0% tin có lương thấp, so "
    "với 4,9% và 5,5% ở CLEAN.\n"
    "- Giá trị không hợp lệ rất ít (không có tuổi tối thiểu > tối đa, không có lương bằng 0; 4 tin tuổi tối đa 70, "
    "11 tin lương tối thiểu > tối đa, 43 tin lương không đọc được) nhưng dồn vào WARNING: 35/43 tin lương không "
    "đọc được, 8/11 tin lương ngược, 6/6 tin nhận người 16–17 tuổi. Vì WARNING được gán cho tin thiếu hoặc mập "
    "mờ thông tin, các lỗi nhập này chính là một phần tín hiệu, nên chỉ đánh dấu, không sửa hay bỏ tin.\n"
    "- `job_type` có 120 giá trị (kể cả trống) vì một tin chọn được nhiều ngành và mỗi tổ hợp thành một chuỗi mới; "
    "tách theo \";\" thì còn đúng 27 nhóm như thẻ dữ liệu. 7 tin chọn cả 27 nhóm và 15/16 tin lặp nhóm đều là "
    "WARNING. `location` có 393 cách viết, còn 382 sau khi gộp hoa/thường và \"Thành phố\"/\"TP.\"; 626 tin (7,4%) "
    "không còn tỉnh/thành do bị che. Đơn vị lương đổi theo `salary_type` (\"25\" theo giờ là 25 nghìn, "
    "\"7.000.000\" theo tháng là đồng), và 138 tin ghi theo giờ/ngày nhưng mức lương là lương tháng.\n"
)


def report(df: pd.DataFrame, version: str) -> str:
    """Nội dung B13_outliers_invalid.md."""
    df = prepare(df)
    num = numeric_values(df)
    iqr_table, _ = iqr_outliers(num, df["label"])
    table, flags = run_checks(df)
    counts = summary_counts(df)
    to_check = {name: df.loc[flags[name], "recruitment_id"].tolist() for name in (
        "vacancy is not a number", f"vacancy = {VACANCY_PLACEHOLDER} (placeholder)",
        f"age outside [{AGE_RANGE[0]}, {AGE_RANGE[1]}]", "salary min > max after normalization")}
    lines = "".join(f"- {name} ({len(ids)}): {', '.join(map(str, ids)) if ids else '-'}\n" for name, ids in to_check.items())
    return "".join([
        f"# B13: outliers, invalid and inconsistent values (train, {version})\n\n",
        "Checks only: no post in the v2 data is deleted or changed. Duplicates are covered by B9 (#9). "
        "`vacancy`, `min_age`, `max_age` via `pd.to_numeric`; low / high salary = `salary_lo` / `salary_hi` from "
        "`src/features/salary.py` (#17), million VND/month. Examples show only the checked fields (no title, body, "
        "name or phone).\n\n",
        "## B13 table\n\n",
        f"One row per problem. `{LABEL_SHORT}` = number of flagged posts in each label "
        f"(train: {_by_label(pd.Series(True, index=df.index), df['label'])}).\n\n",
        md_table(table), "\n",
        f"## 1. Outliers (IQR rule, k = {IQR_K})\n\n",
        f"Outlier = value < Q1 - {IQR_K} x IQR or > Q3 + {IQR_K} x IQR, on posts with a value. `% <label>` = "
        "flagged / posts of that label with a value.\n\n",
        md_table(iqr_table), "\n",
        f"Largest {TOP_EXTREMES} distinct values (and smallest for salary):\n\n", md_table(extremes(num, df)), "\n",
        "## 2. Invalid values\n\n",
        f"Age range [{AGE_RANGE[0]}, {AGE_RANGE[1]}]: {AGE_RANGE[0]} = minimum working age (Labour Code 2019); "
        f"{AGE_RANGE[1]} = the highest retirement age (62 from 2028) plus a margin. Inverted salary: each salary "
        "field is read on its own with `salary.py`, and the smallest amount in `min_salary` is compared with the "
        "largest in `max_salary` (`parse_salary` swaps inverted bounds, so the check must come before it). Counts "
        "are in the B13 table.\n\n",
        "## 3. Inconsistent values\n\n",
        f"`job_type`: {counts['job_type values']} distinct strings including the empty one "
        f"({counts['job_type values (non-empty)']} non-empty), but only {counts['job groups']} job groups once the "
        "strings are split on \";\": a post can select several groups, and each combination becomes a new string. "
        "Posts containing each group:\n\n",
        md_table(job_group_table(df)), "\n",
        f"`location`: {counts['location values']} distinct strings, "
        f"{counts['location values after case + TP. normalization']} after lower-casing and treating "
        "\"Thành phố\" as \"TP.\".\n\n",
        "Salary units depend on `salary_type`: the same field holds full VND for monthly pay, but bare thousands "
        "for hourly or daily pay (\"25\" per hour = 25 thousand VND). Format of `min_salary` by `salary_type`:\n\n",
        md_table(salary_format_table(df)), "\n",
        "## Posts to report to the data owner (recruitment_id)\n\n", lines, "\n",
        "## Nhận xét\n\n", NOTES,
    ])


if __name__ == "__main__":
    import sys

    from src.data.split import VERSION, load_data

    sys.stdout.reconfigure(encoding="utf-8")    # giá trị là chữ tiếng Việt; console Windows cp1252 sẽ lỗi
    text = report(load_data("train"), VERSION)
    out = FIGURES_DIR / "B13_outliers_invalid.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {out.name} to {FIGURES_DIR}")
