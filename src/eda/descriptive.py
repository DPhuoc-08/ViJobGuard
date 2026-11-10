"""Thống kê mô tả và phân bố theo từng thuộc tính (#72, bảng B11 + hình H7, mục 3.1 của báo cáo). Chỉ dùng train.

B11 tổng quan: số tin mỗi tập (đọc từ `B2_funnel.md`), số thuộc tính (26 cột gốc của ViReCAX =
`recruitment_id` + 19 trường đầu vào + 6 cột nhãn), tỉ lệ thiếu chung. "Thiếu" = ô "" sau làm sạch nền,
đúng định nghĩa của H2 (`missing.py`): giá trị như "Không yêu cầu", "Khác" là có điền.

B11 biến số: `vacancy`, `min_age`, `max_age` ép sang số (`to_numeric`, không ép được thì NaN); lương thấp /
lương cao là `salary_lo` / `salary_hi` của `salary.py` (#17), triệu đồng/tháng. Không dùng `to_numeric` cho
lương: chỉ khoảng 6% ô `min_salary` có điền là số trần, còn lại là "8 triệu", "8.000.000 - 10.000.000"...
Mỗi biến có hai tỉ lệ thiếu: "% empty" = ô gốc trống (như H2), "% missing" = không có giá trị số (trống,
không ép được số, hoặc lương không đọc được: số trần 100–999 theo tháng không rõ nghìn hay triệu, hay chỉ đọc
được một cận). Phương sai là phương sai mẫu (chia n − 1);
Q1, Q3 theo nội suy tuyến tính của pandas; IQR = Q3 − Q1.

H7: histogram 5 biến số (lương theo thang log), biểu đồ cột cho 5 trường phân loại và 10 giá trị nhiều nhất
của `job_type`, `location` (nguyên văn, như H4). Trường văn bản tự do (`title`, `body`, `benefit`,
`certification`) để sang #75, #76.

    python -m src.eda.descriptive     # ghi B11_descriptive.md, H7_attribute_dist.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

from src.data.load import EXPECTED_COLS
from src.data.text import DEFAULT_ORDER, LABEL_COLS
from src.eda.missing import md_table
from src.eda.salary_jobtype import LOG_TICKS, _vn
from src.features.salary import add_salary_columns
from src.viz.style import FIGURES_DIR, LABEL_ORDER, apply_style, save_fig

FUNNEL_MD = FIGURES_DIR / "B2_funnel.md"

# biến số -> (trường gốc để tính "% empty", nhãn tiếng Việt trên hình)
NUMERIC = {
    "vacancy": ("vacancy", "Số lượng tuyển (người)"),
    "min_age": ("min_age", "Tuổi tối thiểu"),
    "max_age": ("max_age", "Tuổi tối đa"),
    "salary_lo": ("min_salary", "Lương thấp (triệu đồng/tháng)"),
    "salary_hi": ("max_salary", "Lương cao (triệu đồng/tháng)"),
}
TO_NUMERIC = ("vacancy", "min_age", "max_age")
LOG_SCALE = ("salary_lo", "salary_hi")
STAT_COLS = ("values", "% empty", "% missing", "mean", "median", "variance", "min", "max", "Q1", "Q3", "IQR")

CATEGORICAL = ("salary_type", "contact_type", "gender", "education", "experience")
TOP_FIELDS = ("job_type", "location")
TOP_K = 10
FREE_TEXT = ("title", "body", "benefit", "certification")
# trường có thứ tự tự nhiên thì vẽ theo thứ tự đó, giá trị lạ (nếu có) xếp sau; các trường khác xếp theo số tin
ORDINAL = {
    "education": ("Trung học", "Trung cấp/Nghề", "Cao đẳng", "Đại học", "Sau đại học", "Khác"),
    "experience": ("Không yêu cầu", "< 1 năm", "1-2 năm", "2-3 năm", "3-5 năm", "5-10 năm", "> 10 năm"),
}
EMPTY = "(trống)"

# loại của 19 trường đầu vào (cộng lại đủ 19, kiểm tra trong test)
FIELD_KIND = {
    **{f: "numeric (to_numeric)" for f in TO_NUMERIC},
    "min_salary": "salary text (salary.py)", "max_salary": "salary text (salary.py)",
    **{f: "categorical (few values)" for f in CATEGORICAL},
    "job_type": "multi-select",             # nhiều nhóm ngành nối bằng ";" (B13, #73); field_summary ghi số nhóm
    "location": "categorical (many values)",
    **{f: "free text (#75, #76)" for f in FREE_TEXT},
    "company_name": "name (free text)", "phone": "masked by ViReCAX", "contact_name": "masked by ViReCAX",
}

BAR = "#2a78d6"        # một chuỗi số liệu -> một màu (bậc 5 của thang xanh trong H2)
BAR_EMPTY = "#adb5bd"  # nhóm (trống): xám, chỉ làm nền so sánh
INK, INK_MUTED = "#1b1b1b", "#555555"


# --- B11 tổng quan ------------------------------------------------------------------------------
def read_funnel(path: Path = FUNNEL_MD) -> pd.DataFrame:
    """Đọc bảng B2 (Markdown) thành DataFrame số nguyên, chỉ mục = bước, cột = train/val/test/total."""
    rows = [line.strip().strip("|").split("|") for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.startswith("|") and not line.startswith("|---")]
    header, *body = [[c.strip() for c in r] for r in rows]
    table = pd.DataFrame([r[1:] for r in body], index=[r[0] for r in body], columns=header[1:]).astype(int)
    table.index.name = header[0]
    return table


def split_sizes(funnel: pd.DataFrame) -> pd.DataFrame:
    """Số tin mỗi tập: gốc ViReCAX và sau khử trùng (bản hiện hành), lấy từ B2."""
    raw = funnel.loc[funnel.index.str.startswith("raw")].iloc[0]
    kept = funnel.loc[funnel.index.str.startswith("kept")].iloc[0]
    table = pd.DataFrame({"raw (ViReCAX)": raw, kept.name: kept})
    table.index.name = "split"
    return table


def missing_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Tỉ lệ ô trống chung (%), cho 19 trường đầu vào, 6 cột nhãn và cả 26 cột gốc; thêm % tin có ít nhất một ô trống."""
    groups = {"19 input fields": list(DEFAULT_ORDER), "6 label columns": list(LABEL_COLS),
              "all 26 original columns": list(EXPECTED_COLS)}
    rows = {}
    for name, cols in groups.items():
        empty = df[cols].eq("")
        rows[name] = {"columns": len(cols), "% empty cells": empty.to_numpy().mean() * 100,
                      "% posts with >= 1 empty": empty.any(axis=1).mean() * 100}
    table = pd.DataFrame(rows).T
    table["columns"] = table["columns"].astype(int)
    table.index.name = "columns (train)"
    return table.round(1)


def field_summary(df: pd.DataFrame) -> pd.DataFrame:
    """19 trường đầu vào: loại, % trống, số giá trị khác nhau (không tính ô trống). job_type ghi thêm số nhóm ngành."""
    rows = {f: {"kind": FIELD_KIND[f], "% empty": round(df[f].eq("").mean() * 100, 1),
                "distinct values": df.loc[df[f] != "", f].nunique()} for f in DEFAULT_ORDER}
    rows["job_type"]["kind"] = f"multi-select, {job_groups(df['job_type']).explode().dropna().nunique()} groups (B13)"
    table = pd.DataFrame(rows).T
    table.index.name = "input field (train)"
    return table


def job_groups(series: pd.Series) -> pd.Series:
    """job_type là trường đa lựa chọn: danh sách nhóm ngành của mỗi tin (tách theo ";"), tin trống → []."""
    return series.fillna("").astype(str).map(lambda s: [g.strip() for g in s.split(";") if g.strip()])


# --- B11 biến số --------------------------------------------------------------------------------
def numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """5 biến số dạng float: vacancy, min_age, max_age qua to_numeric; salary_lo, salary_hi qua salary.py."""
    if "salary_lo" not in df:
        df = add_salary_columns(df)
    out = pd.DataFrame({c: pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce") for c in TO_NUMERIC},
                       index=df.index)
    out["salary_lo"] = df["salary_lo"].astype(float)
    out["salary_hi"] = df["salary_hi"].astype(float)
    return out


def describe(values: pd.Series, raw: pd.Series) -> dict:
    """Một dòng thống kê: số giá trị, % ô gốc trống, % không có giá trị số, mean ... IQR (bỏ NaN)."""
    v = values.dropna()
    q1, q3 = (v.quantile(0.25), v.quantile(0.75)) if len(v) else (np.nan, np.nan)
    return {"values": len(v), "% empty": round(raw.eq("").mean() * 100, 1),
            "% missing": round(values.isna().mean() * 100, 1),
            "mean": v.mean(), "median": v.median(), "variance": v.var(ddof=1), "min": v.min(), "max": v.max(),
            "Q1": q1, "Q3": q3, "IQR": q3 - q1}


def numeric_table(df: pd.DataFrame, num: pd.DataFrame | None = None) -> pd.DataFrame:
    """Bảng chung: mỗi biến số một dòng."""
    num = numeric_frame(df) if num is None else num
    table = pd.DataFrame({c: describe(num[c], df[raw]) for c, (raw, _) in NUMERIC.items()}).T[list(STAT_COLS)]
    table["values"] = table["values"].astype(int)
    table.index.name = "variable (train)"
    return table.astype(object).map(_fmt)


def numeric_by_label(df: pd.DataFrame, num: pd.DataFrame | None = None) -> pd.DataFrame:
    """Bảng tách theo nhãn: dòng = (biến, nhãn), theo thứ tự NUMERIC rồi LABEL_ORDER."""
    num = numeric_frame(df) if num is None else num
    rows = {}
    for c, (raw, _) in NUMERIC.items():
        for lab in LABEL_ORDER:
            m = df["label"] == lab
            rows[f"{c} / {lab}"] = describe(num.loc[m, c], df.loc[m, raw])
    table = pd.DataFrame(rows).T[list(STAT_COLS)]
    table["values"] = table["values"].astype(int)
    table.index.name = "variable / label (train)"
    return table.astype(object).map(_fmt)


def _fmt(x) -> str:
    """Số nguyên giữ nguyên; số thực làm tròn 2 chữ số, bỏ số 0 thừa (8.50 -> 8.5)."""
    if isinstance(x, (int, np.integer)):
        return str(x)
    if pd.isna(x):
        return ""
    return f"{x:.2f}".rstrip("0").rstrip(".")


# --- H7 ---------------------------------------------------------------------------------------
def category_counts(series: pd.Series, field: str | None = None, k: int | None = None) -> pd.Series:
    """Số tin mỗi giá trị. k = None: mọi giá trị, ô trống thành "(trống)" và luôn xếp cuối; trường trong ORDINAL
    theo thứ tự tự nhiên, còn lại theo số tin giảm dần. k = số: chỉ k giá trị có điền nhiều nhất.
    Bằng số tin thì xếp theo tên (thứ tự Unicode), để kết quả như nhau trên mọi máy (value_counts không cố định
    thứ tự các giá trị bằng nhau)."""
    s = series.fillna("").astype(str).str.strip()
    filled = _ranked(s[s != ""])
    if k is not None:
        return filled.head(k)
    if field in ORDINAL:
        order = [v for v in ORDINAL[field] if v in filled.index]
        filled = filled.reindex(order + [v for v in filled.index if v not in order])
    n_empty = int((s == "").sum())
    return pd.concat([filled, pd.Series({EMPTY: n_empty})]) if n_empty else filled


def _ranked(s: pd.Series) -> pd.Series:
    """Số tin mỗi giá trị, xếp theo số tin giảm dần rồi theo tên."""
    counts = s.value_counts()
    return counts.reindex(sorted(counts.index, key=lambda v: (-counts[v], v)))


def top_tie_note(series: pd.Series, k: int = TOP_K) -> str | None:
    """Câu ghi chú nếu hạng k bằng số tin với giá trị ngay sau nó (nên top-k phải phá hòa theo tên)."""
    s = series.fillna("").astype(str).str.strip()
    counts = _ranked(s[s != ""])
    if len(counts) <= k or counts.iloc[k - 1] != counts.iloc[k]:
        return None
    n = counts.iloc[k - 1]
    tied = [v for v, c in counts.items() if c == n]
    shown = [v for v in tied if v in counts.index[:k]]
    names = ", ".join(f'"{v}"' for v in tied)
    shown_names = ", ".join(f'"{v}"' for v in shown)
    verb = "is" if len(shown) == 1 else "are"
    return f"rank {k} is tied: {names} each have {n} posts; ties are broken by name, so {shown_names} {verb} shown."


def _int_hist(ax, v: pd.Series, cap: int | None = None) -> None:
    """Histogram số nguyên, mỗi giá trị một cột; cap: gộp mọi giá trị > cap vào một cột cuối."""
    v = v.dropna().round().astype(int)
    if cap is not None:
        over = int((v > cap).sum())
        v = v[v <= cap]
    counts = v.value_counts().sort_index()
    ax.bar(counts.index, counts.to_numpy(), width=0.85, color=BAR, edgecolor="white", linewidth=0.5)
    if cap is not None and over:
        # cột gộp đặt cách 4 đơn vị để tách khỏi phần trục thật; vạch chia 1, 5, 10, ... cap rồi "> cap"
        ax.bar(cap + 4, over, width=0.85, color=BAR, edgecolor="white", linewidth=0.5)
        ticks = [1, *range(5, cap + 1, 5)]
        ax.set_xticks([*ticks, cap + 4], [*map(str, ticks), f"> {cap}"])


def _log_hist(ax, v: pd.Series, n_bins: int = 40) -> None:
    v = v.dropna()
    bins = np.geomspace(v.min(), v.max() * 1.0001, n_bins + 1)
    ax.hist(v, bins=bins, color=BAR, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    shown = [t for t in LOG_TICKS if v.min() / 1.5 <= t <= v.max() * 1.5]
    ax.xaxis.set_major_locator(FixedLocator(shown))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([_vn(t, "g") for t in shown])


def _bars(ax, counts: pd.Series, n_total: int) -> None:
    """Cột ngang (nhãn dài nên đặt ở trục y), giá trị đầu tiên ở trên; ghi số tin và % trên tổng số tin."""
    y = np.arange(len(counts))[::-1]
    colors = [BAR_EMPTY if name == EMPTY else BAR for name in counts.index]
    ax.barh(y, counts.to_numpy(), height=0.7, color=colors)
    ax.set_yticks(y, counts.index)
    for yi, n in zip(y, counts.to_numpy()):
        ax.text(n, yi, f" {_vn(n, ',')} ({_vn(n / n_total * 100, '.1f')}%)", va="center", fontsize=8, color=INK_MUTED)
    ax.set_xlim(0, counts.max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Số tin")


def plot_attribute_dist(df: pd.DataFrame, num: pd.DataFrame | None = None, k: int = TOP_K):
    """H7: 5 histogram biến số + 5 trường phân loại + top-k job_type, location; 4 × 3 ô."""
    apply_style()
    num = numeric_frame(df) if num is None else num
    n = len(df)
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

    panels = [(f, category_counts(df[f], f), f) for f in CATEGORICAL]
    for f in TOP_FIELDS:
        n_empty = int(df[f].fillna("").astype(str).str.strip().eq("").sum())
        panels.append((f, category_counts(df[f], k=k), f"{f}: {k} giá trị nhiều nhất (trống {_vn(n_empty, ',')})"))
    for ax, (f, counts, title) in zip(axes[len(NUMERIC):], panels):
        _bars(ax, counts, n)
        ax.set_title(f"({next(letters)}) {title}", fontsize=11)

    fig.suptitle(f"H7. Phân bố theo từng thuộc tính (train, {_vn(n, ',')} tin)", y=1.0)
    fig.tight_layout()
    return fig


# --- Báo cáo -------------------------------------------------------------------------------------
NOTES = (
    "- Dữ liệu thiếu nhiều nhưng không đều: 18,2% ô của 19 trường đầu vào trống và 90,0% tin trống ít nhất một "
    "trường, chủ yếu ở `certification` (74,2%), `benefit` (67,7%) và `vacancy` (56,4%); 6 cột nhãn không trống ô "
    "nào. Với lương, \"% missing\" cao hơn \"% empty\" một chút (14,2% so với 13,5% ở lương thấp): 63 tin có điền "
    "`min_salary` nhưng không có lương thấp, gồm 41 tin không đọc được lương (trạng thái out_of_range, chủ yếu số "
    "trần 100–999 theo tháng, không rõ nghìn hay triệu) và 22 tin ghi số trần kiểu \"900\" cạnh lương cao vài "
    "triệu nên chỉ đọc được mức cao. Train không có tin nào ghi \"thỏa thuận\".\n"
    "- Các biến số lệch phải và có giá trị nhập sai, nên trung vị và IQR đáng tin hơn mean và variance: `vacancy` "
    "có trung vị 4 nhưng mean 9,43 và variance 1.850,6, do 147 tin ghi trên 30 người, trong đó 5 tin ghi 999 "
    "(bỏ 5 tin này thì variance còn 515,7), và 3 ô `vacancy` thực ra là số tiền (\"7.500.000\"); lương cao có "
    "trung vị 10 nhưng mean 14,32, max 500 triệu. Tuổi được ghi theo số tròn: trong số tin có ghi tuổi, "
    "52,4% có tuổi tối thiểu đúng 18 (41,1% trên toàn train) và 75,1% có tuổi tối đa là bội của 5.\n"
    "- Các trường phân loại dồn vào một giá trị: 88,0% lương theo tháng, 73,5% toàn thời gian, 62,2% không yêu "
    "cầu giới tính; `education` có 43,0% \"Khác\" và 25,1% trống, nên hơn hai phần ba số tin không cho biết trình "
    "độ (WARNING 76,1% so với CLEAN 64,6%). 10 chuỗi `job_type` nhiều nhất chiếm 75,7% số tin, đếm theo chuỗi "
    "nguyên văn; `job_type` là trường đa lựa chọn (27 nhóm ngành nối bằng \";\", xem B13), tách ra thì \"Bán hàng\" "
    "tăng từ 1.591 lên 1.625 tin. `location` là quận/huyện, "
    "63,4% tin ở TP.HCM và 14,2% đã bị ViReCAX che tên (\"Quận <XXX>\").\n"
)


def report(df: pd.DataFrame, version: str, funnel: pd.DataFrame, num: pd.DataFrame | None = None) -> str:
    """Nội dung B11_descriptive.md."""
    num = numeric_frame(df) if num is None else num
    sizes = split_sizes(funnel)
    if sizes.loc["train"].iloc[-1] != len(df):
        raise ValueError(f"B2 says {sizes.loc['train'].iloc[-1]} train posts but the data has {len(df)}")
    return "".join([
        f"# B11: descriptive statistics (train, {version})\n\n",
        "## Overview\n\n",
        "Posts per split, from `B2_funnel.md`:\n\n", md_table(sizes), "\n",
        f"Attributes: {len(EXPECTED_COLS)} original ViReCAX columns = `recruitment_id` + {len(DEFAULT_ORDER)} input "
        f"fields + {len(LABEL_COLS)} label columns (`label`, `explanation`, 4 aspect labels). The split files also "
        "carry columns added by the pipeline (`text_orig`, `text_base`, `text`, `cluster_id`, `cluster_size`, "
        "`max_sim_train`, `fold`, `split`), which are not counted.\n\n",
        "Missing = empty cell after base cleaning, as in H2 (`H2_missing.md` has the rate of each field by label):"
        "\n\n", md_table(missing_overview(df)), "\n", md_table(field_summary(df)), "\n",
        "## Numeric variables\n\n",
        "`vacancy`, `min_age`, `max_age`: `pd.to_numeric` (a value that cannot be converted counts as missing). "
        "Low / high salary: `salary_lo` / `salary_hi` from `src/features/salary.py` (#17), million VND/month; "
        "a bound that cannot be read is missing (salary status out_of_range, mostly a bare 100-999 monthly "
        "amount whose unit is unknown; or a bare number such as \"900\" next to a high bound of a few million, so "
        "only the high bound is read; train has no \"thỏa thuận\" post). `% empty` = the raw field is empty "
        "(`min_salary`, `max_salary` for salary), as in H2; `% missing` = no numeric value. "
        "Variance is the sample variance (n - 1); Q1, Q3 use linear interpolation; IQR = Q3 - Q1.\n\n",
        md_table(numeric_table(df, num)), "\n", "By label:\n\n", md_table(numeric_by_label(df, num)), "\n",
        "## Categorical attributes (figure `H7_attribute_dist.png`)\n\n",
        md_table(_long_counts(df)), "\n",
        f"Top {TOP_K} `job_type` and `location` values (as written, as in H4; equal counts ordered by name):\n\n",
        md_table(_top_table(df)), "\n", _top_notes(df), "\n",
        "## Nhận xét\n\n", NOTES,
    ])


def _long_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng dài cho 5 trường phân loại: trường, giá trị, số tin, %."""
    rows = []
    for f in CATEGORICAL:
        counts = category_counts(df[f], f)
        rows += [(f, v, int(c), round(c / len(df) * 100, 1)) for v, c in counts.items()]
    table = pd.DataFrame(rows, columns=["field", "value", "posts", "%"]).set_index("field")
    table.index.name = "field (train)"
    return table


def _top_notes(df: pd.DataFrame, k: int = TOP_K) -> str:
    """Ghi chú dưới bảng top-k: cách đếm job_type (đa lựa chọn) và hạng k bằng nhau (nếu có)."""
    groups = job_groups(df["job_type"])
    jt = df["job_type"].fillna("").astype(str).str.strip()
    top = category_counts(jt, k=1).index[0]
    n_split = int(groups.map(lambda g: top in g).sum())
    notes = [
        f"- `job_type` is counted by the full string as written. The field is multi-select: "
        f"{int((groups.map(len) > 1).sum())} posts join several of the {groups.explode().dropna().nunique()} job "
        f"groups with \";\", and each combination is its own string, so \"{top}\" has {int((jt == top).sum())} posts "
        f"as a string but {n_split} once the strings are split. Counts per group: B13 (`B13_outliers_invalid.md`, "
        "#73).\n"]
    for f in TOP_FIELDS:
        note = top_tie_note(df[f], k)
        if note:
            notes.append(f"- `{f}`: {note}\n")
    return "".join(notes)


def _top_table(df: pd.DataFrame, k: int = TOP_K) -> pd.DataFrame:
    rows = []
    for f in TOP_FIELDS:
        counts = category_counts(df[f], k=k)
        rows += [(f, v, int(c), round(c / len(df) * 100, 1)) for v, c in counts.items()]
    table = pd.DataFrame(rows, columns=["field", "value", "posts", "%"]).set_index("field")
    table.index.name = "field (train)"
    return table


if __name__ == "__main__":
    import sys

    from src.data.split import VERSION, load_data

    sys.stdout.reconfigure(encoding="utf-8")    # giá trị là chữ tiếng Việt; console Windows cp1252 sẽ lỗi
    train = add_salary_columns(load_data("train"))
    num = numeric_frame(train)
    png = save_fig(plot_attribute_dist(train, num), "H7_attribute_dist.png", close=True)
    text = report(train, VERSION, read_funnel(), num)
    (FIGURES_DIR / "B11_descriptive.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {png.name} and B11_descriptive.md to {FIGURES_DIR}")
