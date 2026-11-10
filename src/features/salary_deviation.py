"""B10 (c) (#22): tin có lương lệch nhiều so với trung vị lương của ngành. Số liệu cho B10 (#50).

1. Lương = salary_mid (triệu đồng/tháng) của `salary.py` (#17). Tin không có lương (NaN) không lệch.
2. Gom tin theo `job_type` (nguyên văn, như H4 #19). Trung vị salary_mid của mỗi ngành tính **trên train**.
   Ngành có ít hơn MIN_POSTS tin có lương (kể cả `job_type` trống) dùng trung vị chung của train,
   vì trung vị của nhóm nhỏ không ổn định.
3. "Lệch nhiều" (ngưỡng theo ví dụ trong B10 (c): Tin có lương lệch nhiều so với trung vị của ngành #22,
   không chọn bằng cách so tỷ lệ theo nhãn): salary_mid > HIGH_RATIO × trung vị ngành.
   Tỷ số không phụ thuộc thang lương của ngành và trung vị bền với ngoại lai.
   Để đối chiếu (không dùng để chọn): (i) salary_mid > Q3 + 1,5·IQR của ngành; (ii) salary_mid < 1/HIGH_RATIO
   trung vị ngành (lệch thấp); (iii) salary_mid > HIGH_RATIO × trung vị chung, không gom ngành.
4. Tỷ lệ tin lệch nhiều theo nhãn, với hai mẫu số: mọi tin của nhãn, và chỉ tin có lương (để tách khỏi
   tín hiệu "không có lương" của H4).

Thống kê học từ train (`fit_job_stats`) rồi áp cho tập bất kỳ (`deviation_flags`), nên dùng được làm
đặc trưng ở Tuần 7 mà không rò rỉ: trong CV phải fit lại trong từng fold.

    python -m src.features.salary_deviation     # train → reports/progress1/figures/B10c_salary_deviation.md
"""
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.data.load import LABELS
from src.features.salary import add_salary_columns

HIGH_RATIO = 2.0      # lệch nhiều: lương > 2 × trung vị ngành
MIN_POSTS = 20        # ngành cần ít nhất chừng này tin có lương trên train để có trung vị riêng
IQR_K = 1.5
FLAGS = ("high", "high_iqr", "low", "high_global")
FLAG_NAMES = {
    "high": f"> {HIGH_RATIO:g} x job median (chosen)",
    "high_iqr": f"> job Q3 + {IQR_K:g} IQR",
    "low": f"< job median / {HIGH_RATIO:g}",
    "high_global": f"> {HIGH_RATIO:g} x overall median (no job grouping)",
}


class JobStats(NamedTuple):
    """Thống kê lương theo ngành học từ train. `table` có cột posts, median, q1, q3; chỉ gồm ngành đủ MIN_POSTS."""
    table: pd.DataFrame
    overall: pd.Series        # posts, median, q1, q3 của toàn train (dùng cho ngành nhỏ / trống)


def _job(df: pd.DataFrame) -> pd.Series:
    return df["job_type"].fillna("").astype(str).str.strip()


def _salary(df: pd.DataFrame) -> pd.DataFrame:
    return df if "salary_mid" in df else add_salary_columns(df)


def _summary(s: pd.Series) -> pd.Series:
    return pd.Series({"posts": int(s.size), "median": s.median(), "q1": s.quantile(0.25), "q3": s.quantile(0.75)})


def fit_job_stats(train: pd.DataFrame, min_posts: int = MIN_POSTS) -> JobStats:
    """Trung vị, Q1, Q3 của salary_mid theo job_type, chỉ trên tin có lương của train."""
    train = _salary(train)
    has = train["salary_mid"].notna()
    sal, job = train.loc[has, "salary_mid"], _job(train)[has]
    if sal.empty:
        raise ValueError("no post with a readable salary to fit job medians on")
    table = sal.groupby(job).apply(_summary).unstack()
    table = table[(table["posts"] >= min_posts) & (table.index != "")]
    table["posts"] = table["posts"].astype(int)
    return JobStats(table.sort_values("posts", ascending=False), _summary(sal))


def reference(df: pd.DataFrame, stats: JobStats) -> pd.DataFrame:
    """Với mỗi tin: median/q1/q3 tham chiếu (của ngành, hoặc của toàn train nếu ngành nhỏ) và cờ fallback."""
    job = _job(df)
    ref = stats.table.reindex(job)[["median", "q1", "q3"]].set_axis(df.index)
    fallback = ref["median"].isna()
    for col in ("median", "q1", "q3"):
        ref.loc[fallback, col] = stats.overall[col]
    ref["fallback"] = fallback
    return ref


def deviation_flags(df: pd.DataFrame, stats: JobStats, ratio: float = HIGH_RATIO) -> pd.DataFrame:
    """salary_ratio = salary_mid / trung vị ngành, và các cờ FLAGS (False khi không có lương)."""
    df = _salary(df)
    ref = reference(df, stats)
    sal = df["salary_mid"]
    out = pd.DataFrame(index=df.index)
    out["salary_ratio"] = sal / ref["median"]
    out["high"] = (out["salary_ratio"] > ratio).fillna(False)
    out["high_iqr"] = (sal > ref["q3"] + IQR_K * (ref["q3"] - ref["q1"])).fillna(False)
    out["low"] = (out["salary_ratio"] < 1 / ratio).fillna(False)
    out["high_global"] = (sal / stats.overall["median"] > ratio).fillna(False)
    out["has_salary"] = sal.notna()
    out["fallback"] = ref["fallback"]
    return out


def rate_table(flags: pd.DataFrame, labels, among_salary: bool) -> pd.DataFrame:
    """% tin có từng cờ theo nhãn (và "all"); among_salary=True thì mẫu số chỉ gồm tin có lương."""
    labels = pd.Series(list(labels), index=flags.index)
    base = flags["has_salary"] if among_salary else pd.Series(True, index=flags.index)
    rows = {}
    for flag in FLAGS:
        f = flags.loc[base, flag]
        lab = labels[base]
        rows[FLAG_NAMES[flag]] = [*(f.groupby(lab).mean().reindex(LABELS) * 100), f.mean() * 100]
    table = pd.DataFrame(rows, index=[*LABELS, "all"]).T.round(1)
    table.index.name = "% of posts with salary" if among_salary else "% of all posts"
    return table


def count_table(flags: pd.DataFrame, labels) -> pd.DataFrame:
    """Số tin theo nhãn: tổng, có lương, lệch nhiều (cờ chính), dùng trung vị chung (fallback)."""
    labels = pd.Series(list(labels), index=flags.index)
    g = flags.groupby(labels)
    table = pd.DataFrame({"posts": g.size(), "with salary": g["has_salary"].sum(),
                          "high (chosen)": g["high"].sum(),
                          "fallback median": (flags["fallback"] & flags["has_salary"]).groupby(labels).sum()})
    table = table.reindex(LABELS).fillna(0).astype(int)
    table.loc["all"] = table.sum()
    table.index.name = "number of posts"
    return table


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """KTC 95% Wilson cho tỷ lệ k/n (đúng hơn KTC chuẩn khi tỷ lệ nhỏ). Trả về theo %."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (100 * (centre - half), 100 * (centre + half))


def chosen_table(flags: pd.DataFrame, labels) -> pd.DataFrame:
    """Cờ chính theo nhãn, mẫu số = tin có lương: k / n, %, KTC 95% Wilson. Đây là ô của bảng B10."""
    labels = pd.Series(list(labels), index=flags.index)
    rows = {}
    for lab in [*LABELS, "all"]:
        m = flags["has_salary"] & ((labels == lab) if lab != "all" else True)
        k, n = int(flags.loc[m, "high"].sum()), int(m.sum())
        lo, hi = wilson_ci(k, n)
        rows[lab] = {"high / with salary": f"{k} / {n}", "%": round(100 * k / n, 1) if n else np.nan,
                     "95% CI": f"{lo:.1f}–{hi:.1f}"}
    table = pd.DataFrame(rows).T
    table.index.name = f"salary > {HIGH_RATIO:g} x job median"
    return table


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or "", *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(map(str, [i, *r])) + " |" for i, r in zip(df.index, df.astype(object).to_numpy())]
    return "\n".join(lines) + "\n"


NOTES = (
    "- Trong các tin có lương, tỷ lệ lương lớn hơn 2 lần trung vị của ngành là 9,6% ở WARNING (KTC 95% 8,4–11,0) "
    "và 6,1% ở SEEDING (5,1–7,2), so với 2,4% ở CLEAN (2,0–3,0): KTC không chồng nhau, WARNING gấp khoảng 4 lần CLEAN. "
    "Lệch thấp (dưới một nửa trung vị) hiếm ở mọi nhãn (1,3–4,4%), nên tín hiệu nằm ở phía lương cao.\n"
    "- So với ngưỡng 2 lần trung vị chung (không gom ngành), gom theo ngành gắn cờ ít tin hơn (5,3% so với 7,9%) "
    "nhưng tách nhãn rõ hơn (WARNING/CLEAN 9,6/2,4 ≈ 4,0 so với 12,8/4,3 ≈ 3,0). \"Kinh doanh\" chiếm 118/397 tin bị "
    "gắn cờ (khoảng lương hoa hồng rất rộng, như \"5–50 triệu\"); bỏ ngành này thì WARNING vẫn 8,1% so với CLEAN 1,9%, "
    "còn SEEDING giảm từ 6,1% xuống 3,9%. Độ rộng khoảng lương cũng góp phần: trong các tin bị gắn cờ, tỷ lệ có lương "
    "cao gấp từ 5 lần lương thấp trở lên là 38% ở CLEAN, 35% ở WARNING và 56% ở SEEDING (lương trung điểm của "
    "\"7–50 triệu\" là 28,5 nên dễ bị gắn cờ), vậy một phần tín hiệu ở SEEDING đến từ khoảng lương rộng.\n"
    "- Paper ViReCAX báo SEEDING và WARNING hay bị đoán thành CLEAN; baseline B8 của nhóm cũng vậy (warning → clean "
    "27,0%, seeding → clean 23,2%), và mô hình văn bản chỉ thấy lương như các token \"000\", không biết mức đó cao so với ngành. Vì vậy Tuần 7 sẽ thêm "
    "đặc trưng số `salary_ratio` (lương / trung vị ngành, fit lại trong từng fold) và cờ lệch nhiều cạnh TF-IDF, rồi đo "
    "ΔMacro F1 so với P0 và xem lỗi WARNING → CLEAN có giảm không.\n"
)


def report(train: pd.DataFrame, version: str) -> str:
    """Nội dung B10c_salary_deviation.md."""
    train = _salary(train)
    stats = fit_job_stats(train)
    flags = deviation_flags(train, stats)
    labels = train["label"]
    medians = stats.table.rename(columns={"posts": "posts with salary"}).round(2)
    medians["posts with salary"] = medians["posts with salary"].astype(int)
    medians.index.name = "job_type (train)"
    flagged = flags["high"]
    top = (train.loc[flagged].groupby(_job(train)[flagged].replace("", "(empty)")).size()
           .sort_values(ascending=False).head(10).rename("posts > 2 x median").to_frame())
    top.index.name = "job_type"
    # độ nhạy: bỏ ngành có nhiều tin bị gắn cờ nhất (medians vẫn fit trên toàn train)
    largest = top.index[0]
    keep = _job(train) != largest
    without = rate_table(flags[keep], labels[keep], among_salary=True).iloc[[0]]
    without.index = [f"{FLAG_NAMES['high']}, without \"{largest}\""]
    without.index.name = "% of posts with salary"
    o = stats.overall
    return "".join([
        f"# B10 (c): salary far above the job-type median (train, {version})\n\n",
        "Salary = `salary_mid` (million VND/month) from `src/features/salary.py` (#17); posts without salary are "
        "never flagged. Job type = `job_type` as written (as in H4). Medians, Q1, Q3 are computed on **train** "
        f"posts with salary. A job type needs at least {MIN_POSTS} such posts to get its own median; smaller or "
        f"empty job types use the overall train median ({o['median']:g}, Q1 {o['q1']:g}, Q3 {o['q3']:g}).\n\n",
        f"**Chosen threshold (the example given in #22, not selected by comparing label rates):** salary_mid > {HIGH_RATIO:g} x the job-type "
        "median. A ratio does not depend on the salary scale of the job type, and the median is robust to "
        "outliers. The other rows are shown for comparison only.\n\n",
        "## Cell for the B10 table\n\n", md_table(chosen_table(flags, labels)), "\n",
        "## All definitions\n\n", md_table(rate_table(flags, labels, among_salary=True)), "\n",
        md_table(rate_table(flags, labels, among_salary=False)), "\n", md_table(count_table(flags, labels)), "\n",
        f"## Job-type medians used ({len(stats.table)} job types with >= {MIN_POSTS} posts with salary)\n\n",
        md_table(medians), "\n## Job types of the flagged posts (top 10)\n\n", md_table(top), "\n",
        f"Sensitivity: the chosen flag without the job type with the most flagged posts.\n\n", md_table(without),
        "\n## Nhận xét\n\n", NOTES])


if __name__ == "__main__":
    import sys

    from src.data.split import VERSION, load_data
    from src.viz.style import FIGURES_DIR

    sys.stdout.reconfigure(encoding="utf-8")    # tên ngành là chữ tiếng Việt; console Windows cp1252 sẽ lỗi
    text = report(load_data("train"), VERSION)
    out = FIGURES_DIR / "B10c_salary_deviation.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {out}")
