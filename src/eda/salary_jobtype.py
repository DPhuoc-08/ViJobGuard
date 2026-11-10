"""EDA lương và ngành nghề theo nhãn (#19, hình H4, mục 4.3 của báo cáo). Chỉ dùng train.

Panel (a): lương trung điểm (triệu đồng/tháng, từ `salary.py` của #17) theo nhãn, biểu đồ hộp trên
thang log, kèm tỷ lệ tin không có lương ở mỗi nhãn. "Không có lương" = salary_mid là NaN, tức mọi trạng
thái khác "ok" (trống, thỏa thuận, không đọc được, ngoài khoảng hợp lý): đúng dòng `unreadable` của
`H4_salary_status.md`.
Panel (b): 10 ngành (`job_type`) nhiều tin nhất, mỗi ngành một cột chồng tỷ lệ ba nhãn. Giá trị
`job_type` dùng nguyên văn (dấu phẩy là một phần tên ngành, như "Kế toán, thu ngân"); tin trống
`job_type` không được xếp hạng.

    python -m src.eda.salary_jobtype     # ghi H4_salary_jobtype.png, H4_salary_jobtype.md
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

from src.eda.missing import md_table
from src.features.salary import add_salary_columns
from src.viz.style import FIGURES_DIR, LABEL_COLORS, LABEL_ORDER, apply_style, save_fig

TOP_JOBS = 10
LOG_TICKS = (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500)
NOTES = (
    "- Mức lương gần như không tách được ba nhãn: trung vị lương trung điểm là 8,3 (CLEAN), 9,0 (WARNING) và "
    "8,7 (SEEDING) triệu đồng/tháng, WARNING trải rộng hơn (Q1–Q3 7,75–12,5); WARNING và SEEDING đều có nhiều "
    "tin lương rất cao hơn CLEAN (trung điểm từ 30 triệu: 4,7% và 3,3% so với 1,1% tin có lương). "
    "Tín hiệu mạnh là việc không có lương: 26,9% tin WARNING so với 4,2% CLEAN và 3,8% SEEDING.\n"
    "- Tỷ lệ nhãn khác rõ theo ngành: \"Lái xe, phụ xe\" (58% WARNING; 52,6% nếu mỗi cụm tin gần trùng chỉ tính "
    "một tin, so với 31,6% của toàn train cũng tính theo cụm) và \"Kế toán, thu ngân\" (48%) cao hơn "
    "nhiều so với tỷ lệ WARNING chung 32,8%; \"Nhân viên Nhà hàng, khách sạn, quán\" có 64% CLEAN (chung 43,3%); "
    "SEEDING cao nhất ở \"Lao động phổ thông khác\" (35%) và \"Kinh doanh\" (33%), so với chung 23,9%.\n"
    "- Không ngành nào gần như thuần một nhãn, nên ngành chỉ là tín hiệu phụ; vì lương khác nhau theo ngành, "
    "độ lệch lương so với trung vị của ngành (#22) có thể có ích hơn mức lương thô.\n"
)


def _vn(x, fmt: str) -> str:
    """Số theo cách viết tiếng Việt trên hình: 1.234 (nhóm nghìn), 4,2 (thập phân)."""
    return format(x, fmt).translate(str.maketrans({",": ".", ".": ","}))


def salary_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm các cột lương của #17 nếu chưa có (salary_mid, salary_status...)."""
    return df if "salary_mid" in df else add_salary_columns(df)


def no_salary_rate(df: pd.DataFrame) -> pd.Series:
    """% tin không có lương (salary_mid là NaN) theo nhãn, thêm "all"."""
    missing = df["salary_mid"].isna()
    rate = missing.groupby(df["label"]).mean().reindex(LABEL_ORDER)
    rate["all"] = missing.mean()
    return (rate * 100).round(1)


def salary_quantiles(df: pd.DataFrame) -> pd.DataFrame:
    """Số tin có lương, Q1 / trung vị / Q3 của salary_mid theo nhãn (triệu đồng/tháng)."""
    s = df.dropna(subset=["salary_mid"])
    g = s.groupby("label")["salary_mid"]
    table = pd.DataFrame({"posts with salary": g.size(), "Q1": g.quantile(0.25),
                          "median": g.median(), "Q3": g.quantile(0.75)}).reindex(LABEL_ORDER)
    table.loc["all"] = [len(s), *s["salary_mid"].quantile([0.25, 0.5, 0.75])]
    table["posts with salary"] = table["posts with salary"].astype(int)
    table.index.name = "salary_mid (million VND/month)"
    return table.round(2)


def top_jobtype_shares(df: pd.DataFrame, k: int = TOP_JOBS) -> pd.DataFrame:
    """k ngành nhiều tin nhất (bỏ job_type trống): số tin và % từng nhãn, xếp theo số tin giảm dần."""
    job = df["job_type"].fillna("").astype(str).str.strip()
    keep = job != ""
    counts = job[keep].value_counts()
    top = counts.index[:k]
    sub = keep & job.isin(top)
    shares = pd.crosstab(job[sub], df.loc[sub, "label"], normalize="index") * 100
    shares = shares.reindex(index=top, columns=list(LABEL_ORDER), fill_value=0.0)
    shares.insert(0, "posts", counts[top].astype(int))
    shares.index.name = "job_type (% of posts)"
    return shares.round(1)


def plot_salary_jobtype(df: pd.DataFrame, k: int = TOP_JOBS):
    """H4: (a) hộp lương trung điểm theo nhãn, thang log, kèm % không có lương; (b) cột chồng nhãn của top-k ngành."""
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.5]})

    # (a) lương trung điểm
    rate = no_salary_rate(df)
    data = [df.loc[(df["label"] == lab) & df["salary_mid"].notna(), "salary_mid"] for lab in LABEL_ORDER]
    box = ax_a.boxplot(data, widths=0.5, patch_artist=True,
                       medianprops={"color": "#1b1b1b", "lw": 1.5},
                       whiskerprops={"color": "#666666", "lw": 1}, capprops={"color": "#666666", "lw": 1},
                       flierprops={"marker": "o", "ms": 2, "mfc": "#999999", "mec": "none", "alpha": 0.5})
    for patch, lab in zip(box["boxes"], LABEL_ORDER):
        patch.set(facecolor=LABEL_COLORS[lab], alpha=0.35, edgecolor=LABEL_COLORS[lab], lw=1.2)
    ticks = [f"{lab.upper()}\n(có lương: {_vn(len(d), ',')})" for lab, d in zip(LABEL_ORDER, data)]
    ax_a.set_xticks(range(1, len(LABEL_ORDER) + 1), ticks)
    for i, lab in enumerate(LABEL_ORDER, start=1):     # % không có lương ghi phía trên mỗi hộp
        ax_a.text(i, 1.02, f"không có lương\n{_vn(rate[lab], '.1f')}%", transform=ax_a.get_xaxis_transform(),
                  ha="center", va="bottom", fontsize=9, color=LABEL_COLORS[lab], fontweight="bold")
    ax_a.set_yscale("log")
    lo, hi = np.nanmin(df["salary_mid"]), np.nanmax(df["salary_mid"])
    shown = [t for t in LOG_TICKS if lo / 2 <= t <= hi * 2]
    ax_a.yaxis.set_major_locator(FixedLocator(shown))
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.set_yticklabels([_vn(t, "g") for t in shown])
    ax_a.set_ylabel("Lương trung điểm (triệu đồng/tháng, thang log)")
    ax_a.set_title("(a) Lương trung điểm theo nhãn", fontsize=11, pad=38)
    ax_a.grid(axis="x", visible=False)

    # (b) top-k ngành, cột ngang chồng (tên ngành dài nên đặt ở trục y)
    shares = top_jobtype_shares(df, k)
    y = np.arange(len(shares))[::-1]
    left = np.zeros(len(shares))
    for lab in LABEL_ORDER:
        vals = shares[lab].to_numpy()
        ax_b.barh(y, vals, left=left, color=LABEL_COLORS[lab], label=lab.upper(), height=0.7)
        for yi, l, v in zip(y, left, vals):
            if v >= 8:
                ax_b.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
        left += vals
    # vạch đứt: tỷ lệ nhãn chung của train (ranh CLEAN | WARNING và WARNING | SEEDING), để thấy ngành nào lệch
    overall = df["label"].value_counts(normalize=True).reindex(LABEL_ORDER).cumsum()[:-1] * 100
    for x in overall:
        ax_b.axvline(x, color="#1b1b1b", lw=1, ls="--", alpha=0.7)
    names =[f"{name}  (n = {_vn(n, ',')})" for name, n in zip(shares.index, shares["posts"])]
    ax_b.set_yticks(y, names)
    ax_b.set_xlim(0, 100)
    ax_b.set_xlabel("Tỷ lệ nhãn trong ngành (%); vạch đứt = tỷ lệ chung của train")
    ax_b.set_title(f"(b) {k} ngành nhiều tin nhất", fontsize=11)
    ax_b.grid(axis="y", visible=False)
    ax_b.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.06), frameon=False)

    fig.suptitle("H4. Lương và ngành nghề theo nhãn (train)")
    fig.tight_layout()
    return fig


def report(df: pd.DataFrame, version: str, k: int = TOP_JOBS) -> str:
    """Nội dung H4_salary_jobtype.md: các bảng số liệu đứng sau hình, rồi nhận xét."""
    rate = no_salary_rate(df).to_frame("no salary (%)").T
    rate.index.name = ""
    shares = top_jobtype_shares(df, k)
    overall = (df["label"].value_counts(normalize=True).reindex(LABEL_ORDER) * 100).round(1)
    empty = int((df["job_type"].fillna("").astype(str).str.strip() == "").sum())
    return "".join([
        f"# H4: salary and job type by label (train, {version})\n\n",
        "Figure: `H4_salary_jobtype.png`. Salary = `salary_mid` from `src/features/salary.py` (#17), "
        "midpoint of the readable bounds in million VND/month. No salary = `salary_mid` is NaN "
        "(every status other than ok, same as `unreadable` in `H4_salary_status.md`).\n\n",
        md_table(rate), "\n", md_table(salary_quantiles(df)), "\n",
        f"Top {k} `job_type` values by number of posts ({empty} posts with an empty `job_type` are not ranked). "
        "Overall label share on train: " + ", ".join(f"{lab} {overall[lab]}%" for lab in LABEL_ORDER) + ".\n\n",
        md_table(shares), "\n## Nhận xét\n\n", NOTES])


if __name__ == "__main__":
    import sys

    from src.data.split import VERSION, load_data

    sys.stdout.reconfigure(encoding="utf-8")    # tên ngành là chữ tiếng Việt; console Windows cp1252 sẽ lỗi
    train = salary_frame(load_data("train"))
    png = save_fig(plot_salary_jobtype(train), "H4_salary_jobtype.png", close=True)
    text = report(train, VERSION)
    (FIGURES_DIR / "H4_salary_jobtype.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {png.name} and H4_salary_jobtype.md to {FIGURES_DIR}")
