"""B12 + H10 (#77, mục 3.3 của báo cáo): tương quan giữa các thuộc tính, multicollinearity, biến quan trọng. Chỉ dùng train.

Không dùng `risk.py`; đầu vào là các trường có sẵn và `salary.py` (#17).

- Biến số (7): `min_age`, `max_age`, `vacancy` (qua `to_numeric`), `salary_lo`, `salary_hi` (qua `salary.py`,
  triệu đồng/tháng), `body_words` (số từ của `body`, tách theo khoảng trắng), `n_missing` (số trong 19 trường đầu
  vào bị trống, đúng định nghĩa của H2).
- H10: heatmap tương quan Spearman (các biến lệch phải, có ngoại lệ). Tính theo từng cặp trên các tin có đủ hai giá
  trị; số cặp dùng để tính ghi trong B12.
- VIF: trên các tin có đủ cả 7 giá trị, VIF_j = phần tử chéo thứ j của nghịch đảo ma trận tương quan, ngưỡng cảnh
  báo VIF > 5. Hai bản: Pearson trên giá trị gốc (cách làm thông thường) và Pearson trên hạng (khớp với Spearman, ít bị
  ngoại lệ chi phối). Không dùng statsmodels để khỏi thêm thư viện.
- Thuộc tính phân loại với nhãn: chi² (bảng k × 3, không hiệu chỉnh Yates) và Cramér's V. V thường dương giả khi nhiều
  nhóm, nên ngoài V còn tính V hiệu chỉnh (Bergsma 2013) và dùng nó để xếp hạng. Mỗi V cũng được tính lại trên một tin
  mỗi cụm gần trùng (tin đầu tiên của mỗi `cluster_id` theo thứ tự file), vì tin đăng lại làm tăng chi². `job_type` là
  trường đa lựa chọn (B13): tách theo ";" thành các nhóm ngành, mỗi nhóm một cờ 0/1 `job:<nhóm>` (bảng 2 × 3), như
  B13 đã chọn; nhóm lặp trong một tin chỉ tính một lần, tin chọn từ MAX_GROUPS nhóm trở lên coi là "không xác định"
  (mọi cờ nhóm bằng 0). Cờ thiếu của từng trường (19 cờ, bảng 2 × 3); trường không tin nào trống thì bỏ qua (không có phương sai).
- Biến số với nhãn: Kruskal-Wallis H, p, eta² = (H − k + 1) / (n − k) (k = 3 nhãn), cũng tính lại trên một tin mỗi cụm.
- B12 xếp hạng mọi biến theo "độ mạnh" trên cùng thang 0-1: V hiệu chỉnh cho biến phân loại, sqrt(eta²) cho biến số
  (cả hai là hệ số tương quan kiểu nhóm-với-biến; so sánh giữa hai loại chỉ là xấp xỉ). Ngưỡng Bonferroni = 0,05 chia
  số kiểm định.

    python -m src.eda.correlation     # ghi B12_correlation.md, H10_correlation_heatmap.png
"""
import sys
from math import sqrt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.data.text import DEFAULT_ORDER
from src.eda.descriptive import job_groups, numeric_frame
from src.eda.missing import md_table
from src.features.salary import add_salary_columns
from src.viz.style import FIGURES_DIR, LABEL_ORDER, apply_style, save_fig

NUM_VARS = ("min_age", "max_age", "vacancy", "salary_lo", "salary_hi", "body_words", "n_missing")
CAT_VARS = ("salary_type", "contact_type", "gender", "education", "experience")
VIF_WARN = 5.0
MAX_GROUPS = 20        # job_type: tin chọn từ số nhóm này trở lên coi là không xác định (B13)
JOB_PREFIX = "job:"
EMPTY = "(trống)"
ALPHA = 0.05
NOTES_HEADING = "## Nhận xét"


# --- dữ liệu ------------------------------------------------------------------------------------------
def numeric_data(df: pd.DataFrame) -> pd.DataFrame:
    """7 biến số của B12 (float, NaN nếu không có giá trị), cùng index với `df`."""
    num = numeric_frame(df)
    num["body_words"] = df["body"].fillna("").astype(str).str.split().map(len).astype(float)
    num["n_missing"] = df[list(DEFAULT_ORDER)].apply(lambda c: c.fillna("").astype(str).str.strip().eq("")).sum(axis=1)
    return num[list(NUM_VARS)].astype(float)


def categorical_data(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Mỗi thuộc tính phân loại dưới dạng chuỗi (trống → EMPTY), cộng một cờ 0/1 cho mỗi nhóm ngành của `job_type`
    (`job:<nhóm>`, tách theo ";", sắp theo tên) và 19 cờ thiếu `missing_<field>` (0/1)."""
    out = {}
    for f in CAT_VARS:
        out[f] = df[f].fillna("").astype(str).str.strip().replace("", EMPTY)
    groups = job_groups(df["job_type"]).map(lambda g: set(g) if len(set(g)) < MAX_GROUPS else set())
    for g in sorted(set().union(*groups)):
        out[f"{JOB_PREFIX}{g}"] = groups.map(lambda x: g in x).astype(int).astype(str)
    for f in DEFAULT_ORDER:
        out[f"missing_{f}"] = df[f].fillna("").astype(str).str.strip().eq("").astype(int).astype(str)
    return out


def one_per_cluster(df: pd.DataFrame) -> pd.Index:
    """Index của tin đầu tiên (theo thứ tự file) của mỗi `cluster_id`."""
    return df.index[~df["cluster_id"].duplicated()]


# --- thống kê -----------------------------------------------------------------------------------------
def spearman_matrix(num: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ma trận Spearman theo từng cặp (chỉ dùng các tin có đủ hai giá trị) và ma trận số cặp. Cặp có dưới 3 tin
    hoặc một biến hằng cho NaN."""
    cols = list(num.columns)
    rho = pd.DataFrame(np.nan, index=cols, columns=cols)
    npairs = pd.DataFrame(0, index=cols, columns=cols, dtype=int)
    for i, a in enumerate(cols):
        for b in cols[i:]:
            ok = num[a].notna() & num[b].notna()
            n = int(ok.sum())
            npairs.loc[a, b] = npairs.loc[b, a] = n
            if a == b:
                r = 1.0 if n else np.nan
            elif n >= 3 and num.loc[ok, a].nunique() > 1 and num.loc[ok, b].nunique() > 1:
                r = float(stats.spearmanr(num.loc[ok, a], num.loc[ok, b]).statistic)
            else:
                r = np.nan
            rho.loc[a, b] = rho.loc[b, a] = r
    return rho, npairs


def vif(num: pd.DataFrame, ranks: bool = False) -> tuple[pd.Series, int]:
    """VIF của từng biến trên các tin đủ giá trị ở mọi cột, và số tin dùng. ranks=True: tính trên hạng.
    Ma trận tương quan suy biến (hạng thiếu) → VIF = inf cho biến liên quan, không ném lỗi."""
    full = num.dropna()
    if len(full) < len(num.columns) + 1:
        raise ValueError(f"only {len(full)} complete rows for {len(num.columns)} variables")
    x = full.rank() if ranks else full
    with np.errstate(all="ignore"):
        corr = np.corrcoef(x.to_numpy(float), rowvar=False)
        try:
            diag = np.diag(np.linalg.inv(corr))
        except np.linalg.LinAlgError:
            diag = np.full(len(num.columns), np.inf)
    diag = np.where(np.isfinite(diag) & (diag > 0), diag, np.inf)
    return pd.Series(diag, index=num.columns, name="VIF"), len(full)


def cramers_v(table: pd.DataFrame) -> dict:
    """chi² (không Yates), dof, p, n, Cramér's V, V hiệu chỉnh (Bergsma) và tỉ lệ ô có số kỳ vọng < 5.
    Bảng sau khi bỏ hàng/cột toàn 0 mà còn dưới 2 hàng hoặc dưới 2 cột → trả NaN (không có gì để kiểm định)."""
    t = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    nan = {"chi2": np.nan, "dof": 0, "p": np.nan, "n": int(t.to_numpy().sum()), "V": np.nan, "V_adj": np.nan,
           "low_expected": np.nan}
    if t.shape[0] < 2 or t.shape[1] < 2:
        return nan
    chi2, p, dof, expected = stats.chi2_contingency(t.to_numpy(), correction=False)
    n = t.to_numpy().sum()
    r, c = t.shape
    phi2 = chi2 / n
    v = sqrt(phi2 / min(r - 1, c - 1))
    phi2_adj = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1))
    r_adj, c_adj = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    v_adj = sqrt(phi2_adj / min(r_adj - 1, c_adj - 1)) if min(r_adj, c_adj) > 1 else np.nan
    return {"chi2": float(chi2), "dof": int(dof), "p": float(p), "n": int(n), "V": v, "V_adj": v_adj,
            "low_expected": float((expected < 5).mean())}


def kruskal(values: pd.Series, labels: pd.Series) -> dict:
    """Kruskal-Wallis giữa các nhãn trên các tin có giá trị: H, p, n, eta² = (H − k + 1)/(n − k)."""
    ok = values.notna()
    groups = [values[ok & (labels == lab)].to_numpy() for lab in LABEL_ORDER]
    groups = [g for g in groups if len(g)]
    n, k = int(ok.sum()), len(groups)
    if k < 2 or len({*np.concatenate(groups)}) < 2:
        return {"H": np.nan, "p": np.nan, "n": n, "eta2": np.nan}
    h, p = stats.kruskal(*groups)
    eta2 = max(0.0, (h - k + 1) / (n - k))
    return {"H": float(h), "p": float(p), "n": n, "eta2": float(eta2)}


def categorical_vs_label(df: pd.DataFrame) -> pd.DataFrame:
    """Một dòng mỗi thuộc tính phân loại / cờ thiếu: kiểm định chi² với nhãn, trên toàn train và trên một tin mỗi cụm."""
    keep = one_per_cluster(df)
    rows = []
    for name, s in categorical_data(df).items():
        full = cramers_v(pd.crosstab(s, df["label"]).reindex(columns=list(LABEL_ORDER), fill_value=0))
        clu = cramers_v(pd.crosstab(s[keep], df.loc[keep, "label"]).reindex(columns=list(LABEL_ORDER), fill_value=0))
        rows.append({"variable": name, "kind": ("missing flag" if name.startswith("missing_") else
                                  "job group" if name.startswith(JOB_PREFIX) else "categorical"),
                     "levels": int(s.nunique()), **full, "V_cluster": clu["V"], "V_adj_cluster": clu["V_adj"],
                     "clusters": len(keep)})
    return pd.DataFrame(rows)


def numeric_vs_label(df: pd.DataFrame, num: pd.DataFrame) -> pd.DataFrame:
    """Một dòng mỗi biến số: Kruskal-Wallis với nhãn, trên toàn train và trên một tin mỗi cụm."""
    keep = one_per_cluster(df)
    rows = []
    for v in NUM_VARS:
        full = kruskal(num[v], df["label"])
        clu = kruskal(num.loc[keep, v], df.loc[keep, "label"])
        rows.append({"variable": v, "kind": "numeric", **full, "eta2_cluster": clu["eta2"], "n_cluster": clu["n"]})
    return pd.DataFrame(rows)


def ranking(cat: pd.DataFrame, numeric: pd.DataFrame) -> pd.DataFrame:
    """B12: mọi biến xếp theo độ mạnh (V hiệu chỉnh hoặc sqrt(eta²)), kèm giá trị tính trên một tin mỗi cụm và p."""
    a = pd.DataFrame({"variable": cat["variable"], "kind": cat["kind"], "strength": cat["V_adj"],
                      "strength_cluster": cat["V_adj_cluster"], "p": cat["p"], "n": cat["n"]})
    b = pd.DataFrame({"variable": numeric["variable"], "kind": "numeric",
                      "strength": numeric["eta2"].map(sqrt), "strength_cluster": numeric["eta2_cluster"].map(sqrt),
                      "p": numeric["p"], "n": numeric["n"]})
    out = pd.concat([a, b], ignore_index=True)
    out = out.sort_values(["strength", "variable"], ascending=[False, True], na_position="last").reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    out["bonferroni"] = ALPHA / out["p"].notna().sum()
    out["significant"] = out["p"] < out["bonferroni"]
    return out


# --- hình ----------------------------------------------------------------------------------------------
def plot_heatmap(rho: pd.DataFrame):
    """H10: heatmap Spearman nửa dưới, có số, thang đối xứng quanh 0."""
    apply_style()
    cols = list(rho.columns)
    n = len(cols)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    data = rho.to_numpy(float).copy()
    data[np.triu_indices(n, k=1)] = np.nan
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), cols, rotation=45, ha="right")
    ax.set_yticks(range(n), cols)
    ax.grid(False)
    for i in range(n):
        for j in range(i + 1):
            v = rho.iloc[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color="#555555")
            else:
                ax.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 else "#1b1b1b")
    ax.set_title("Spearman correlation between numeric attributes (train, pairwise)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
    fig.tight_layout()
    return fig


# --- báo cáo -------------------------------------------------------------------------------------------
def _f(x, nd=3) -> str:
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def _p(x) -> str:
    return "–" if x != x else ("< 0.001" if x < 0.001 else f"{x:.3f}")


def _fmt_vif(x) -> str:
    return "inf" if not np.isfinite(x) else f"{x:.2f}"


def render(df: pd.DataFrame, num: pd.DataFrame, rho: pd.DataFrame, npairs: pd.DataFrame, vifs: dict,
           cat: pd.DataFrame, numeric: pd.DataFrame, rank: pd.DataFrame, notes: str = "") -> str:
    n = len(df)
    lines = [
        "# B12: Tương quan giữa các thuộc tính, multicollinearity, biến quan trọng (#77)",
        "",
        f"Train v2, {n} tin, {df['cluster_id'].nunique()} cụm gần trùng. Không dùng `risk.py`. Biến số: `min_age`, "
        "`max_age`, `vacancy`, `salary_lo`, `salary_hi` (triệu đồng/tháng, qua `salary.py`), `body_words` (số từ của "
        "`body`), `n_missing` (số trường trống trong 19 trường đầu vào). Mọi tỉ lệ dưới đây có mẫu số ghi ở cột `n`.",
        "",
        "## B12a. Spearman theo từng cặp (H10) và số cặp dùng để tính",
        "",
        "Spearman rho (nửa dưới; hình: `H10_correlation_heatmap.png`):",
        "",
        md_table(rho.round(2).where(np.tril(np.ones(rho.shape, bool)), "").rename_axis("rho")),
        "Số tin có đủ cả hai biến (số cặp):",
        "",
        md_table(npairs.where(np.tril(np.ones(npairs.shape, bool)), "").rename_axis("pairs")),
        "## B12b. Multicollinearity (VIF)",
        "",
        f"VIF tính trên các tin có đủ 7 giá trị. Ngưỡng cảnh báo VIF > {VIF_WARN:g} (đánh dấu `*`).",
        "",
        "| Variable | " + " | ".join(f"{k} (n = {v[1]})" for k, v in vifs.items()) + " |",
        "|---|" + "---|" * len(vifs),
    ]
    for var in num.columns:
        cells = [f"{_fmt_vif(v[0][var])}{'*' if v[0][var] > VIF_WARN else ''}" for v in vifs.values()]
        lines.append(f"| {var} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## B12c. Thuộc tính phân loại, nhóm ngành và cờ thiếu với nhãn (chi², Cramér's V)",
        "",
        "`job:<nhóm>` là cờ 0/1 cho từng nhóm ngành của `job_type` (trường đa lựa chọn, tách theo \";\" như B13; tin "
        f"chọn từ {MAX_GROUPS} nhóm trở lên coi là không xác định).",
        "`V adj` = V hiệu chỉnh (Bergsma). `V cluster` = V hiệu chỉnh khi chỉ giữ một tin mỗi cụm gần trùng. "
        "`% cells E<5` = tỉ lệ ô có số kỳ vọng dưới 5 (trên 20% thì p không đáng tin).",
        "",
        "| Variable | Levels | n | chi2 | dof | p | V | V adj | V cluster | % cells E<5 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    # V adj bị chặn ở 0 nên nhiều dòng bằng nhau: xếp thêm theo tên, để thứ tự không đổi giữa các bản pandas (#224)
    for r in cat.sort_values(["V_adj", "variable"], ascending=[False, True], na_position="last").itertuples():
        lines.append(f"| {r.variable} | {r.levels} | {r.n} | {_f(r.chi2, 1)} | {r.dof} | {_p(r.p)} | {_f(r.V)} | "
                     f"{_f(r.V_adj)} | {_f(r.V_adj_cluster)} | {_f(100 * r.low_expected, 1)} |")
    lines += [
        "",
        "## B12d. Biến số với nhãn (Kruskal-Wallis)",
        "",
        "`n` = số tin có giá trị. `eta² cluster` = eta² khi chỉ giữ một tin mỗi cụm.",
        "",
        "| Variable | n | H | p | eta² | eta² cluster |",
        "|---|---|---|---|---|---|",
    ]
    for r in numeric.sort_values(["eta2", "variable"], ascending=[False, True], na_position="last").itertuples():
        lines.append(f"| {r.variable} | {r.n} | {_f(r.H, 1)} | {_p(r.p)} | {_f(r.eta2)} | {_f(r.eta2_cluster)} |")
    bonf = rank["bonferroni"].iloc[0]
    lines += [
        "",
        "## B12e. Xếp hạng độ mạnh quan hệ với nhãn",
        "",
        "Độ mạnh = V hiệu chỉnh (phân loại, cờ thiếu) hoặc sqrt(eta²) (biến số); so sánh giữa hai loại chỉ là xấp xỉ. "
        f"Ngưỡng Bonferroni = {ALPHA}/{int(rank['p'].notna().sum())} = {bonf:.4f}.",
        "",
        "| Rank | Variable | Kind | Strength | Strength (1 per cluster) | p | Significant (Bonferroni) |",
        "|---|---|---|---|---|---|---|",
    ]
    testable = rank[rank["strength"].notna()]
    for r in testable.itertuples():
        lines.append(f"| {r.rank} | {r.variable} | {r.kind} | {_f(r.strength)} | {_f(r.strength_cluster)} | "
                     f"{_p(r.p)} | {'yes' if r.significant else 'no'} |")
    constant = rank.loc[rank["strength"].isna(), "variable"].tolist()
    if constant:
        lines += ["", f"Not ranked (constant, no post has the field empty): {', '.join(constant)}."]
    lines += ["", NOTES_HEADING, "", notes.strip() or "(chưa viết)", ""]
    return "\n".join(lines)


def existing_notes(path=FIGURES_DIR / "B12_correlation.md") -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    return text.split(NOTES_HEADING, 1)[1] if NOTES_HEADING in text else ""


def run(df: pd.DataFrame) -> dict:
    """Mọi kết quả của B12 trên một DataFrame train (đã có cột `salary_*` hoặc chưa)."""
    if "salary_lo" not in df:
        df = add_salary_columns(df)
    num = numeric_data(df)
    rho, npairs = spearman_matrix(num)
    vifs = {"Pearson on raw values": (*vif(num),), "Pearson on ranks": (*vif(num, ranks=True),)}
    cat = categorical_vs_label(df)
    numeric = numeric_vs_label(df, num)
    return {"num": num, "rho": rho, "npairs": npairs, "vifs": vifs, "cat": cat, "numeric": numeric,
            "rank": ranking(cat, numeric)}


if __name__ == "__main__":
    from src.data.split import load_data

    sys.stdout.reconfigure(encoding="utf-8")
    train = add_salary_columns(load_data("train"))
    res = run(train)
    png = save_fig(plot_heatmap(res["rho"]), "H10_correlation_heatmap.png", close=True)
    text = render(train, res["num"], res["rho"], res["npairs"], res["vifs"], res["cat"], res["numeric"], res["rank"],
                  existing_notes())
    (FIGURES_DIR / "B12_correlation.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {png.name} and B12_correlation.md to {FIGURES_DIR}")
