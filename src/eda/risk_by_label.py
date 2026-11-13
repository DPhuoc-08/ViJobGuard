"""H5 + B10 (b) (#38): tần suất đặc trưng rủi ro theo nhãn, trên train. Mục 4.5 của báo cáo.

Đặc trưng lấy từ `risk.py` v1 (spec v1, #37), nhị phân hóa: tin "có" đặc trưng nếu có ít nhất 1 lần khớp.
- 6 đặc trưng từ khóa, thêm `pressure_any` = `urgency` hoặc `promise` (nhóm "từ thúc ép" của #35, cho B10 (b)).
- 19 cờ thiếu trường (cờ = trường rỗng, nên tỉ lệ trùng H2 #36); chỉ đưa vào bảng kiểm định cho đủ.

Với mỗi đặc trưng: bảng 2 × 3 (có / không × clean / warning / seeding), kiểm định chi² độc lập (dof = 2, không hiệu
chỉnh Yates vì bảng không phải 2 × 2) và Cramér's V = sqrt(chi² / (n · (min(2, 3) − 1))) = sqrt(chi² / n).
- Nhiều phép kiểm định cùng lúc nên so p với ngưỡng Bonferroni 0,05 / (số đặc trưng được kiểm định).
- Đặc trưng hằng (không tin nào có, hoặc mọi tin đều có) thì không kiểm định.
- Tin gần trùng (`cluster_id`) làm phồng tỉ lệ và chi², nên tính lại V trên một tin mỗi cụm (tin đứng đầu cụm theo
  thứ tự file train) để xem kết luận có giữ không.
Tỉ lệ theo nhãn có KTC Wilson 95%. Mẫu số của mỗi tỉ lệ là số tin train của nhãn đó.

Không học gì từ nhãn: `risk.py` là luật viết tay; bảng này chỉ mô tả, không dùng để chọn từ khóa.

    python -m src.eda.risk_by_label     # ghi H5_risk_by_label.png và H5_risk_by_label.md
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from src.data.review import wilson
from src.features.risk import KEYWORD_FEATURES, MISSING_COLS, extract_risk
from src.viz.style import FIGURES_DIR, LABEL_COLORS, LABEL_ORDER, apply_style, save_fig

PNG_NAME = "H5_risk_by_label.png"
MD_PATH = FIGURES_DIR / "H5_risk_by_label.md"
ALPHA = 0.05
PRESSURE = "pressure_any"
PLOT_FEATURES = KEYWORD_FEATURES + (PRESSURE,)
# Bảng màu nhóm (style.py) không đạt kiểm tra mù màu ở cặp clean/warning, nên thêm hoa văn làm mã hóa phụ.
HATCHES = {"clean": "", "warning": "///", "seeding": "..."}
FEATURE_NAMES = {
    "fee_request": "Đòi phí / đặt cọc",
    "doc_request": "Giấy tờ tùy thân",
    "doc_original": "Giấy tờ gốc",
    "offplatform_contact": "Liên hệ ngoài\nnền tảng",
    "urgency": "Gấp gáp",
    "promise": "Hứa hẹn",
    PRESSURE: "Từ thúc ép\n(gấp gáp hoặc hứa hẹn)",
}
NOTES_HEADING = "## Nhận xét"


def binary_features(texts: pd.Series) -> pd.DataFrame:
    """Đặc trưng 0/1: 6 từ khóa (> 0 lần khớp), pressure_any, 19 cờ thiếu trường; giữ index."""
    feats = extract_risk(texts)
    out = (feats[list(KEYWORD_FEATURES)] > 0).astype(int)
    out[PRESSURE] = ((feats["urgency"] > 0) | (feats["promise"] > 0)).astype(int)
    for c in MISSING_COLS:
        out[c] = feats[c].astype(int)
    out["n_missing"] = feats["n_missing"]
    return out


def rates_by_label(flags: pd.DataFrame, labels: pd.Series, features=PLOT_FEATURES) -> pd.DataFrame:
    """Dài: một dòng mỗi (đặc trưng, nhãn): k, n, pct, KTC Wilson (%)."""
    rows = []
    for f in features:
        for lab in LABEL_ORDER + ("all",):
            mask = labels.notna() if lab == "all" else labels == lab
            n, k = int(mask.sum()), int(flags.loc[mask, f].sum())
            lo, hi = wilson(k, n)
            rows.append({"feature": f, "label": lab, "k": k, "n": n, "pct": 100 * k / n if n else np.nan,
                         "lo": 100 * lo, "hi": 100 * hi})
    return pd.DataFrame(rows)


def chi2_test(flag: pd.Series, labels: pd.Series) -> dict:
    """Chi² độc lập trên bảng 2 × 3 và Cramér's V. Đặc trưng hằng trả NaN."""
    table = pd.crosstab(flag, labels).reindex(index=[0, 1], columns=list(LABEL_ORDER), fill_value=0)
    n = int(table.to_numpy().sum())
    if (table.sum(axis=1) == 0).any():
        return {"chi2": np.nan, "p": np.nan, "v": np.nan, "min_expected": np.nan, "n": n}
    chi2, p, _, expected = chi2_contingency(table.to_numpy(), correction=False)
    k = min(table.shape) - 1
    return {"chi2": float(chi2), "p": float(p), "v": float(np.sqrt(chi2 / (n * k))),
            "min_expected": float(expected.min()), "n": n}


def one_per_cluster(df: pd.DataFrame) -> pd.Index:
    """Index của tin đứng đầu mỗi cụm gần trùng, theo thứ tự file train."""
    return df.drop_duplicates("cluster_id", keep="first").index


def significance_table(flags: pd.DataFrame, labels: pd.Series, cluster_idx: pd.Index, features) -> pd.DataFrame:
    rows = []
    for f in features:
        full = chi2_test(flags[f], labels)
        clus = chi2_test(flags.loc[cluster_idx, f], labels.loc[cluster_idx])
        rows.append({"feature": f, **full, "v_cluster": clus["v"], "p_cluster": clus["p"]})
    out = pd.DataFrame(rows)
    tested = out["p"].notna()
    out["bonferroni"] = ALPHA / int(tested.sum())
    out["significant"] = tested & (out["p"] < out["bonferroni"])
    out["significant_cluster"] = out["p_cluster"].notna() & (out["p_cluster"] < out["bonferroni"])
    return out


def plot_rates(rates: pd.DataFrame):
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(PLOT_FEATURES))
    width = 0.26
    for j, lab in enumerate(LABEL_ORDER):
        r = rates[rates["label"] == lab].set_index("feature").loc[list(PLOT_FEATURES)]
        pos = x + (j - 1) * width
        ax.bar(pos, r["pct"], width=width * 0.92, color=LABEL_COLORS[lab], hatch=HATCHES[lab],
               edgecolor="white", linewidth=0.6, label=lab.upper())
        ax.errorbar(pos, r["pct"], yerr=[r["pct"] - r["lo"], r["hi"] - r["pct"]], fmt="none",
                    ecolor="#555555", elinewidth=0.9, capsize=2)
    ax.set_xticks(x, [FEATURE_NAMES[f] for f in PLOT_FEATURES])
    ax.set_ylabel("% tin của nhãn có đặc trưng")
    ax.set_title("H5. Tỉ lệ tin có đặc trưng rủi ro theo nhãn (train v2, risk.py v1)")
    ax.axvline(len(KEYWORD_FEATURES) - 0.5, color="#bbbbbb", linewidth=0.8, linestyle=":")
    ax.legend(title="Nhãn", frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(bottom=0)
    fig.text(0.01, -0.02, "Thanh lỗi: KTC Wilson 95%. Mẫu số: số tin train của từng nhãn. Tin có đặc trưng = ít nhất "
             "1 lần khớp.", fontsize=9, color="#555555")
    fig.tight_layout()
    return fig


def _num(x: float, digits: int = 1) -> str:
    return "–" if x != x else f"{x:.{digits}f}".replace(".", ",")


def _int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _p(p: float) -> str:
    if p != p:
        return "–"
    return "< 0,001" if p < 0.001 else _num(p, 3)


def render(rates: pd.DataFrame, tests: pd.DataFrame, n_by_label: pd.Series, n_missing_mean: pd.Series,
           n_clusters: int, notes: str = "") -> str:
    lab_cols = " | ".join(f"{lab} (n = {_int(n_by_label[lab])})" for lab in LABEL_ORDER)
    lines = [
        "# H5 + B10 (b): Tần suất đặc trưng rủi ro theo nhãn (#38)",
        "",
        f"Train v2, {_int(int(n_by_label.sum()))} tin. Đặc trưng từ `src/features/risk.py` v1 (`docs/feature_spec.md` "
        "v1); một tin \"có\" đặc trưng nếu có ít nhất 1 lần khớp. `pressure_any` = `urgency` hoặc `promise` (nhóm "
        "\"từ thúc ép\" của #35). Mỗi ô: % tin của nhãn có đặc trưng, KTC Wilson 95% trong ngoặc; mẫu số là số tin "
        "của nhãn (ghi ở tiêu đề cột).",
        "",
        f"![H5]({PNG_NAME})",
        "",
        "## H5a. Tỉ lệ theo nhãn",
        "",
        f"| Đặc trưng | {lab_cols} | Tất cả |",
        "|---|---|---|---|---|",
    ]
    for f in PLOT_FEATURES:
        r = rates[rates["feature"] == f].set_index("label")
        cells = [f"{_num(r.at[lab, 'pct'])} [{_num(r.at[lab, 'lo'])}; {_num(r.at[lab, 'hi'])}]"
                 for lab in LABEL_ORDER + ("all",)]
        lines.append(f"| `{f}` | " + " | ".join(cells) + " |")
    n_tested = int(tests["p"].notna().sum())
    bonf = tests["bonferroni"].iloc[0]
    lines += [
        "",
        "Số trường trống trung bình mỗi tin (`n_missing`): "
        + ", ".join(f"{lab} {_num(n_missing_mean[lab], 2)}" for lab in LABEL_ORDER) + ".",
        "",
        "## H5b. Kiểm định chi² và Cramér's V",
        "",
        f"Bảng 2 × 3 (có / không × nhãn), dof = 2, không hiệu chỉnh Yates. Cramér's V = √(chi² / n). {n_tested} đặc "
        f"trưng được kiểm định (đặc trưng hằng ghi \"–\"), nên ngưỡng Bonferroni là 0,05 / {n_tested} = "
        f"{_num(bonf, 4)}. Cột \"theo cụm\": tính lại trên {_int(n_clusters)} tin, mỗi cụm gần trùng (`cluster_id`) "
        "một tin (tin đứng đầu cụm theo thứ tự file train). Cờ thiếu trường có tỉ lệ theo nhãn ở H2.",
        "",
        "| Đặc trưng | chi² | p | Cramér's V | Kỳ vọng nhỏ nhất | Có ý nghĩa (Bonferroni) | V theo cụm | Có ý nghĩa theo cụm |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in tests.itertuples():
        sig = "–" if t.p != t.p else ("có" if t.significant else "không")
        sig_c = "–" if t.p_cluster != t.p_cluster else ("có" if t.significant_cluster else "không")
        lines.append(f"| `{t.feature}` | {_num(t.chi2, 1)} | {_p(t.p)} | {_num(t.v, 3)} | {_num(t.min_expected, 1)} | "
                     f"{sig} | {_num(t.v_cluster, 3)} | {sig_c} |")
    lines += ["", NOTES_HEADING, "", notes.strip() or "(chưa viết)", ""]
    return "\n".join(lines)


def existing_notes(path=MD_PATH) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    return text.split(NOTES_HEADING, 1)[1] if NOTES_HEADING in text else ""


def main() -> None:
    from src.data.split import load_data

    train = load_data("train")
    labels = train["label"]
    flags = binary_features(train["text_base"])
    rates = rates_by_label(flags, labels)
    clusters = one_per_cluster(train)
    tests = significance_table(flags, labels, clusters, PLOT_FEATURES + MISSING_COLS)
    n_by_label = labels.value_counts().reindex(list(LABEL_ORDER))
    n_missing_mean = flags.groupby(labels)["n_missing"].mean()

    fig = plot_rates(rates)
    png = save_fig(fig, PNG_NAME, close=True)
    MD_PATH.write_text(render(rates, tests, n_by_label, n_missing_mean, len(clusters), existing_notes()),
                       encoding="utf-8")

    show = rates.pivot(index="feature", columns="label", values="pct").loc[list(PLOT_FEATURES),
                                                                          list(LABEL_ORDER) + ["all"]]
    print("Percent of posts with the feature, by label (train):")
    print(show.round(1).to_string())
    print()
    print(tests[["feature", "chi2", "p", "v", "min_expected", "significant", "v_cluster", "significant_cluster"]]
          .round(4).to_string(index=False))
    print(f"\nclusters used for the cluster-level check: {len(clusters)}")
    print(f"Wrote {png} and {MD_PATH}")


if __name__ == "__main__":
    main()
