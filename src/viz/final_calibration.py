"""Vẽ lại H14, H15 cho báo cáo cuối kỳ: nhãn tiếng Việt, tên mô hình đầy đủ (mục 7.3).

Dùng đúng phép tính của src.eval.calibration trên dự đoán ngoài fold (train); không đọc val hay test, không chọn gì.
T tính lại phải trùng giá trị đã đăng ký trong p1_thresholds.yaml, lệch thì dừng. Hình của BC2 giữ nguyên.

Chạy: python -m src.viz.final_calibration
"""
from pathlib import Path

from src.eval.calibration import (BUDGET, PREDS_DIR, apply_temperature, cross_fit, fit_temperature, label_index, load_kind,
                                  registered, reliability, risk_coverage)

OUT = Path("reports/final/figures")
NAMES = {"b8_lr": "TF-IDF + LR", "phobert": "PhoBERT", "svm": "TF-IDF + SVM"}
STYLES = {"b8_lr": ("#1971c2", "-"), "phobert": ("#e67700", "--"), "svm": ("#2b8a3e", "-.")}


def vi(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from src.data.split import load_data
    from src.viz.style import apply_style, save_fig

    apply_style()
    train = load_data("train")
    y, fold = label_index(train["label"]), train["fold"].to_numpy()
    comma = FuncFormatter(lambda v, _: vi(v, 1))
    fig1, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    fig2, ax2 = plt.subplots(figsize=(5.6, 4.2))
    for ax, (m, name) in zip(axes, NAMES.items()):
        p = load_kind(m, "oof", train, PREDS_DIR)
        t = fit_temperature(p, y)
        if round(t, 6) != registered()[m]["temperature"]:
            raise ValueError(f"{m}: recomputed T {t:.6f} differs from the registered value")
        ax.plot([0, 1], [0, 1], ls="--", color="#868e96", lw=1, label="Hiệu chuẩn hoàn hảo")
        for q, lab, color, mark in ((p, "Trước hiệu chuẩn", "#e67700", "o"), (cross_fit(p, y, fold), "Sau hiệu chuẩn", "#1971c2", "s")):
            ece, tab = reliability(q, y)
            tab = tab[tab["n"] > 0]
            ax.plot(tab["confidence"], tab["accuracy"], marker=mark, ms=4, color=color, label=f"{lab} (ECE {vi(ece)})")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Độ chắc (xác suất lớn nhất)", ylabel="Tỉ lệ đoán đúng", title=name)
        ax.legend(fontsize=8, loc="upper left")
        cov, risk, aurc = risk_coverage(apply_temperature(p, t).max(axis=1), p.argmax(axis=1) == y)
        ax2.plot(cov, risk, lw=1.6, color=STYLES[m][0], ls=STYLES[m][1], label=f"{name} (AURC {vi(aurc)})")
    ax2.axvline(1 - BUDGET, ls=":", color="#868e96", lw=1.2, label=f"Giữ lại {1 - BUDGET:.0%} số tin")
    ax2.set(xlabel="Tỉ lệ tin được giữ lại", ylabel="Tỉ lệ lỗi trong phần giữ lại", xlim=(0, 1))
    ax2.legend(fontsize=8)
    for ax in (*axes, ax2):
        ax.xaxis.set_major_formatter(comma)
    for ax in axes:
        ax.yaxis.set_major_formatter(comma)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vi(v, 2)))
    OUT.mkdir(parents=True, exist_ok=True)
    for fig, f in ((fig1, "H14_calibration_vi.png"), (fig2, "H15_risk_coverage_vi.png")):
        fig.tight_layout()
        save_fig(fig, (OUT / f).resolve(), close=True)
        print(f"wrote {OUT / f}")


if __name__ == "__main__":
    main()
