"""Hạ tầng biểu đồ dùng chung cho cả nhóm (#14): font tiếng Việt, bảng màu 3 nhãn và hàm lưu hình.

Đặt DejaVu Sans / Noto Sans ở đầu danh sách font sans-serif để hiển thị đầy đủ dấu tiếng Việt
trên cả Windows, macOS, Linux và Google Colab (DejaVu Sans đi kèm sẵn trong matplotlib).

    python -m src.viz.style                              # vẽ thử hình kiểm tra dấu tiếng Việt
    python -m src.viz.style --out demo_vietnamese.png    # lưu vào reports/progress1/figures/
"""
import argparse
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = ROOT / "reports" / "progress1" / "figures"

LABEL_ORDER: tuple[str, ...] = ("clean", "warning", "seeding")
LABEL_COLORS: dict[str, str] = {
    "clean": "#2b8a3e",
    "warning": "#e67700",
    "seeding": "#c92a2a",
}
LABEL_PALETTE: list[str] = [LABEL_COLORS[label] for label in LABEL_ORDER]

FONT_SANS: list[str] = [
    "DejaVu Sans",
    "Noto Sans",
    "Arial",
    "Liberation Sans",
]
DEFAULT_FONT_SIZE = 11
DEFAULT_DPI = 150
SAVE_DPI = 200


def apply_style(font_size: int = DEFAULT_FONT_SIZE, dpi: int = DEFAULT_DPI) -> None:
    """Thiết lập style matplotlib dùng chung: font tiếng Việt, cỡ chữ, dpi và màu 3 nhãn."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": list(FONT_SANS),
        "font.size": font_size,
        "axes.titlesize": font_size + 2,
        "axes.titleweight": "bold",
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
        "legend.title_fontsize": font_size,
        "figure.titlesize": font_size + 3,
        "figure.dpi": dpi,
        "savefig.dpi": SAVE_DPI,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "axes.prop_cycle": cycler(color=LABEL_PALETTE),
    })


def save_fig(
    fig_or_name: Figure | str | Path,
    name: str | Path | None = None,
    *,
    figures_dir: Path = FIGURES_DIR,
    dpi: int = SAVE_DPI,
    close: bool = False,
) -> Path:
    """Lưu hình vào reports/progress1/figures/ (hoặc figures_dir) và trả về đường dẫn đã lưu.

    Hỗ trợ cả hai cách gọi:
        save_fig(fig, "H4_salary_jobtype.png")
        save_fig("H4_salary_jobtype.png")          # dùng plt.gcf()
    Nếu tên file chưa có phần mở rộng thì mặc định thêm ".png".
    """
    if isinstance(fig_or_name, (str, Path)):
        target = Path(fig_or_name)
        fig = plt.gcf() if name is None else name
    else:
        fig = fig_or_name
        if name is None:
            raise ValueError("figure filename must be provided")
        target = Path(name)

    if hasattr(fig, "figure") and not isinstance(fig, Figure):
        fig = fig.figure

    if not target.suffix:
        target = target.with_suffix(".png")

    out_path = target if target.is_absolute() else Path(figures_dir) / target.name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return out_path


savefig = save_fig


def demo_figure() -> Figure:
    """Vẽ hình mẫu có chữ 'Lương tối thiểu' và 3 nhãn để kiểm tra hiển thị dấu tiếng Việt."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    values = [12.5, 9.0, 18.0]
    bars = ax.bar(
        LABEL_ORDER,
        values,
        color=[LABEL_COLORS[k] for k in LABEL_ORDER],
        width=0.55,
    )
    ax.set_title("Lương tối thiểu trung bình theo nhãn (minh họa)")
    ax.set_xlabel("Nhãn tin tuyển dụng")
    ax.set_ylabel("Lương tối thiểu (triệu đồng/tháng)")
    ax.set_ylim(0, 22)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.5,
            f"{val:.1f} tr",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify Vietnamese plot style and label palette.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="optional filename in reports/progress1/figures/ (defaults to a temporary file)",
    )
    args = parser.parse_args()

    fig = demo_figure()
    if args.out:
        saved = save_fig(fig, args.out, close=True)
    else:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        saved = save_fig(fig, tmp_path, close=True)
    print(f"Saved Vietnamese demo figure ({saved.stat().st_size} bytes) to {saved}")
