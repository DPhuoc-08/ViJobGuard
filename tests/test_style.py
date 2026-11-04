import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from src.data.load import LABELS
from src.viz.style import (
    LABEL_COLORS,
    LABEL_ORDER,
    LABEL_PALETTE,
    apply_style,
    demo_figure,
    save_fig,
)


def test_label_order_and_colors_match_dataset_labels():
    assert LABEL_ORDER == LABELS == ("clean", "warning", "seeding")
    assert set(LABEL_COLORS.keys()) == set(LABEL_ORDER)
    assert len(set(LABEL_COLORS.values())) == 3
    assert LABEL_PALETTE == [LABEL_COLORS[k] for k in LABEL_ORDER]


def test_apply_style_sets_vietnamese_font_and_dpi():
    apply_style(font_size=12, dpi=140)
    assert mpl.rcParams["font.family"] == ["sans-serif"] or mpl.rcParams["font.family"] == "sans-serif"
    assert mpl.rcParams["font.sans-serif"][0] in ("DejaVu Sans", "Noto Sans")
    assert mpl.rcParams["font.size"] == 12
    assert mpl.rcParams["figure.dpi"] == 140
    assert mpl.rcParams["axes.unicode_minus"] is False


def test_save_fig_writes_png_with_vietnamese_text(tmp_path):
    fig = demo_figure()
    out1 = save_fig(fig, "test_luong_toi_thieu", figures_dir=tmp_path)
    assert out1 == tmp_path / "test_luong_toi_thieu.png"
    assert out1.exists() and out1.stat().st_size > 1000

    out2 = save_fig("test_gcf.png", figures_dir=tmp_path, close=True)
    assert out2 == tmp_path / "test_gcf.png"
    assert out2.exists() and out2.stat().st_size > 1000


def test_save_fig_requires_name_when_figure_passed(tmp_path):
    fig, _ = plt.subplots()
    with pytest.raises(ValueError, match="filename"):
        save_fig(fig, figures_dir=tmp_path)
    plt.close(fig)
