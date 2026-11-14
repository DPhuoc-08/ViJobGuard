"""EDA ảnh cho tập cặp OCR (#78, bảng B16 và hình H11, mục 3.5 của báo cáo).

Với từng ảnh: chiều rộng, chiều cao, định dạng, dung lượng; độ sáng (trung bình mức xám),
độ tương phản (độ lệch chuẩn mức xám), độ nét (phương sai Laplacian). Ảnh nền tối là ảnh
có trung vị mức xám dưới 128. Ba nhóm: ảnh thật (#43), ảnh dựng sạch và ảnh dựng nhiễu (#45).

    python -m src.ocr.image_stats     # ghi B16_image_stats.md, H11_image_stats.png

Ảnh và metadata nằm ngoài repo (data/ocr_pairs/); script chỉ ghi số thống kê tổng hợp.
"""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.eda.missing import md_table
from src.viz.style import FIGURES_DIR, apply_style, save_fig

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "ocr_pairs" / "real"
SYNTHETIC_DIR = ROOT / "data" / "ocr_pairs" / "synthetic_test_v2"
GROUPS = ("real", "synthetic_clean", "synthetic_noisy")
GROUP_NAMES = {"real": "Ảnh thật", "synthetic_clean": "Ảnh dựng sạch", "synthetic_noisy": "Ảnh dựng nhiễu"}
# Ba màu phân loại đã kiểm tra tách biệt khi mù màu; không dùng bảng màu nhãn clean/warning/seeding.
GROUP_COLORS = {"real": "#2a78d6", "synthetic_clean": "#1baf7a", "synthetic_noisy": "#eb6834"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
DARK_THRESHOLD = 128
METRICS = ("width", "height", "megapixels", "file_kb", "brightness", "contrast", "sharpness")
NOTES = (
    "- Độ nét tách ba nhóm rõ nhất: trung vị phương sai Laplacian là 3.817 (dựng sạch), 3.077 (thật) và "
    "769 (dựng nhiễu). 270 ảnh thật mới chụp bằng trình duyệt, lưu PNG không nén mất dữ liệu, nét hơn 30 ảnh cũ "
    "(trung vị 3.121 so với 1.594). Có 52/141 ảnh dựng nhiễu (36,9%) mờ hơn cả ảnh thật mờ nhất (579), nên xét "
    "độ nét thì ảnh thật gần nhóm dựng sạch, còn nhóm dựng nhiễu khắt khe hơn bộ ảnh thật hiện có.\n"
    "- Ảnh thật gần như toàn nền sáng: chỉ 7/300 ảnh (2,3%) nền tối, đều là ảnh Facebook chế độ tối của bộ cũ, "
    "trung vị độ sáng 238,7; ảnh dựng có 47,5% trang nền tối (67/141). Khi báo cáo CER ở B7 cần tách theo nền "
    "sáng/tối, nếu không chênh lệch giữa ảnh thật và ảnh dựng sẽ lẫn với chênh lệch do nền; CER ảnh thật nền tối "
    "chỉ dựa trên 7 ảnh.\n"
    "- Ảnh thật đều chụp trên máy tính: 270 ảnh mới rộng 1.280 px, cao 763–1.600 px (264/300 ảnh dọc, 202 ảnh "
    "cùng cỡ 1.280 × 1.600), 30 ảnh cũ nằm ngang (817–1.101 × 743–937 px); ảnh dựng 640–770 × 960–998 px như "
    "màn hình điện thoại. Ảnh thật có trung vị 2,05 megapixel, gấp khoảng 3 lần ảnh dựng, nên OCR trên ảnh thật "
    "xử lý nhiều chữ hơn trên mỗi ảnh. Bộ ảnh thật chưa có ảnh chụp từ điện thoại.\n"
    "- Hạn chế về độ đa dạng: 300 ảnh thật đến từ 43 nguồn (19 website, 24 nhóm/trang Facebook) nhưng 7 trang "
    "tuyển dụng lớn chiếm 186 ảnh với bố cục lặp lại; 97 ảnh có emoji, chữ che giấu chỉ có 2 ảnh; ảnh dựng chỉ có "
    "3 mẫu giao diện và 3 font. Số trang có dấu hiệu chữ che giấu được đếm bằng luật mô tả bên dưới, chưa phải "
    "kết quả gán nhãn người hay ước lượng precision.\n"
)


def laplacian_variance(gray: np.ndarray) -> float:
    """Phương sai của Laplacian 4 lân cận trên các điểm ảnh bên trong; ảnh càng nét giá trị càng lớn."""
    g = gray.astype(np.float64)
    if min(g.shape) < 3:
        raise ValueError("Image must be at least 3x3 pixels")
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def image_metrics(path: Path) -> dict:
    """Các chỉ số của một ảnh; mức xám theo công thức ITU-R 601 của Pillow (chế độ "L")."""
    path = Path(path)
    with Image.open(path) as image:
        fmt, (width, height) = image.format, image.size
        gray = np.asarray(image.convert("L"))
    return dict(width=width, height=height, megapixels=width * height / 1e6, format=fmt,
                file_kb=path.stat().st_size / 1024, brightness=float(gray.mean()),
                contrast=float(gray.std()), sharpness=laplacian_variance(gray),
                dark_background=bool(np.median(gray) < DARK_THRESHOLD))


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def collect(groups: dict[str, list[Path]]) -> pd.DataFrame:
    """Một dòng cho mỗi ảnh: group, image_id và các chỉ số."""
    rows = [dict(group=group, image_id=path.stem, **image_metrics(path))
            for group, paths in groups.items() for path in paths]
    return pd.DataFrame(rows)


def summary_table(stats: pd.DataFrame) -> pd.DataFrame:
    """B16: mỗi nhóm một dòng, gồm số ảnh, trung bình và trung vị từng chỉ số, tỉ lệ ảnh nền tối."""
    rows = {}
    for group in GROUPS:
        part = stats[stats["group"] == group]
        if part.empty:
            continue
        row = {"images": len(part)}
        for metric in METRICS:
            digits = 2 if metric == "megapixels" else 0 if metric in ("width", "height") else 1
            row[f"{metric} mean"] = round(part[metric].mean(), digits) if digits else int(round(part[metric].mean()))
            row[f"{metric} median"] = round(part[metric].median(), digits) if digits else int(round(part[metric].median()))
        row["dark background %"] = round(part["dark_background"].mean() * 100, 1)
        rows[group] = row
    table = pd.DataFrame(rows).T
    table.index.name = "image group"
    return table.astype({"images": int}) if not table.empty else table


def format_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Xoay bảng B16 (mỗi chỉ số một dòng) và in số đếm, số pixel dạng số nguyên."""
    def cell(metric, value):
        whole = metric == "images" or metric.startswith(("width", "height"))
        return str(int(value)) if whole else f"{value:g}"
    data = {group: [cell(metric, value) for metric, value in row.items()] for group, row in table.iterrows()}
    return pd.DataFrame(data, index=pd.Index(table.columns, name="metric"))


def range_table(stats: pd.DataFrame) -> pd.DataFrame:
    """Giá trị nhỏ nhất và lớn nhất của kích thước và độ nét, định dạng file theo nhóm."""
    rows = {}
    for group in GROUPS:
        part = stats[stats["group"] == group]
        if part.empty:
            continue
        formats = ", ".join(f"{name} {count}" for name, count in sorted(Counter(part["format"]).items()))
        rows[group] = {"width min–max": f"{part['width'].min()}–{part['width'].max()}",
                       "height min–max": f"{part['height'].min()}–{part['height'].max()}",
                       "sharpness min–max": f"{part['sharpness'].min():.0f}–{part['sharpness'].max():.0f}",
                       "formats": formats}
    table = pd.DataFrame(rows).T
    table.index.name = "image group"
    return table


def real_diversity(meta_path: Path) -> pd.DataFrame:
    """Độ đa dạng của ảnh thật theo real_meta.csv: loại nguồn, số nguồn, emoji, chữ che giấu."""
    with Path(meta_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    kinds = Counter(row["source_type"] for row in rows)
    fonts = Counter((row.get("font_style") or "").strip() or "unknown" for row in rows)
    # Mỗi nhóm/trang Facebook là một nguồn (source_title); website tính theo tên miền.
    sources = {row.get("source_title") or row["source_url"] if "facebook" in row["source_type"]
               else urlparse(row["source_url"]).hostname for row in rows}
    items = [("images", len(rows)), *[(f"source type: {k}", v) for k, v in sorted(kinds.items())],
             ("distinct sources (website domain or Facebook group/page)", len(sources)),
             ("with emoji", sum(r["has_emoji"] == "yes" for r in rows)),
             ("with obfuscated text", sum(r["has_obfuscated_text"] == "yes" for r in rows)),
             *[(f"font style: {style}", count) for style, count in sorted(fonts.items())]]
    table = pd.DataFrame(items, columns=["real images", "count"]).set_index("real images")
    return table


def has_obfuscated_text(text: str) -> bool:
    """EDA heuristic for #48's visible patterns, not a trained detector or fraud label.

    It does not count masked phones or ordinary grouped phone/salary numbers.
    Styled/Cyrillic letters are flagged as patterns, without inferring intent.
    """
    text = unicodedata.normalize("NFC", text)
    letter = r"[^\W\d_]"
    digits = r"(?:không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín)"
    patterns = [rf"(?<!\w)(?:{letter}[.\-_]){{2,}}{letter}(?!\w)",
                r"\b(?:z@lo|za\s+lo)\b",
                r"(?<!\w)0(?:\s+\d){7,10}(?!\w)",
                rf"\b{digits}(?:\s+{digits}){{2,}}\b"]
    if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
        return True
    return any(unicodedata.category(c).startswith("L") and
               ("CYRILLIC" in unicodedata.name(c, "") or
                unicodedata.name(c, "").startswith("MATHEMATICAL")) for c in text)


def synthetic_diversity(manifest_path: Path) -> pd.DataFrame:
    """Độ đa dạng của ảnh dựng theo manifest.json: mẫu giao diện, font, cỡ chữ, nền, emoji."""
    rows = [r for r in json.loads(Path(manifest_path).read_text(encoding="utf-8")) if r["quality"] == "clean"]
    def counts(key):
        return ", ".join(f"{name} {count}" for name, count in sorted(Counter(str(r[key]) for r in rows).items()))
    emoji = sum(any("Emoji" in font or "emj" in font for font in r["fonts_used"]) for r in rows)
    styled = sum(any("Math" in font for font in r["fonts_used"]) for r in rows)
    if all("ground_truth_path" in row for row in rows):
        flagged = [row for row in rows if has_obfuscated_text(
            (Path(manifest_path).parent / row["ground_truth_path"]).read_text(encoding="utf-8"))]
        obfuscated_pages = len(flagged)
        obfuscated_posts = len({row["source_group_id"] for row in flagged})
    else:
        obfuscated_pages = obfuscated_posts = "unknown (reference paths missing)"
    items = [("source posts", len({r["source_group_id"] for r in rows})), ("pages (one clean + one noisy image each)", len(rows)),
             ("layout", counts("template")), ("font family", counts("font_family")),
             ("font size (px)", counts("font_size")),
             ("dark background pages", sum(bool(r["dark_background"]) for r in rows)),
             ("pages with emoji", emoji), ("pages with styled Unicode letters", styled),
             ("pages with obfuscated text (heuristic)", obfuscated_pages),
             ("source posts with obfuscated text (heuristic)", obfuscated_posts)]
    return pd.DataFrame(items, columns=["rendered images", "value"]).set_index("rendered images")


def plot_image_stats(stats: pd.DataFrame):
    """H11: histogram độ sáng và độ nét theo nhóm (mỗi nhóm một hàng), và phân tán độ phân giải."""
    apply_style()
    groups = [g for g in GROUPS if (stats["group"] == g).any()]
    fig = plt.figure(figsize=(12.5, 1.9 * len(groups) + 1.6))
    grid = fig.add_gridspec(len(groups), 3, width_ratios=[1, 1, 1.15], hspace=0.5, wspace=0.32)
    bright_bins = np.linspace(0, 255, 26)
    sharp = np.log10(stats["sharpness"].clip(lower=1))
    sharp_bins = np.linspace(np.floor(sharp.min()), np.ceil(sharp.max()), 25)
    for row, group in enumerate(groups):
        part = stats[stats["group"] == group]
        for col, (values, bins) in enumerate(((part["brightness"], bright_bins),
                                             (np.log10(part["sharpness"].clip(lower=1)), sharp_bins))):
            ax = fig.add_subplot(grid[row, col])
            ax.hist(values, bins=bins, color=GROUP_COLORS[group], edgecolor="white", linewidth=0.8)
            ax.axvline(values.median(), color="#333333", linewidth=1.2, linestyle=":")
            ax.set_ylabel("Số ảnh")
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{GROUP_NAMES[group]} (n = {len(part)})", fontsize=10, loc="left", fontweight="normal")
            if col == 0:
                ax.set_xlim(0, 255)
                ax.axvline(DARK_THRESHOLD, color="#999999", linewidth=0.8)
            else:
                ticks = np.arange(sharp_bins[0], sharp_bins[-1] + 1)
                ax.set_xticks(ticks, [f"{10 ** t:,.0f}".replace(",", ".") for t in ticks])
            if row == len(groups) - 1:
                ax.set_xlabel("Độ sáng: trung bình mức xám (0–255)" if col == 0
                              else "Độ nét: phương sai Laplacian (thang log)")
    ax = fig.add_subplot(grid[:, 2])
    for group in groups:
        part = stats[stats["group"] == group]
        sizes = part.groupby(["width", "height"]).size().reset_index(name="n")
        ax.scatter(sizes["width"], sizes["height"], s=28 + 5 * np.sqrt(sizes["n"]) * 4, color=GROUP_COLORS[group],
                   edgecolor="white", linewidth=1, alpha=0.9, label=f"{GROUP_NAMES[group]} (n = {len(part)})", zorder=3)
    ax.set_xlabel("Chiều rộng (px)")
    ax.set_ylabel("Chiều cao (px)")
    ax.set_title("Độ phân giải (điểm lớn hơn = nhiều ảnh cùng cỡ)", fontsize=10, loc="left", fontweight="normal")
    # Vị trí điểm mang thông tin, không phải độ dài cột, nên trục không cần bắt đầu từ 0.
    ax.set_xlim(stats["width"].min() - 120, stats["width"].max() + 60)
    ax.set_ylim(stats["height"].min() - 130, stats["height"].max() + 40)
    ax.legend(loc="lower left", frameon=False)
    fig.suptitle("H11. Độ sáng, độ nét và độ phân giải của ảnh thật và ảnh dựng\n"
                 "(nét chấm: trung vị của nhóm; vạch xám: ngưỡng nền tối 128)", fontsize=12)
    return fig


def build_report(stats: pd.DataFrame, real_meta: Path | None, manifest: Path | None) -> str:
    counts = stats.groupby("group").size()
    header = ", ".join(f"{counts[g]} {g}" for g in GROUPS if g in counts)
    text = [f"# B16: image statistics of the OCR pair set ({header})\n\n",
            "Brightness = mean grey level (0–255), contrast = standard deviation of grey level, "
            "sharpness = variance of the 4-neighbour Laplacian, file size in KB. "
            f"Dark background = median grey level below {DARK_THRESHOLD}.\n\n",
            md_table(format_summary(summary_table(stats))), "\n", md_table(range_table(stats)), "\n"]
    if real_meta is not None:
        text += ["## Diversity\n\n", md_table(real_diversity(real_meta)), "\n"]
    if manifest is not None:
        text += [md_table(synthetic_diversity(manifest)), "\n",
                 "Real font styles are recorded descriptions in real_meta.csv, not verified font families. "
                 "Synthetic obfuscation counts read each clean page's displayed reference text once; "
                 "the noisy partner shares that reference. Heuristics flag dotted/interleaved letters, "
                 "z@lo/za lo, 8–11 spaced phone digits starting at 0, three or more number words, "
                 "and styled mathematical/Cyrillic letters. Masked phones and ordinary grouped "
                 "phone/salary numbers are excluded. Patterns indicate text form, not author intent; "
                 "these counts are not the validated detector/precision required by #48.\n\n"]
    text += ["## Nhận xét\n\n", NOTES]
    return "".join(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Image statistics for the OCR pair set (B16, H11).")
    parser.add_argument("--real", type=Path, default=REAL_DIR, help="Folder with originals/ and real_meta.csv")
    parser.add_argument("--synthetic", type=Path, default=SYNTHETIC_DIR,
                        help="Folder written by render_test_set.py (clean/, noisy/, manifest.json)")
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--per-image-csv", type=Path,
                        help="Optional private CSV with one row per image; keep it outside the repo")
    args = parser.parse_args(argv)
    groups, real_meta, manifest = {}, None, None
    if (args.real / "originals").is_dir():
        groups["real"] = list_images(args.real / "originals")
        real_meta = args.real / "real_meta.csv" if (args.real / "real_meta.csv").is_file() else None
    if (args.synthetic / "clean").is_dir():
        groups["synthetic_clean"] = list_images(args.synthetic / "clean")
        groups["synthetic_noisy"] = list_images(args.synthetic / "noisy")
        manifest = args.synthetic / "manifest.json"
    if not any(groups.values()):
        parser.error("No images found; pass --real and/or --synthetic")
    stats = collect(groups)
    if args.per_image_csv:
        args.per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        stats.to_csv(args.per_image_csv, index=False, encoding="utf-8")
    png = save_fig(plot_image_stats(stats), "H11_image_stats.png", figures_dir=args.figures_dir, close=True)
    text = build_report(stats, real_meta, manifest)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    (args.figures_dir / "B16_image_stats.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {png.name} and B16_image_stats.md to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
