"""Image statistics on self-created images; no recruitment data is opened."""
import csv
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from src.ocr.image_stats import (collect, image_metrics, laplacian_variance, main, real_diversity,
                                 summary_table, synthetic_diversity)


def text_like(dark=False, size=(120, 80)):
    """Stripes that stand in for lines of text on a light or dark page."""
    image = Image.new("RGB", size, "#202020" if dark else "#f4f4f4")
    draw = ImageDraw.Draw(image)
    for y in range(10, size[1] - 10, 12):
        draw.rectangle((10, y, size[0] - 10, y + 3), fill="#f0f0f0" if dark else "#101010")
    return image


def test_flat_image_has_exact_brightness_and_zero_contrast_and_sharpness(tmp_path):
    Image.new("RGB", (40, 30), (100, 100, 100)).save(tmp_path/"flat.png")
    metrics = image_metrics(tmp_path/"flat.png")
    assert (metrics["width"], metrics["height"], metrics["format"]) == (40, 30, "PNG")
    assert metrics["brightness"] == 100 and metrics["contrast"] == 0 and metrics["sharpness"] == 0
    assert metrics["megapixels"] == pytest.approx(0.0012) and metrics["file_kb"] > 0
    assert metrics["dark_background"] is True


def test_laplacian_variance_matches_a_hand_computed_case_and_rejects_tiny_images():
    gray = np.zeros((3, 4))
    gray[1, 1] = 10                      # interior Laplacian values: -40 and +10
    assert laplacian_variance(gray) == pytest.approx(np.var([-40, 10]))
    with pytest.raises(ValueError, match="3x3"):
        laplacian_variance(np.zeros((2, 5)))


def test_blur_lowers_sharpness_and_background_flag_follows_the_page_colour(tmp_path):
    text_like().save(tmp_path/"sharp.png")
    text_like().filter(ImageFilter.GaussianBlur(1.5)).save(tmp_path/"blurred.png")
    text_like(dark=True).save(tmp_path/"dark.png")
    sharp, blurred, dark = (image_metrics(tmp_path/name) for name in ("sharp.png", "blurred.png", "dark.png"))
    assert sharp["sharpness"] > 5 * blurred["sharpness"] > 0
    assert (sharp["dark_background"], dark["dark_background"]) == (False, True)
    assert dark["brightness"] < sharp["brightness"]


def test_summary_has_one_row_per_group_with_mean_median_and_dark_share(tmp_path):
    paths = {"real": [], "synthetic_clean": [], "synthetic_noisy": []}
    for index, (group, dark, size) in enumerate([("real", True, (200, 100)), ("real", False, (100, 100)),
                                                 ("real", False, (300, 100)), ("synthetic_clean", False, (64, 96)),
                                                 ("synthetic_noisy", False, (66, 98))]):
        path = tmp_path/f"{group}_{index}.png"
        text_like(dark, size).save(path)
        paths[group].append(path)
    stats = collect(paths)
    table = summary_table(stats)
    assert list(table.index) == ["real", "synthetic_clean", "synthetic_noisy"]
    assert table.loc["real", "images"] == 3 and table.loc["real", "width median"] == 200
    assert table.loc["real", "width mean"] == 200 and table.loc["real", "dark background %"] == 33.3
    assert table.loc["synthetic_noisy", "height mean"] == 98


def test_diversity_tables_count_sources_emoji_obfuscation_layouts_and_fonts(tmp_path):
    meta = tmp_path/"real_meta.csv"
    with meta.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source_type", "source_url", "source_title",
                                                    "has_emoji", "has_obfuscated_text"])
        writer.writeheader()
        writer.writerows([
            dict(source_type="recruitment_website", source_url="https://jobs.example/a", source_title="", has_emoji="no", has_obfuscated_text="yes"),
            dict(source_type="recruitment_website", source_url="https://jobs.example/b", source_title="", has_emoji="yes", has_obfuscated_text="no"),
            dict(source_type="public_facebook_recruitment_group", source_url="https://facebook.example/share/1", source_title="Group A", has_emoji="yes", has_obfuscated_text="no"),
            dict(source_type="public_facebook_recruitment_group", source_url="https://facebook.example/share/2", source_title="Group B", has_emoji="no", has_obfuscated_text="no")])
    real = real_diversity(meta)["count"]
    assert real["images"] == 4 and real["source type: recruitment_website"] == 2
    assert real["distinct sources (website domain or Facebook group/page)"] == 3
    assert (real["with emoji"], real["with obfuscated text"]) == (2, 1)
    rows = [dict(quality=q, source_group_id=post, template=layout, font_family="Sans", font_size=20,
                 dark_background=dark, fonts_used=fonts)
            for post, layout, dark, fonts in [("p1", "facebook", True, ["A.ttf", "NotoColorEmoji.ttf"]),
                                              ("p1", "facebook", True, ["A.ttf"]),
                                              ("p2", "notes", False, ["A.ttf", "NotoSansMath-Regular.ttf"])]
            for q in ("clean", "noisy")]
    (tmp_path/"manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    synthetic = synthetic_diversity(tmp_path/"manifest.json")["value"]
    assert synthetic["source posts"] == 2 and synthetic["pages (one clean + one noisy image each)"] == 3
    assert synthetic["layout"] == "facebook 2, notes 1" and synthetic["dark background pages"] == 2
    assert (synthetic["pages with emoji"], synthetic["pages with styled Unicode letters"]) == (1, 1)


def test_command_writes_the_table_and_the_figure_for_the_groups_that_exist(tmp_path):
    real = tmp_path/"real"/"originals"
    real.mkdir(parents=True)
    for index in range(3):
        text_like(index == 0, (150 + 10 * index, 120)).save(real/f"real_{index:03}.png")
    figures = tmp_path/"figures"
    assert main(["--real", str(tmp_path/"real"), "--synthetic", str(tmp_path/"missing"),
                 "--figures-dir", str(figures), "--per-image-csv", str(tmp_path/"private"/"stats.csv")]) == 0
    report = (figures/"B16_image_stats.md").read_text(encoding="utf-8")
    assert "3 real" in report and "synthetic_clean" not in report and "## Nhận xét" in report
    assert (figures/"H11_image_stats.png").stat().st_size > 1000
    with (tmp_path/"private"/"stats.csv").open(encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 3


def test_real_diversity_reports_font_styles_and_missing_metadata(tmp_path):
    meta = tmp_path / "real_meta.csv"
    with meta.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source_type", "source_url", "has_emoji",
                                                    "has_obfuscated_text", "font_style"])
        writer.writeheader()
        for style in ["Sans-serif body", "Sans-serif body", "Serif title", ""]:
            writer.writerow(dict(source_type="recruitment_website", source_url="https://jobs.example/a",
                                 has_emoji="no", has_obfuscated_text="no", font_style=style))
    counts = real_diversity(meta)["count"]
    assert counts["font style: Sans-serif body"] == 2
    assert counts["font style: Serif title"] == 1
    assert counts["font style: unknown"] == 1


def test_synthetic_obfuscation_counts_visible_pages_and_source_posts_once(tmp_path):
    # p1 has two pages, but only its second page has obfuscated text. Noise shares the same reference.
    texts = ["Việc rõ ràng. Liên hệ 09XXXXXX08. Lương 10.000.000đ.",
             "T.U.Y.Ể.N qua z.a.l.o", "Chữ kiểu 𝐊 hoặc ký tự а giả dạng."]
    rows = []
    for index, (post, text) in enumerate(zip(["p1", "p1", "p2"], texts)):
        ref = f"page{index}.txt"
        (tmp_path / ref).write_text(text, encoding="utf-8")
        for quality in ["clean", "noisy"]:
            rows.append(dict(quality=quality, source_group_id=post, template="notes", font_family="Sans",
                             font_size=20, dark_background=False, fonts_used=["A.ttf"], ground_truth_path=ref))
    (tmp_path / "manifest.json").write_text(json.dumps(rows))
    counts = synthetic_diversity(tmp_path / "manifest.json")["value"]
    assert counts["pages with obfuscated text (heuristic)"] == 2
    assert counts["source posts with obfuscated text (heuristic)"] == 2


def test_obfuscation_heuristic_ignores_masks_and_standard_numbers():
    from src.ocr.image_stats import has_obfuscated_text
    for text in ["z.a.l.o", "Z@lo", "za lo", "T.U.Y.Ể.N", "0 9 1 2 3 4 5 6 7 8", "không chín một", "𝐊", "а"]:
        assert has_obfuscated_text(text), text
    for text in ["09XXXXXX08", "8.000.000đ", "0908.123.456", "TP.HCM", "đào tạo 2 tháng"]:
        assert not has_obfuscated_text(text), text
