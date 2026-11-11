"""Renderer acceptance checks on self-created text; never open project splits."""
import csv
import hashlib
import io
import json
import random
import shutil
import unicodedata
from pathlib import Path

import pytest
from PIL import Image

from src.ocr.render import (FONT_DIRS, FONT_SIZES, TEMPLATES, GlyphFont, add_noise, codepoints,
                            demo_items, discover_fallbacks, discover_fonts, main,
                            render_dataset, render_pages, wrap_pixels)


@pytest.fixture(scope="module")
def fonts():
    return discover_fonts()


@pytest.mark.parametrize("template", TEMPLATES)
def test_long_text_paginates_without_losing_vietnamese_or_digits(fonts, template):
    text = "\n".join(f"Mục {i:03}: Không thu phí. Mức lương 8–12 triệu; ứng tuyển đúng hạn."
                     for i in range(80))
    pages = render_pages(text, fonts[0], size=22, width=640, height=540, template=template)
    assert len(pages) > 1
    assert "".join(p.reference for p in pages).replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")
    for page in pages:
        assert page.image.size == (640, 540)
        x0, y0, x1, y1 = page.body_bbox
        assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 540


def test_all_discovered_fonts_cover_vietnamese_accents(fonts):
    assert 2 <= len(fonts) <= 3
    for path in fonts:
        assert {ord(c) for c in "ẮằĐđỄễỨựỴỵ"} <= codepoints(str(path))


def test_font_discovery_ignores_filename_case(fonts, tmp_path):
    # macOS ships Tahoma.ttf / Verdana.ttf while Windows uses tahoma.ttf / verdana.ttf.
    for index, path in enumerate(fonts):
        name = path.name.upper() if index % 2 == 0 else path.name.lower()
        shutil.copyfile(path, tmp_path/name)
    found = discover_fonts(tmp_path)
    assert len(found) == len(fonts)
    assert [p.name.lower() for p in found] == [p.name.lower() for p in fonts]


def test_font_discovery_reports_searched_folders(tmp_path):
    with pytest.raises(FileNotFoundError, match="--font-dir") as error:
        discover_fonts(tmp_path)
    assert str(tmp_path) in str(error.value)


def test_templates_have_different_pixels_and_supported_sizes(fonts):
    images = [render_pages("Ứng tuyển: Không thu phí.", fonts[0], template=t)[0].image
              for t in TEMPLATES]
    assert len({hashlib.sha256(im.tobytes()).hexdigest() for im in images}) == 3
    for size in FONT_SIZES:
        assert render_pages("Tiếng Việt", fonts[0], size=size)


def test_wrapping_preserves_combining_graphemes(fonts):
    text = unicodedata.normalize("NFD", "Ấấễệự") * 30
    font = GlyphFont(fonts[0], 20)
    lines = wrap_pixels(text, font, 75)
    assert "".join(lines) == text
    assert all(not unicodedata.combining(line[0]) for line in lines)
    assert all(font.getlength(line) <= 75 for line in lines)


def test_missing_glyph_fails_rather_than_disappearing(fonts):
    with pytest.raises(ValueError, match="No supplied font covers"):
        render_pages("A\U0010ffffB", fonts[0])


def test_styled_letter_with_vietnamese_marks_combines_two_faces(fonts):
    # "Chữ kiểu" trong tin thật: chữ toán học đậm + dấu tiếng Việt dạng tổ hợp.
    math = [p for root in FONT_DIRS if root.is_dir() for p in sorted(root.rglob("NotoSansMath-Regular.ttf"))]
    if not math:
        pytest.skip("Noto Sans Math is not installed")
    text = "\U0001d41e\u0323\u0302 \U0001d404\u0301 \U0001d42e\u031b"
    page = render_pages(text, fonts[0], fallback_fonts=math[:1])[0]
    assert page.reference == text
    assert math[0].name in page.fonts_used and len(page.fonts_used) >= 2
    bare = render_pages("\U0001d41e \U0001d404 \U0001d42e", fonts[0], fallback_fonts=math[:1])[0]
    assert page.image.size == bare.image.size
    assert page.image.tobytes() != bare.image.tobytes()
    font = GlyphFont(fonts[0], 20, math[:1])
    assert font.getlength("\U0001d41e\u0323\u0302") == font.getlength("\U0001d41e")


def test_noise_has_nonzero_required_rotation_and_jpeg_compression():
    im = Image.new("RGB", (640, 540), "white")
    first, params = add_noise(im, random.Random(42), False)
    second, repeated = add_noise(im, random.Random(42), False)
    assert first == second and params == repeated
    assert 1 <= abs(params["angle"]) <= 3
    assert .4 <= params["blur_radius"] <= 1
    assert 45 <= params["jpeg_quality"] <= 75
    with Image.open(io.BytesIO(first)) as noisy:
        assert noisy.format == "JPEG" and noisy.width > im.width and noisy.height > im.height


def test_batch_metadata_references_and_bytes_are_reproducible(fonts, tmp_path):
    items = [("a", "Ứng tuyển không thu phí."), ("b", "Tin dài.\n" * 55)]
    outputs = [tmp_path/"one", tmp_path/"two"]
    manifests = [render_dataset(items, p, fonts, seed=42) for p in outputs]
    assert manifests[0] == manifests[1]
    assert len({r["source_group_id"] for r in manifests[0]}) == 2
    for path in outputs[0].rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (outputs[1]/path.relative_to(outputs[0])).read_bytes()
    rows = list(csv.DictReader((outputs[0]/"metadata.csv").open()))
    assert len(rows) == len(manifests[0])
    assert {r["quality"] for r in rows} == {"clean", "noisy"}
    grouped = {}
    for row in manifests[0]:
        with Image.open(outputs[0]/row["crop_path"]) as im:
            assert im.format == "PNG" and im.size == (row["width"], row["height"])
        ref = outputs[0]/row["ground_truth_path"]
        assert hashlib.sha256(ref.read_bytes()).hexdigest() == row["ground_truth_sha256"]
        assert ref.read_text().strip()
        key = row["source_group_id"], row["page_index"]
        grouped.setdefault(key, []).append(row["ground_truth_sha256"])
    assert all(len(refs) == 2 and len(set(refs)) == 1 for refs in grouped.values())


def test_no_overwrite_or_partial_final_dataset(fonts, tmp_path):
    output = tmp_path/"existing"
    output.mkdir()
    keep = output/"user.txt"
    keep.write_text("keep")
    with pytest.raises(FileExistsError):
        render_dataset([("x", "text")], output, fonts)
    assert keep.read_text() == "keep"
    broken = tmp_path/"broken"
    with pytest.raises(ValueError, match="No supplied font covers"):
        render_dataset([("good", "text"), ("bad", "\U0010ffff")], broken, fonts)
    assert not broken.exists()


def test_duplicate_source_ids_rejected(fonts, tmp_path):
    with pytest.raises(ValueError, match="unique"):
        render_dataset([("same", "a"), ("same", "b")], tmp_path/"out", fonts)


def test_explicit_csv_selects_only_id_and_text_even_with_reversed_columns(tmp_path):
    source = tmp_path/"input.csv"
    source.write_text("text_base,label,recruitment_id,explanation\nKhông thu phí,FORBIDDEN,id001,FORBIDDEN\n")
    output = tmp_path/"out"
    main(["--input", str(source), "--output", str(output)])
    manifest = json.loads((output/"manifest.json").read_text())
    assert {r["source_group_id"] for r in manifest} == {"id001"}
    assert "FORBIDDEN" not in "".join(p.read_text() for p in (output/"ground_truth").glob("*"))
    provenance = json.loads((output/"provenance.json").read_text())
    assert provenance["input_columns_read"] == ["recruitment_id", "text_base"]


def test_color_emoji_is_preserved_with_explicit_fallback(fonts):
    fallback = discover_fallbacks(fonts)
    emoji = [p for p in fallback if p.name in ("NotoColorEmoji.ttf", "seguiemj.ttf")]
    if not emoji:
        pytest.skip("Color emoji font is not installed")
    page = render_pages("📌 Ứng tuyển 👩‍💻", fonts[0], fallback_fonts=emoji)[0]
    assert page.reference == "📌 Ứng tuyển 👩‍💻"
    assert any(p.name in page.fonts_used for p in emoji)


def test_demo_is_self_created_and_covers_nine_groups():
    assert len(demo_items()) == 9
    assert len({i for i, _ in demo_items()}) == 9
    assert all("[SỐ ĐIỆN THOẠI ĐÃ CHE]" in text for _, text in demo_items()[:8])
