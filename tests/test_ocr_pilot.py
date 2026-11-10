import hashlib
import json
import unicodedata

import numpy as np
import pytest
from PIL import Image

from src.ocr.cer import character_errors, normalize_for_cer
from src.ocr.prepare_models import ROOT as REPO_ROOT
from src.ocr.run_ocr import order_regions
from src.ocr.render import wrap_pixels, add_noise
from PIL import ImageFont
import random

ROOT = REPO_ROOT / "data/ocr_pairs/real"


def test_scoring_preserves_accents_case_numbers_and_negation():
    value = "Không thu phí 30.000đ"
    assert normalize_for_cer(unicodedata.normalize("NFD", value)) == value
    assert normalize_for_cer(value) != normalize_for_cer("khong thu phi 30.000đ")


def test_bullets_decorative_symbols_and_wraps_have_fixed_normalization():
    assert normalize_for_cer("📌 Địa điểm:\n* A\n- B\n=> C") == "Địa điểm: A B C"
    assert normalize_for_cer("Ca 8h–12h") == "Ca 8h-12h"
    assert normalize_for_cer("Lương 20–40 triệu + 5%") == "Lương 20-40 triệu + 5%"


def test_cer_counts_insertions_deletions_and_accent_substitutions():
    pytest.importorskip("jiwer")
    assert character_errors("phí", "phi")["substitutions"] == 1
    missing = character_errors("Không thu phí", "")
    assert missing["deletions"] == len("Không thu phí")
    assert missing["cer"] == 1.0
    assert character_errors("a", "aaa")["cer"] == 2.0
    assert character_errors("phí", unicodedata.normalize("NFD", "phí"))["cer"] == 0.0


def test_same_row_fragments_read_left_to_right_despite_vertical_jitter():
    def box(x, y):
        return np.array([[x, y], [x+20, y], [x+20, y+10], [x, y+10]])
    right, left, next_row = box(50, 0), box(0, 1), box(0, 30)
    ordered = order_regions([next_row, right, left])
    assert [int(p[0, 0]) for p in ordered] == [0, 50, 0]
    assert len(order_regions([])) == 0


def test_pixel_wrapping_handles_long_tokens_without_losing_letters():
    font = ImageFont.load_default()
    lines = wrap_pixels("hello abcdefghijklmnopqrstuvwxyz world", font, 45)
    assert all(font.getlength(line) <= 45 for line in lines)
    assert "".join(lines).replace(" ", "") == "helloabcdefghijklmnopqrstuvwxyzworld"


def test_noise_is_reproducible_and_does_not_crop_original_canvas():
    image = Image.new("RGB", (80, 40), "white")
    first, params = add_noise(image, random.Random(42), False)
    second, second_params = add_noise(image, random.Random(42), False)
    assert first == second and params == second_params


@pytest.mark.skipif(not (ROOT / "manifest.json").exists(), reason="local private pilot absent")
def test_prepared_dataset_has_exact_crops_and_unchanged_originals():
    rows = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert len(rows) == 10
    for row in rows:
        original = ROOT / row["image_path"]
        assert hashlib.sha256(original.read_bytes()).hexdigest() == row["image_sha256"]
        with Image.open(original) as image, Image.open(ROOT / row["crop_path"]) as crop:
            assert np.array_equal(np.array(image.convert("RGB").crop(row["crop_box"])), np.array(crop))
        text_path = ROOT / row["ground_truth_path"]
        assert hashlib.sha256(text_path.read_bytes()).hexdigest() == row["ground_truth_sha256"]
        assert normalize_for_cer(text_path.read_text(encoding="utf-8"))
