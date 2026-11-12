import csv
import json

import pytest

from src.ocr.cer import strip_diacritics
from src.ocr.charset import VIETNAMESE_LETTERS, VIETNAMESE_LOWER, missing_vietnamese, paddle_dictionary
from src.ocr.compare_engines import output_inventory, summarize_metrics
from src.ocr.run_ocr import load_samples
from src.ocr.trial_posts import POSTS, main as write_trial_posts


def test_vietnamese_letter_list_has_67_distinct_accented_lowercase_letters():
    assert len(set(VIETNAMESE_LOWER)) == len(VIETNAMESE_LOWER) == 67
    assert all(strip_diacritics(c) != c for c in VIETNAMESE_LETTERS)
    assert len(set(VIETNAMESE_LETTERS)) == 134


def test_missing_vietnamese_reports_lower_and_upper_separately():
    missing = missing_vietnamese(list("abcàáđÀ"))
    assert len(missing["lower"]) == 64 and "ế" in missing["lower"] and "à" not in missing["lower"]
    assert len(missing["upper"]) == 66 and "À" not in missing["upper"]
    assert missing_vietnamese(VIETNAMESE_LETTERS) == dict(lower="", upper="")


def test_paddle_dictionary_is_read_from_the_model_config(tmp_path):
    (tmp_path / "inference.yml").write_text(
        "PostProcess:\n  name: CTCLabelDecode\n  character_dict: [a, ế, '0']\n", encoding="utf-8")
    assert paddle_dictionary(tmp_path) == ["a", "ế", "0"]


def test_trial_posts_cover_every_accented_letter_and_are_written_as_render_input(tmp_path):
    text = "".join(POSTS).lower()
    assert not [c for c in VIETNAMESE_LOWER if c not in text]
    assert write_trial_posts([str(tmp_path / "posts.csv")]) == 0
    with (tmp_path / "posts.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["text_base"] for row in rows] == POSTS
    assert len({row["recruitment_id"] for row in rows}) == len(POSTS)


def test_samples_come_from_the_manifest_or_from_the_images_in_a_plain_folder(tmp_path):
    for name in ("b.jpg", "a.png", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    samples = load_samples(tmp_path)
    assert [s["image_id"] for s in samples] == ["a", "b"]
    assert samples[0] == dict(image_id="a", crop_path="a.png", image_type=tmp_path.name)
    manifest = [dict(image_id="m1", crop_path="clean/m1.png", image_type="synthetic_clean")]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert load_samples(tmp_path) == manifest
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no images"):
        load_samples(tmp_path / "empty")


def metric(image_id, pipeline, chars, edits, bare_edits, **extra):
    return dict(image_id=image_id, pipeline=pipeline, image_type="synthetic_clean",
                reference_chars=str(chars), edits=str(edits), cer=str(edits / chars),
                edits_no_diacritics=str(bare_edits), accented_reference_chars="10",
                diacritic_lost="1", diacritic_changed="2", recognition_s="0.5", **extra)


def test_summary_uses_corpus_cer_and_counts_images_where_a_pipeline_is_lowest():
    rows = [metric("i1", "A", 100, 10, 2), metric("i2", "A", 300, 90, 30),
            metric("i1", "B", 100, 20, 2), metric("i2", "B", 300, 30, 30),
            dict(image_id="r1", pipeline="A", image_type="originals", recognition_s="1.0")]
    a, b = summarize_metrics(rows)
    assert (a["pipeline"], a["images"], a["reference_chars"]) == ("A", 2, 400)
    assert a["corpus_cer"] == 0.25 and a["median_cer"] == pytest.approx(0.2)
    assert a["corpus_cer_no_diacritics"] == 0.08 and a["diacritic_changed"] == 4
    assert (a["lowest_cer_images"], b["lowest_cer_images"]) == (1, 1)
    assert b["corpus_cer"] == 0.125


def test_output_inventory_counts_accented_letters_written_by_each_pipeline():
    records = [dict(image_id="i1", pipeline="A", text="Tuyển dụng"),
               dict(image_id="i2", pipeline="A", text="tuyển"),
               dict(image_id="i1", pipeline="B", text="Tuyen dung")]
    a, b = output_inventory(records, dict(i1="real", i2="real"))
    assert (a["output_chars"], a["accented_chars"], a["distinct_accented"]) == (15, 3, 2)
    assert (b["accented_chars"], b["distinct_accented"]) == (0, 0)
