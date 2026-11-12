"""run_ocr helpers that need no model: samples, reading order, output rows."""
import csv
import json
import math

import numpy as np
import pytest

from src.ocr.run_ocr import clean_confidence, load_samples, order_regions, output_row, write_csv


def line(text, confidence):
    return dict(text=text, confidence=confidence)


def test_same_row_fragments_read_left_to_right_despite_vertical_jitter():
    def box(x, y):
        return np.array([[x, y], [x+20, y], [x+20, y+10], [x, y+10]])
    right, left, next_row = box(50, 0), box(0, 1), box(0, 30)
    ordered = order_regions([next_row, right, left])
    assert [int(p[0, 0]) for p in ordered] == [0, 50, 0]
    assert len(order_regions([])) == 0


def test_plain_folder_uses_the_transcript_next_to_each_image(tmp_path):
    for name in ("real_002.jpg", "real_001.png", "notes.md"):
        (tmp_path/name).write_bytes(b"x")
    (tmp_path/"real_001.txt").write_text("Tuyển dụng\n", encoding="utf-8")
    samples = load_samples(tmp_path, image_type="real")
    assert samples == [dict(image_id="real_001", crop_path="real_001.png", image_type="real",
                            ground_truth_path="real_001.txt"),
                       dict(image_id="real_002", crop_path="real_002.jpg", image_type="real")]


def test_transcripts_can_live_in_a_separate_folder(tmp_path):
    images, texts = tmp_path/"originals", tmp_path/"transcripts"
    images.mkdir()
    texts.mkdir()
    (images/"real_001.png").write_bytes(b"x")
    (texts/"real_001.txt").write_text("Lương 8 triệu\n", encoding="utf-8")
    sample, = load_samples(images, references=texts)
    assert sample["image_type"] == "originals"
    assert (images/sample["ground_truth_path"]).read_text(encoding="utf-8") == "Lương 8 triệu\n"


def test_non_finite_confidence_becomes_missing_instead_of_a_number():
    assert clean_confidence(0.25) == 0.25
    assert clean_confidence(float("nan")) is None and clean_confidence(math.inf) is None


def test_output_row_has_text_line_confidences_and_runtime(tmp_path):
    lines = [line("TUYỂN DỤNG", 0.98), line("", None), line("Lương 8 triệu", 0.5)]
    row = output_row("img1", "vietocr:vgg_transformer", "real", lines,
                     detection_s=0.5, shared_crop_s=0.25, recognition_s=1.0)
    assert row["text"] == "TUYỂN DỤNG\n\nLương 8 triệu"
    assert json.loads(row["line_confidences"]) == [0.98, None, 0.5]
    assert row["detected_regions"] == 3 and row["runtime_s"] == 1.75
    assert "cer" not in row
    write_csv(tmp_path/"ocr_outputs.csv", [row])
    with (tmp_path/"ocr_outputs.csv").open(encoding="utf-8", newline="") as handle:
        stored, = list(csv.DictReader(handle))
    assert stored["image_id"] == "img1" and stored["text"] == row["text"]
    assert list(stored)[:5] == ["image_id", "pipeline", "image_type", "text", "line_confidences"]


def test_output_row_adds_cer_columns_when_a_reference_exists():
    pytest.importorskip("jiwer")
    row = output_row("img1", "p", "synthetic_clean", [line("Khong thu phi", 0.9)],
                     detection_s=0, shared_crop_s=0, recognition_s=0, reference="Không thu phí\n")
    assert row["edits"] == 2 and row["edits_no_diacritics"] == 0
    assert row["cer"] == pytest.approx(2/13) and row["cer_no_diacritics"] == 0
