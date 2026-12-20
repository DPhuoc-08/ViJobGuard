"""run_ocr helpers that need no model: samples, reading order, output rows."""
import csv
import hashlib
import json
import math

import numpy as np
import pytest

from src.ocr.engine import clean_confidence, order_regions
from src.ocr.run_ocr import load_samples, output_row, write_csv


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
    for name in ("real_002.jpg", "real_001.png", "real_003.webp", "notes.md"):
        (tmp_path/name).write_bytes(b"x")
    (tmp_path/"subdir.png").mkdir()
    (tmp_path/"real_001.txt").write_text("Tuyển dụng\n", encoding="utf-8")
    samples = load_samples(tmp_path, image_type="real")
    assert samples == [dict(image_id="real_001", crop_path="real_001.png", image_type="real",
                            ground_truth_path="real_001.txt"),
                       dict(image_id="real_002", crop_path="real_002.jpg", image_type="real"),
                       dict(image_id="real_003", crop_path="real_003.webp", image_type="real")]


def test_plain_folder_rejects_duplicate_image_stems(tmp_path):
    (tmp_path/"real_001.png").write_bytes(b"a")
    (tmp_path/"real_001.webp").write_bytes(b"b")
    with pytest.raises(ValueError, match="Duplicate image files for stem real_001"):
        load_samples(tmp_path, image_type="real")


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


@pytest.mark.parametrize("image_type", ["synthetic_clean", "real"])
def test_batch_cli_uses_shared_engine_and_preserves_artifacts(monkeypatch, tmp_path, image_type):
    import sys
    from PIL import Image
    import src.ocr.run_ocr as cli
    from src.ocr.engine import OCREngine
    from tests.test_ocr_pipeline import Detector, Recognizer

    dataset = tmp_path / "images"
    dataset.mkdir()
    image_path = dataset / "sample.png"
    Image.new("RGB", (100, 60), (190, 40, 10)).save(image_path)
    reference = b"Line 0\r\nLine 1\r\nLine 2\r\n"
    if image_type == "real":
        (dataset / "sample.txt").write_bytes(reference)
    class PaddleRecognizer:
        def __init__(self):
            self.crops = []
        def predict(self, paths, batch_size):
            assert batch_size == 2
            for path in paths:
                self.crops.append(np.array(Image.open(path)))
                yield {"res": {"rec_text": "SYNTHETIC", "rec_score": 0.9}}
    detector, viet, paddle = Detector(), Recognizer(), PaddleRecognizer()
    engine = OCREngine(detector, viet, {"paddle:latin_PP-OCRv3_mobile_rec": paddle}, batch_size=2)
    monkeypatch.setattr(cli, "load_engine", lambda settings: engine)
    monkeypatch.setattr(cli, "missing_assets", lambda *a: [])
    if cli.importlib.util.find_spec("jiwer") is None:
        monkeypatch.setattr(
            cli,
            "character_errors",
            lambda ref, pred: dict(
                reference_chars=len(ref.replace("\r\n", "\n").strip()),
                edits=int(ref.replace("\r\n", "\n").strip() != pred.strip()),
                cer=float(ref.replace("\r\n", "\n").strip() != pred.strip()),
                edits_no_diacritics=0,
                cer_no_diacritics=0.0,
            ),
        )
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: True)
    monkeypatch.setattr(sys, "argv", ["run_ocr", "--dataset", str(dataset), "--output", str(tmp_path / "runs"),
        "--rec-model", "latin_PP-OCRv3_mobile_rec", "--batch-size", "2", "--image-type", image_type])
    assert cli.main() == 0
    output, = (tmp_path / "runs").iterdir()
    status = json.loads((output / "run_status.json").read_text())
    assert status["status"] == "completed" and status["completed_images"] == 1
    if image_type == "real":
        detected, = detector.inputs
        np.testing.assert_array_equal(detected[0, 0], [10, 40, 190])
    else:
        assert detector.inputs == [str(image_path)]
    records = json.loads((output / "predictions.json").read_text())
    assert [r["pipeline"] for r in records] == ["paddle:latin_PP-OCRv3_mobile_rec", "vietocr:vgg_transformer"]
    assert [line["reading_order"] for line in records[1]["lines"]] == [0, 1, 2]
    assert [line["confidence"] for line in records[1]["lines"]] == [0.8, None, 0.6]
    for a, b in zip(paddle.crops, sum(viet.batches, []), strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(list((output / "lines/sample").glob("*.png"))) == 3
    with (output / "ocr_outputs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    if image_type == "real":
        for row in rows:
            assert row["image_sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
            assert row["reference_sha256"] == hashlib.sha256(reference).hexdigest()
        assert float(rows[1]["cer"]) == 0
    else:
        assert all("cer" not in row for row in rows)
    assert rows[1]["text"] == "Line 0\nLine 1\nLine 2"
    assert all(float(r["runtime_s"]) == pytest.approx(
        float(r["detection_s"]) + float(r["shared_crop_s"]) + float(r["recognition_s"])) for r in rows)
