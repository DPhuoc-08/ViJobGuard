import json

import pytest

from src.ocr.schema import OCRLine, OCRResult, TextRegion


def region(order):
    return TextRegion(f"r{order}", ((0, 0), (10, 0), (10, 5), (0, 5)), order)


def test_join_uses_reading_order_and_preserves_raw_text():
    result = OCRResult("img1", "demo", (
        OCRLine(region(1), "Không thu phí"),
        OCRLine(region(0), " TUYỂN "),
    ))
    assert result.text == " TUYỂN \nKhông thu phí"
    assert json.loads(json.dumps(result.to_dict()))["text"] == result.text


def test_missing_confidence_is_different_from_zero():
    assert OCRLine(region(0), "").recognition_confidence is None
    assert OCRLine(region(0), "", 0.0).recognition_confidence == 0.0


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_model_scores_are_rejected(score):
    with pytest.raises(ValueError, match="confidence"):
        OCRLine(region(0), "text", score)


def test_duplicate_region_or_ambiguous_order_is_rejected():
    line = OCRLine(region(0), "text")
    with pytest.raises(ValueError, match="region_id"):
        OCRResult("img1", "demo", (line, line))
    with pytest.raises(ValueError, match="reading_order"):
        OCRResult("img1", "demo", (OCRLine(region(1), "text"),))


def test_no_detections_is_a_valid_empty_result():
    assert OCRResult("img1", "demo", ()).text == ""
