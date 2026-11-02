"""Run: python -m src.ocr.demo_schema

All predictions below are invented teaching examples, NOT measured OCR output.
No image is loaded and no OCR model runs in this demonstration.
"""

import json
import sys

from src.ocr.schema import OCRLine, OCRResult, TextRegion


def main() -> None:
    # Windows terminals may default to a code page without Vietnamese glyphs.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    regions = (
        TextRegion("line_0", ((10, 10), (300, 10), (300, 40), (10, 40)), 0),
        TextRegion("line_1", ((10, 50), (300, 50), (300, 80), (10, 80)), 1),
    )
    # The SAME regions are attached to both sets of simulated predictions.
    paddle = OCRResult(
        image_id="teaching_example",
        pipeline_id="paddle_rec_demo",
        lines=(
            OCRLine(regions[0], "TUYỂN NHÂN VIÊN"),
            OCRLine(regions[1], "Khong thu phi"),
        ),
    )
    vietocr = OCRResult(
        image_id="teaching_example",
        pipeline_id="vietocr_rec_demo",
        lines=(
            OCRLine(regions[0], "TUYỂN NHÂN VIÊN"),
            OCRLine(regions[1], "Không thu phí"),
        ),
    )
    print("SIMULATED data only; this does not show which OCR model is better.")
    print(json.dumps([paddle.to_dict(), vietocr.to_dict()], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
