"""Shared OCR data structures, independent of PaddleOCR and VietOCR.

Coordinates use (x, y) in pixels of the original image. A polygon has four
corners in this order: top-left, top-right, bottom-right, bottom-left.
Confidence values belong to their own model; they are not calibrated
probabilities and must not be compared directly across recognizers.
"""

from dataclasses import asdict, dataclass
from math import isfinite


Point = tuple[float, float]
Polygon = tuple[Point, Point, Point, Point]


def _check_confidence(value: float | None) -> None:
    # None means unavailable, whereas 0.0 is an actual reported score.
    if value is not None and (not isfinite(value) or not 0 <= value <= 1):
        raise ValueError("confidence must be None or a finite number in [0, 1]")


@dataclass(frozen=True)
class TextRegion:
    """One detected text region, reusable by both recognizers.

    reading_order is assigned by the caller after layout analysis, not inferred
    here. Use consecutive orders starting at zero for a complete image.
    """

    region_id: str
    polygon: Polygon
    reading_order: int
    detection_confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.region_id:
            raise ValueError("region_id must not be empty")
        if self.reading_order < 0:
            raise ValueError("reading_order must be non-negative")
        if len(self.polygon) != 4:
            raise ValueError("polygon must contain four (x, y) corners")
        for point in self.polygon:
            if len(point) != 2 or any(not isfinite(v) or v < 0 for v in point):
                raise ValueError("coordinates must be finite, non-negative (x, y)")
        _check_confidence(self.detection_confidence)


@dataclass(frozen=True)
class OCRLine:
    """Recognition output for a region. Preserve raw model text, even if empty."""

    region: TextRegion
    text: str
    recognition_confidence: float | None = None

    def __post_init__(self) -> None:
        _check_confidence(self.recognition_confidence)


@dataclass(frozen=True)
class OCRResult:
    """One image processed by one pipeline.

    pipeline_id identifies an experiment configuration; model versions, crop
    settings and hardware will be recorded by the runner in a later lesson.
    Ground-truth text and classification labels do not belong in this result.
    """

    image_id: str
    pipeline_id: str
    lines: tuple[OCRLine, ...]

    def __post_init__(self) -> None:
        if not self.image_id or not self.pipeline_id:
            raise ValueError("image_id and pipeline_id must not be empty")
        ids = [line.region.region_id for line in self.lines]
        orders = [line.region.reading_order for line in self.lines]
        if len(ids) != len(set(ids)):
            raise ValueError("region_id must be unique within an image")
        if sorted(orders) != list(range(len(orders))):
            raise ValueError("reading_order must be unique and consecutive from zero")

    @property
    def text(self) -> str:
        """Join raw lines in reading order, without cleaning away OCR errors."""
        ordered = sorted(self.lines, key=lambda line: line.region.reading_order)
        return "\n".join(line.text for line in ordered)

    def to_dict(self) -> dict:
        """Return JSON-compatible fields, including the assembled text."""
        return {**asdict(self), "text": self.text}
