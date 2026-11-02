"""Create reviewed body crops without changing original screenshot names/bytes."""

import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2] / "data/ocr_pairs/real"
# Reviewed in original-image pixels: left, top, right, bottom (exclusive).
BODY_BOXES = [
    (30, 63, 705, 734), (20, 20, 631, 839), (32, 64, 635, 103),
    (20, 43, 635, 754), (12, 57, 620, 435), (12, 49, 620, 485),
    (8, 47, 608, 261), (5, 59, 612, 268), (8, 82, 617, 463),
    (19, 55, 625, 360),
]


def main() -> None:
    rows = json.loads((ROOT / "manifest.draft.json").read_text(encoding="utf-8"))
    (ROOT / "crops").mkdir(exist_ok=True)
    (ROOT / "ground_truth").mkdir(exist_ok=True)
    for row, box in zip(rows, BODY_BOXES, strict=True):
        source = ROOT / row["image_path"]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != row["image_sha256"]:
            raise ValueError(f"Original changed: {source.name}")
        image = Image.open(source).convert("RGB")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError(f"Invalid crop: {source.name}")
        crop_path = ROOT / "crops" / source.name
        image.crop(box).save(crop_path)
        draft = (ROOT / row["ground_truth_path"]).read_text(encoding="utf-8")
        target = ROOT / "ground_truth" / f"{row['image_id']}.txt"
        target.write_text(draft.strip() + "\n", encoding="utf-8")
        row.update(
            crop_path=crop_path.relative_to(ROOT).as_posix(), crop_box=list(box),
            crop_status="visually_reviewed", ground_truth_path=target.relative_to(ROOT).as_posix(),
            ground_truth_status="assistant_visually_reviewed_not_independent_human_review",
            review_method="manual_visual_comparison_before_OCR",
            crop_sha256=hashlib.sha256(crop_path.read_bytes()).hexdigest(),
            ground_truth_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
        print(f"Prepared {row['image_id']}: {image.size} -> {image.crop(box).size}", flush=True)
    (ROOT / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
