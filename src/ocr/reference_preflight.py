"""Freeze a complete image/reference inventory before CER evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata


def inventory(images: Path, references: Path, expected: int = 300) -> list[dict]:
    wanted = {f"real_{i:03}" for i in range(1, expected + 1)}
    files = [p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    ids = [p.stem for p in files]
    if len(ids) != len(set(ids)) or set(ids) != wanted:
        raise ValueError("Image IDs must match the expected complete real-image set")
    missing = sorted(i for i in wanted if not (references / f"{i}.txt").is_file())
    if missing:
        raise ValueError(f"Missing {len(missing)} reference transcripts: {', '.join(missing)}")
    rows = []
    for image in sorted(files):
        reference = references / f"{image.stem}.txt"
        raw = reference.read_bytes()
        text = raw.decode("utf-8")
        if text.startswith("\ufeff") or not text.strip() or not unicodedata.is_normalized("NFC", text):
            raise ValueError(f"Reference must be nonempty UTF-8/NFC without BOM: {reference.name}")
        rows.append({"image_id": image.stem, "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                     "reference_sha256": hashlib.sha256(raw).hexdigest(), "uncertainty_markers": text.count("[?]")})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--expected", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = inventory(args.images, args.references, args.expected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Validated and fingerprinted {len(rows)} image/reference pairs")


if __name__ == "__main__":
    main()
