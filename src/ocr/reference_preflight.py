"""Freeze a complete image/reference inventory before CER evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import BinaryIO
import unicodedata

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
HASH_CHUNK_SIZE = 64 * 1024


def sha256_stream_counted(handle: BinaryIO, *, max_bytes: int | None = None) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while True:
        to_read = HASH_CHUNK_SIZE if max_bytes is None else min(HASH_CHUNK_SIZE, max_bytes - total + 1)
        chunk = handle.read(to_read)
        if not chunk:
            break
        total += len(chunk)
        if max_bytes is not None and total > max_bytes:
            raise ValueError("Package streamed member exceeds the size limit")
        digest.update(chunk)
    return digest.hexdigest(), total


def sha256_stream(handle: BinaryIO, *, max_bytes: int | None = None) -> str:
    return sha256_stream_counted(handle, max_bytes=max_bytes)[0]


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256_stream(handle)


def require_contained(path: Path, root: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlink not allowed for {label}")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe path outside the input directory for {label}")


def index_images(images: Path) -> dict[str, Path]:
    root = images.resolve()
    require_contained(images, root, "images directory")
    indexed = {}
    for path in sorted(images.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        require_contained(path, root, "original image")
        if not path.is_file():
            continue
        ident = path.stem
        if ident in indexed:
            label = f" for {ident}" if ident.isascii() and ident.startswith("real_") and ident[5:].isdigit() else ""
            raise ValueError(f"Duplicate original image files{label}")
        indexed[ident] = path
    return indexed


def inventory(images: Path, references: Path, expected: int = 300) -> list[dict]:
    wanted = {f"real_{i:03}" for i in range(1, expected + 1)}
    files = index_images(images)
    if set(files) != wanted:
        raise ValueError("Image IDs must match the expected complete real-image set")
    root = references.resolve()
    require_contained(references, root, "references directory")
    if references.is_dir():
        for path in references.iterdir():
            if path.suffix.lower() == ".txt":
                require_contained(path, root, "reference transcript")
    paths = {ident: references / f"{ident}.txt" for ident in sorted(wanted)}
    for ident, path in paths.items():
        require_contained(path, root, f"reference transcript {ident}")
    missing = [ident for ident, path in paths.items() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} reference transcripts: {', '.join(missing)}")

    image_root = images.resolve()
    rows = []
    for ident, reference in paths.items():
        require_contained(reference, root, f"reference transcript {ident}")
        raw = reference.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"Reference must be nonempty UTF-8/NFC without BOM: {ident}") from None
        if text.startswith("\ufeff") or not text.strip() or not unicodedata.is_normalized("NFC", text):
            raise ValueError(f"Reference must be nonempty UTF-8/NFC without BOM: {ident}")
        require_contained(files[ident], image_root, f"original image {ident}")
        rows.append({"image_id": ident, "image_sha256": sha256_file(files[ident]),
                     "reference_sha256": hashlib.sha256(raw).hexdigest(), "uncertainty_markers": text.count("[?]")})
    return rows


def require_new_output(path: Path) -> None:
    if os.path.lexists(path):
        raise FileExistsError(f"Refusing to overwrite existing output path: {path}")


def write_new_json(path: Path, value) -> None:
    require_new_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--expected", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require_new_output(args.out)
    rows = inventory(args.images, args.references, args.expected)
    write_new_json(args.out, rows)
    print(f"Validated and fingerprinted {len(rows)} image/reference pairs")


if __name__ == "__main__":
    main()
