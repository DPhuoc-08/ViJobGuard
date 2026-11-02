"""Render label-free test texts into reproducible clean/noisy OCR pairs.

python -m src.ocr.render --count 100
All variants of a post retain one source_group_id. These are evaluation pairs,
not classifier training data. No label or explanation columns are read.
"""

import argparse
import hashlib
import io
import json
import random
import unicodedata
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[2]


def wrap_pixels(text, font, width):
    """Wrap by measured glyph widths; break an overlong token only if necessary."""
    lines = []
    for paragraph in text.splitlines():
        current = ""
        for word in paragraph.split():
            candidate = f"{current} {word}" if current else word
            if font.getlength(candidate) <= width:
                current = candidate
                continue
            if current:
                lines.append(current)
                current = ""
            for char in word:
                if current and font.getlength(current + char) > width:
                    lines.append(current)
                    current = ""
                current += char
        lines.append(current)
    return lines


def render_text(text, font_path, size, width, dark):
    font = ImageFont.truetype(str(font_path), size)
    margin, line_height = 28, round(size * 1.6)
    lines = wrap_pixels(text, font, width - 2 * margin)
    background, foreground = ("#242526", "#eeeeee") if dark else ("#ffffff", "#171717")
    image = Image.new("RGB", (width, 2 * margin + len(lines) * line_height), background)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((margin, margin + i * line_height), line, font=font, fill=foreground, anchor="lt")
    return image, "\n".join(lines).strip()


def add_noise(image, rng, dark):
    params = dict(blur_radius=round(rng.uniform(.4, 1.0), 3),
                  angle=round(rng.uniform(-1.5, 1.5), 3), jpeg_quality=rng.randint(45, 75))
    result = image.filter(ImageFilter.GaussianBlur(params["blur_radius"]))
    # expand=True prevents clipping letters at the image edges.
    result = result.rotate(params["angle"], resample=Image.Resampling.BICUBIC,
                           expand=True, fillcolor="#242526" if dark else "#ffffff")
    buffer = io.BytesIO()
    result.save(buffer, format="JPEG", quality=params["jpeg_quality"])
    return buffer.getvalue(), params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/test.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/ocr_pairs/synthetic")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--font-dir", type=Path, default=Path("C:/Windows/Fonts"))
    args = parser.parse_args()
    if (args.output / "manifest.json").exists():
        raise FileExistsError("Synthetic dataset already exists; choose a new --output")
    frame = pd.read_csv(args.input, usecols=["recruitment_id", "text_base"],
                        dtype=str, keep_default_na=False, encoding="utf-8")
    if not 0 < args.count <= len(frame):
        raise ValueError("count must be within the available test-row count")
    fonts = [args.font_dir / f for f in ("arial.ttf", "tahoma.ttf", "verdana.ttf")]
    if not all(path.is_file() for path in fonts):
        raise FileNotFoundError("Provide --font-dir containing Arial, Tahoma and Verdana")
    chosen = frame.sample(n=args.count, random_state=args.seed)
    for folder in ("clean", "noisy", "ground_truth"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    records = []
    for index, row in enumerate(chosen.itertuples(index=False), start=1):
        image_id = f"synth_{index:03d}"
        # Use NFC and remove decorative symbols unsupported by these text fonts.
        text = unicodedata.normalize("NFC", row.text_base)
        text = "".join(c for c in text if unicodedata.category(c) != "So"
                       and c not in "\ufe0f\ufe0e\u200d\u20e3")
        text = text.replace(" | ", "\n")
        font = fonts[(index-1) % len(fonts)]
        size, width, dark = rng.choice((18, 20, 22)), rng.choice((640, 720)), index % 2 == 1
        image, reference = render_text(text, font, size, width, dark)
        clean_path = args.output / "clean" / f"{image_id}.png"
        noisy_path = args.output / "noisy" / f"{image_id}.jpg"
        reference_path = args.output / "ground_truth" / f"{image_id}.txt"
        image.save(clean_path)
        noisy_bytes, noise = add_noise(image, rng, dark)
        noisy_path.write_bytes(noisy_bytes)
        reference_path.write_text(reference + "\n", encoding="utf-8")
        common = dict(source_group_id=f"test_{row.recruitment_id}",
                      recruitment_id=row.recruitment_id, source_split="test", seed=args.seed,
                      source_field="text_base", font=font.name, font_size=size, width=width,
                      dark_background=dark, ground_truth_path=reference_path.relative_to(args.output).as_posix(),
                      ground_truth_status="known_rendered_text", ground_truth_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest())
        for kind, path in (("synthetic_clean", clean_path), ("synthetic_noisy", noisy_path)):
            records.append(dict(**common, image_id=f"{image_id}_{kind}", image_type=kind,
                                crop_path=path.relative_to(args.output).as_posix(),
                                crop_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                noise=noise if kind == "synthetic_noisy" else None))
    (args.output / "manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "provenance.json").write_text(json.dumps(dict(
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        input_columns_read=["recruitment_id", "text_base"], seed=args.seed,
        unique_posts=args.count, image_pairs=len(records),
        note="No labels read. Do not tune on test-derived images. Keep source groups together."), indent=2), encoding="utf-8")
    print(f"Rendered {args.count} test posts -> {len(records)} image/text pairs: {args.output}")


if __name__ == "__main__":
    main()
