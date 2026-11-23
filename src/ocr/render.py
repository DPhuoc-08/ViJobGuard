"""Reproducible text-to-PNG screenshots for issue #42.

Use --demo, --text, --text-file or an explicitly supplied --input CSV.
No frozen split is opened by default. Generated data stays outside Git.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import tempfile
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
import PIL
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ("facebook", "recruitment", "notes")
FONT_SIZES = (18, 20, 22)
VIETNAMESE = "ẮẰẲẴẶẤẦẨẪẬẾỀỂỄỆỐỒỔỖỘỚỜỞỠỢỨỪỬỮỰĐđắằẳẵặấầẩẫậếềểễệốồổỗộớờởỡợứừửữựỹ"
# Tên file so khớp không phân biệt hoa thường: Windows có tahoma.ttf, macOS có Tahoma.ttf.
FONT_FILES = ("dejavusans.ttf", "liberationsans-regular.ttf", "liberationserif-regular.ttf",
              "lato-regular.ttf", "arial.ttf", "tahoma.ttf", "verdana.ttf")
FONT_DIRS = (Path("/usr/share/fonts/truetype"), Path("/usr/local/share/fonts"),
             Path.home() / ".local/share/fonts", Path("/usr/share/fonts"), Path("C:/Windows/Fonts"),
             Path("/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"),
             Path.home() / "Library/Fonts")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=64)
def codepoints(path: str) -> frozenset[int]:
    with TTFont(path, fontNumber=0) as font:
        return frozenset(font.getBestCmap() or {})


def discover_fonts(font_dir: Path | None = None) -> list[Path]:
    """Find three actual fonts with Vietnamese coverage, without silent substitution."""
    roots = (font_dir,) if font_dir is not None else FONT_DIRS
    found = {}
    for root in roots:
        if root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.name.lower() in FONT_FILES:
                    found.setdefault(path.name.lower(), path)
    fonts = [found[name] for name in FONT_FILES if name in found
             and all(ord(c) in codepoints(str(found[name])) for c in VIETNAMESE)]
    # Aliased filenames must not count as different font families.
    unique = []
    names = set()
    for path in fonts:
        name = ImageFont.truetype(str(path), 20).getname()
        if name not in names:
            unique.append(path)
            names.add(name)
        if len(unique) == 3:
            break
    if len(unique) < 2:
        searched = ", ".join(str(root) for root in roots)
        raise FileNotFoundError("Provide --font-dir with at least two Vietnamese-capable fonts: "
                                "DejaVu Sans, Liberation Sans/Serif, Lato, Arial, Tahoma or Verdana "
                                f"(found {len(unique)} in: {searched})")
    return unique


def discover_fallbacks(fonts: list[Path], font_dir: Path | None = None) -> list[Path]:
    paths = list(fonts)
    roots = (font_dir,) if font_dir else FONT_DIRS
    for root in roots:
        if root.is_dir():
            for name in ("NotoColorEmoji.ttf", "seguiemj.ttf", "DejaVuSans.ttf"):
                paths.extend(sorted(root.rglob(name)))
    return list(dict.fromkeys(paths))


def graphemes(text: str) -> list[str]:
    """Keep combining accents, variation selectors and joined emoji together."""
    groups = []
    for char in text:
        if groups and (unicodedata.combining(char) or unicodedata.category(char) == "Mn"
                       or char == "\u200d" or groups[-1].endswith("\u200d")
                       or 0x1F3FB <= ord(char) <= 0x1F3FF):
            groups[-1] += char
        else:
            groups.append(char)
    return groups


class GlyphFont:
    """Measured per-grapheme font fallback; unsupported characters fail explicitly."""
    def __init__(self, path: Path, size: int, fallbacks=()):
        self.size = size
        self.paths = list(dict.fromkeys([Path(path), *map(Path, fallbacks)]))
        self.faces = []
        self.used = set()
        for candidate in self.paths:
            try:
                face = ImageFont.truetype(str(candidate), size)
                scale = 1.0
            except OSError:
                # Noto's bitmap color emoji has a fixed 109-pixel strike.
                if candidate.name != "NotoColorEmoji.ttf":
                    continue
                face = ImageFont.truetype(str(candidate), 109)
                scale = size / 109
            self.faces.append((candidate, face, scale, codepoints(str(candidate))))
        if not self.faces or self.faces[0][0] != Path(path):
            raise ValueError("Primary font could not be loaded")
        self.ascent, self.descent = self.faces[0][1].getmetrics()

    def _face_for(self, chars):
        required = {ord(c) for c in chars if c != "\u200d" and c not in "\ufe0e\ufe0f"}
        for path, face, scale, cmap in self.faces:
            if required <= cmap:
                return path, face, scale
        return None

    @lru_cache(maxsize=4096)
    def choose(self, cluster):
        """Return ((text, path, face, scale), marks) for one grapheme.

        Normally one face covers the whole cluster and marks is empty. A styled letter with
        Vietnamese marks (bold maths letter + combining accents) has no single covering face:
        the letter then comes from one face and each mark, listed in marks as (char, path),
        from another; draw() places those marks on the letter itself.
        """
        whole = self._face_for(cluster)
        if whole:
            return (cluster, *whole), ()
        base = "".join(c for c in cluster if not unicodedata.combining(c))
        found = self._face_for(base) if base else None
        marks = [(c, self._face_for(c)) for c in cluster if unicodedata.combining(c)]
        if not found or any(face is None or face[2] != 1 for _, face in marks):
            missing = " ".join(f"U+{ord(c):04X}" for c in cluster)
            raise ValueError(f"No supplied font covers {missing}; add a suitable fallback font")
        return (base, *found), tuple((char, face[0]) for char, face in marks)

    @lru_cache(maxsize=8)
    def _mark_face(self, path):
        # Basic layout keeps a lone combining mark as drawn in the font: no dotted circle.
        return ImageFont.truetype(str(path), self.size, layout_engine=ImageFont.Layout.BASIC)

    @lru_cache(maxsize=256)
    def _mark_ink(self, path, char):
        """Ink box of a mark relative to its pen origin; getbbox() also spans the origin."""
        pad = self.size * 3
        canvas = Image.new("L", (pad * 2, pad * 2), 0)
        ImageDraw.Draw(canvas).text((pad, pad), char, font=self._mark_face(path), fill=255, anchor="ls")
        box = canvas.getbbox() or (pad, pad, pad, pad)
        return tuple(value - pad for value in box)

    def getlength(self, text):
        # Marks placed on a letter add no width.
        total = 0
        for cluster in graphemes(text):
            run, _, face, scale = self.choose(cluster)[0]
            total += face.getlength(run) * scale
        return total

    def draw(self, image, xy, text, fill):
        x, baseline = xy
        for cluster in graphemes(text):
            (run, path, face, scale), marks = self.choose(cluster)
            self.used.add(path.name)
            if scale == 1:
                ImageDraw.Draw(image).text((x, baseline), run, font=face, fill=fill,
                                           anchor="ls", embedded_color=True)
            else:
                box = face.getbbox(run, anchor="ls")
                if box[2] > box[0] and box[3] > box[1]:
                    glyph = Image.new("RGBA", (box[2]-box[0], box[3]-box[1]))
                    ImageDraw.Draw(glyph).text((-box[0], -box[1]), run, font=face,
                                               anchor="ls", embedded_color=True, fill=fill)
                    glyph = glyph.resize((max(1, round(glyph.width*scale)),
                                          max(1, round(glyph.height*scale))), Image.Resampling.LANCZOS)
                    image.paste(glyph, (round(x+box[0]*scale), round(baseline+box[1]*scale)), glyph)
            if marks:
                self._draw_marks(image, x, baseline, face.getbbox(run, anchor="ls"), scale, marks, fill)
            x += face.getlength(run)*scale

    def _draw_marks(self, image, x, baseline, box, scale, marks, fill):
        """Stack marks around the ink box of the letter: above, below, or hooked on its top right."""
        left, top, right, bottom = (x + box[0]*scale, baseline + box[1]*scale,
                                    x + box[2]*scale, baseline + box[3]*scale)
        gap = max(1, self.size // 12)
        for char, path in marks:
            self.used.add(path.name)
            face = self._mark_face(path)
            ink = self._mark_ink(path, char)
            height = ink[3] - ink[1]
            origin_x = (left + right) / 2 - (ink[0] + ink[2]) / 2
            position = unicodedata.combining(char)
            if position == 230:      # above the letter
                origin_y = top - gap - ink[3]
                top -= gap + height
            elif position == 220:    # below the letter
                origin_y = bottom + gap - ink[1]
                bottom += gap + height
            else:                    # horn and other attached marks
                origin_x = right - 1 - ink[0]
                origin_y = top + height * 0.4 - ink[3]
            ImageDraw.Draw(image).text((origin_x, origin_y), char, font=face, fill=fill, anchor="ls")


def wrap_pixels(text, font, width):
    """Wrap by glyph widths without discarding long tokens or combining marks."""
    if width <= 0:
        raise ValueError("Text width must be positive")
    lines = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split():
            candidate = f"{current} {word}" if current else word
            if font.getlength(candidate) <= width:
                current = candidate
                continue
            if current:
                lines.append(current)
                current = ""
            for cluster in graphemes(word):
                if font.getlength(cluster) > width:
                    raise ValueError("A glyph is wider than the available text area")
                if current and font.getlength(current + cluster) > width:
                    lines.append(current)
                    current = ""
                current += cluster
        lines.append(current)
    return lines


def draw_chrome(width, height, template, dark):
    """Draw original UI-inspired shapes. Chrome contains no reference-external text."""
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template: {template}")
    if width < 360 or height < 360:
        raise ValueError("Screenshot width and height must be at least 360 pixels")
    if template == "facebook":
        bg, card, ink, muted = (("#151719", "#242526", "#ededee", "#55585b") if dark else
                                ("#edf0f4", "#ffffff", "#17202b", "#cfd5de"))
        image = Image.new("RGB", (width, height), bg)
        d = ImageDraw.Draw(image)
        d.rounded_rectangle((16, 22, width-16, height-22), radius=18, fill=card)
        d.ellipse((36, 40, 88, 92), fill="#4285cb")
        d.rounded_rectangle((104, 45, width-100, 57), radius=4, fill=muted)
        d.rounded_rectangle((104, 71, 204, 79), radius=3, fill=muted)
        d.line((36, 113, width-36, 113), fill=muted, width=1)
        d.line((36, height-76, width-36, height-76), fill=muted, width=1)
        for x in (60, width//2, width-75):
            d.rounded_rectangle((x, height-58, x+28, height-44), radius=5, outline=muted, width=2)
        box = (40, 137, width-40, height-94)
    elif template == "recruitment":
        bg, card, ink, muted = (("#10232e", "#193544", "#eff6f8", "#49626f") if dark else
                                ("#e9f3f7", "#ffffff", "#183543", "#c5d7df"))
        image = Image.new("RGB", (width, height), bg)
        d = ImageDraw.Draw(image)
        d.rectangle((0, 0, width, 14), fill="#087c90")
        d.rounded_rectangle((20, 34, width-20, height-24), radius=12, fill=card)
        d.rounded_rectangle((40, 54, 98, 106), radius=9, fill="#087c90")
        d.rounded_rectangle((116, 57, width-72, 70), radius=4, fill=muted)
        d.rounded_rectangle((116, 85, width-132, 94), radius=3, fill=muted)
        d.line((40, 123, width-40, 123), fill=muted, width=1)
        d.rounded_rectangle((width//2-70, height-66, width//2+70, height-42), radius=10, fill="#087c90")
        box = (40, 145, width-40, height-90)
    else:
        bg, ink, muted = (("#282722", "#f4efda", "#5a5644") if dark else
                           ("#fff9df", "#3a3420", "#e2d69f"))
        image = Image.new("RGB", (width, height), bg)
        d = ImageDraw.Draw(image)
        d.line((0, 88, width, 88), fill=muted, width=2)
        d.line((43, 37, 29, 51, 43, 65), fill="#c59622", width=3)
        for x in range(width-80, width-30, 16):
            d.ellipse((x, 48, x+4, 52), fill="#c59622")
        box = (28, 116, width-28, height-50)
    return image, box, ink


@dataclass
class RenderedPage:
    image: Image.Image
    reference: str
    body_bbox: tuple[int, int, int, int]
    fonts_used: tuple[str, ...]


def render_pages(text, font_path, size=20, width=640, dark=False, template="facebook",
                 height=960, fallback_fonts=()):
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
    if not text:
        raise ValueError("Input text must not be empty")
    if size not in FONT_SIZES:
        raise ValueError(f"Font size must be one of {FONT_SIZES}")
    font = GlyphFont(Path(font_path), size, fallback_fonts)
    _, box, _ = draw_chrome(width, height, template, dark)
    line_height = max(round(size*1.6), font.ascent+font.descent+4)
    count = (box[3]-box[1]) // line_height
    if count < 1:
        raise ValueError("No text line fits the frame")
    lines = wrap_pixels(text, font, box[2]-box[0]-8)
    pages = []
    for start in range(0, len(lines), count):
        chunk = lines[start:start+count]
        image, box, ink = draw_chrome(width, height, template, dark)
        font.used.clear()
        for i, line in enumerate(chunk):
            font.draw(image, (box[0]+4, box[1]+font.ascent+i*line_height), line, ink)
        pages.append(RenderedPage(image, "\n".join(chunk), box, tuple(sorted(font.used))))
    return pages


def render_text(text, font_path, size, width, dark):
    """Compatibility helper for a single page; use render_pages for long text."""
    pages = render_pages(text, font_path, size, width, dark)
    if len(pages) != 1:
        raise ValueError("Text requires multiple pages; use render_pages")
    return pages[0].image, pages[0].reference


def add_noise(image, rng, dark):
    params = dict(blur_radius=round(rng.uniform(.4, 1.0), 3),
                  angle=round(rng.uniform(1.0, 3.0), 3)*rng.choice((-1, 1)),
                  jpeg_quality=rng.randint(45, 75))
    result = image.filter(ImageFilter.GaussianBlur(params["blur_radius"]))
    result = result.rotate(params["angle"], resample=Image.Resampling.BICUBIC,
                           expand=True, fillcolor=image.getpixel((0, 0)))
    buffer = io.BytesIO()
    result.save(buffer, format="JPEG", quality=params["jpeg_quality"])
    return buffer.getvalue(), params


def demo_items():
    """Nine self-created cases cover every template/primary-font combination."""
    short = ("TUYỂN NHÂN VIÊN BÁN HÀNG\n"
             "Lương: 8–12 triệu đồng/tháng. Không thu phí ứng tuyển.\n"
             "Yêu cầu: giao tiếp tốt, cẩn thận và đúng giờ.\n"
             "Quyền lợi: đào tạo, bảo hiểm, nghỉ phép.\n"
             "Liên hệ: [SỐ ĐIỆN THOẠI ĐÃ CHE]; [ĐỊA CHỈ ĐÃ CHE].")
    long = "\n".join(f"Mục {i:02}: Cần tuyển nhân viên. Ứng viên giữ đủ dấu tiếng Việt; không thu phí."
                     for i in range(1, 66))
    return [(f"demo_{i:03}", long if i == 9 else short) for i in range(1, 10)]


def render_dataset(items, output, fonts, seed=42, height=960, template=None, fallback_fonts=(),
                   source_kind="provided_text", source_info=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Output already exists; choose a new --output")
    items = list(items)
    if not items or any(not str(ident).strip() for ident, _ in items):
        raise ValueError("Provide non-empty text IDs")
    if len({str(ident) for ident, _ in items}) != len(items):
        raise ValueError("Text IDs must be unique so variants retain unambiguous source groups")
    if not 2 <= len(fonts) <= 3:
        raise ValueError("Provide two or three primary fonts")
    rng = random.Random(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(prefix=".ocr-render-", dir=output.parent) as temp:
        stage = Path(temp)/"dataset"
        for name in ("clean", "noisy", "ground_truth"):
            (stage/name).mkdir(parents=True)
        for index, (ident, text) in enumerate(items):
            style = template or TEMPLATES[index % len(TEMPLATES)]
            primary = Path(fonts[(index//len(TEMPLATES)) % len(fonts)])
            size, width, dark = FONT_SIZES[index % len(FONT_SIZES)], rng.choice((640, 720)), index % 2 == 0
            pages = render_pages(text, primary, size, width, dark, style, height, fallback_fonts)
            for page_no, page in enumerate(pages, start=1):
                base = f"synth_{index+1:03}_p{page_no:03}"
                reference = stage/"ground_truth"/(base+".txt")
                reference.write_text(page.reference+"\n", encoding="utf-8")
                clean = stage/"clean"/(base+".png")
                noisy = stage/"noisy"/(base+".png")
                page.image.save(clean, format="PNG")
                jpeg, noise = add_noise(page.image, rng, dark)
                with Image.open(io.BytesIO(jpeg)) as decoded:
                    decoded.save(noisy, format="PNG")
                for quality, path in (("clean", clean), ("noisy", noisy)):
                    with Image.open(path) as stored:
                        image_width, image_height = stored.size
                    records.append(dict(image_id=base+"_"+quality, source_group_id=str(ident),
                        source_kind=source_kind, template=style, font=primary.name,
                        font_family=ImageFont.truetype(str(primary), size).getname()[0],
                        font_sha256=sha256(primary), font_size=size, fonts_used=list(page.fonts_used),
                        dark_background=dark, page_index=page_no, page_count=len(pages), quality=quality,
                        width=image_width, height=image_height, clean_body_bbox=list(page.body_bbox),
                        image_type="synthetic_"+quality, seed=seed,
                        noise_level=quality, noise=noise if quality=="noisy" else None,
                        crop_path=path.relative_to(stage).as_posix(), crop_sha256=sha256(path),
                        ground_truth_path=reference.relative_to(stage).as_posix(),
                        ground_truth_sha256=sha256(reference), ground_truth_status="known_rendered_text"))
        (stage/"manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        columns = ("image_id", "source_group_id", "source_kind", "template", "font", "font_family", "font_sha256",
                   "font_size", "fonts_used", "dark_background", "page_index", "page_count", "quality", "noise_level",
                   "seed", "width", "height", "blur_radius", "angle", "jpeg_quality", "crop_path", "crop_sha256",
                   "ground_truth_path", "ground_truth_sha256")
        with (stage/"metadata.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in records:
                flat = {key:row[key] for key in columns if key in row}
                flat["fonts_used"] = json.dumps(row["fonts_used"], ensure_ascii=False)
                flat.update(row["noise"] or dict(blur_radius=0, angle=0, jpeg_quality=""))
                writer.writerow(flat)
        (stage/"provenance.json").write_text(json.dumps(dict(
            seed=seed, source_kind=source_kind, source_info=source_info or {},
            unique_posts=len(items), image_pairs=len(records), clean_pages=len(records)//2,
            input_columns_read=(["recruitment_id", "text_base"]
                                if source_kind in ("provided_csv", "frozen_test_split") else []),
            long_text_policy="paginate_all_lines_no_truncation", output_format="PNG",
            noise_pipeline="Gaussian blur -> expanded rotation (absolute 1-3 degrees) -> JPEG encode/decode -> lossless PNG",
            reference_scope="All rendered text; chrome uses shapes only", pillow_version=PIL.__version__,
            python_version=platform.python_version(),
            fonts=[dict(name=Path(p).name, sha256=sha256(Path(p))) for p in dict.fromkeys([*fonts, *fallback_fonts])],
            note="No labels used. Keep all pages and variants of a source group together. Do not tune OCR on test-derived images."
        ), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        # Staging avoids publishing a half-built dataset when rendering fails.
        if output.exists():
            raise FileExistsError("Output appeared while rendering; choose another output")
        os.rename(stage, output)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true")
    inputs.add_argument("--text")
    inputs.add_argument("--text-file", type=Path)
    inputs.add_argument("--input", type=Path, help="Explicit CSV with recruitment_id and text_base columns")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=None, help="Optional CSV sample count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--template", choices=TEMPLATES)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--fallback-font", action="append", type=Path, default=[])
    args = parser.parse_args(argv)
    if args.count is not None and args.input is None:
        parser.error("--count is only valid with --input")
    fonts = discover_fonts(args.font_dir)
    fallbacks = list(dict.fromkeys([*discover_fallbacks(fonts, args.font_dir), *args.fallback_font]))
    source_info = {}
    if args.demo:
        items, kind = demo_items(), "self_created_demo"
    elif args.input:
        frame = pd.read_csv(args.input, usecols=["recruitment_id", "text_base"], dtype=str,
                            keep_default_na=False, encoding="utf-8")
        if args.count is not None:
            if not 0 < args.count <= len(frame):
                raise ValueError("count must be within the available row count")
            frame = frame.sample(n=args.count, random_state=args.seed)
        # usecols follows file column order, so select the two fields explicitly.
        items = list(frame[["recruitment_id", "text_base"]].itertuples(index=False, name=None))
        kind, source_info = "provided_csv", {"input_sha256":sha256(args.input)}
    else:
        text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
        items, kind = [("text_001", text)], "provided_text"
    records = render_dataset(items, args.output, fonts, args.seed, args.height, args.template,
                             fallbacks, kind, source_info)
    print(f"Rendered {len(items)} texts into {len(records)} PNG files: {args.output}")


if __name__ == "__main__":
    main()
