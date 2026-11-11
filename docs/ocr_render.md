# Text-to-screenshot renderer (#42)

The current renderer is `src/ocr/render.py`. It creates original UI-inspired
layouts for `facebook`, `recruitment`, and `notes`, with actual body text and
shape-only chrome. This is synthetic image generation, not browser capture.

## Environment and input

Use the existing Python 3.12 `.venv`. Direct renderer dependencies are Pillow,
fonttools and pandas, all listed in `requirements.txt`. No inference engine or
model weights are needed. The validated environment used Pillow 13.0.0.

The default font discovery checks standard Linux, Windows and macOS font folders
(`/usr/share/fonts/truetype`, `/usr/local/share/fonts`, `~/.local/share/fonts`,
`C:/Windows/Fonts`, `/Library/Fonts`, `/System/Library/Fonts/Supplemental`,
`~/Library/Fonts`). It selects two or three distinct families with verified
Vietnamese coverage from DejaVu Sans, Liberation Sans/Serif, Lato, Arial, Tahoma
or Verdana. File names are matched case-insensitively, so `tahoma.ttf` (Windows)
and `Tahoma.ttf` (macOS) are both found without `--font-dir`. No fonts are
bundled or downloaded by the renderer. On Linux/Colab, install suitable system
fonts if discovery fails, or provide `--font-dir` with their existing TTF files;
the error message lists the folders that were searched.
The validated Linux run selected DejaVu Sans and Liberation Sans/Serif. On macOS
the expected selection is Arial, Tahoma and Verdana; images rendered there differ
from the Linux ones because the fonts differ (see the reproducibility section).

Emoji need a colour-emoji fallback font. Discovery looks for Noto Color Emoji
(Linux) or Segoe UI Emoji (Windows). macOS has neither under those names, so text
containing emoji stops with an explicit error there unless a fallback is supplied
with `--fallback-font`.

Other fallback TTFs can be supplied with repeated `--fallback-font /path/to/font.ttf`.
Noto's bitmap emoji are rendered at their fixed strike then scaled to text size.
An unsupported character causes an error, rather than silent removal. The primary
font and every available fallback font hash are recorded in `provenance.json`;
actual fonts used per page are recorded in the manifest and CSV.

Choose one explicit input:

```bash
# Self-created text: no project dataset is opened.
.venv/bin/python -m src.ocr.render --demo \
  --output data/ocr_pairs/demo_new --seed 42

.venv/bin/python -m src.ocr.render --text 'Ứng tuyển không thu phí.' \
  --template facebook --output data/ocr_pairs/one_post

.venv/bin/python -m src.ocr.render --text-file /path/to/input.txt \
  --template notes --output data/ocr_pairs/notes_new

# Optional generic CSV supplied by the caller, not an implicit frozen split.
.venv/bin/python -m src.ocr.render --input /path/to/input.csv --count 10 \
  --output data/ocr_pairs/csv_new --seed 42
```

CSV requires `recruitment_id` and `text_base`. Only those fields are selected;
column order does not matter. IDs must be non-empty and unique. `--count` samples
only the explicit CSV, without replacement, using the supplied seed. With no
`--count`, all supplied rows are used. A direct string/file is one source group.
This generic input option does not validate frozen-split checksums or run the
100-test-post task in #45; that integration must use the project's verified data
workflow when explicitly requested. The current #42 verification used only demo
and test fixtures, never the frozen v2 splits.

Without `--template`, source rows cycle over the three layouts, font families,
sizes 18/20/22, and light/dark backgrounds; widths are 640 or 720 pixels selected
by seed. `--template` fixes the layout. `--height` sets clean-page height (default
960 px); frame dimensions must be at least 360 px. No real user identity or
contact information is inserted by the UI chrome.

## Pagination, reference text and noise

Text is normalized to NFC. Line endings become LF and whitespace inside a line
is collapsed by word wrapping. Text is measured in pixels, not a fixed character
count. Combining marks and joined emoji are kept together when splitting an
oversized word. Lines are paginated to the body area of a fixed-height frame;
none are truncated or replaced by ellipsis. The single-page compatibility helper
`render_text()` rejects text needing multiple pages; `render_pages()` returns all
pages with their references and body boxes.

A clean PNG and a noisy PNG share each page reference. The noise pipeline is:
Gaussian blur (radius 0.4–1.0) → expanded rotation (signed angle, absolute 1–3°)
→ JPEG encoding (quality 45–75) → decoding and lossless PNG storage. The noisy
canvas can grow because rotation expands it. It is not resized back or cropped.

Reference text contains every rendered body character and excludes decorative
shapes, which have no text. `crop_path` in the manifest points to the complete
screenshot, compatible with the current runner's path-based input. The field
`clean_body_bbox` is in the original clean image's coordinates; it must **not** be
used to crop a rotated noisy image. No character is removed merely for being an
emoji. Font substitutions, where supported, are traceable.

## Output and reproducibility

```text
output/
  clean/synth_001_p001.png
  noisy/synth_001_p001.png
  ground_truth/synth_001_p001.txt
  metadata.csv
  manifest.json
  provenance.json
```

`metadata.csv` has one row per output image, including image/source IDs, template,
primary font/family/hash, size, actual fonts used, theme, page index/count,
quality/noise level, seed, image dimensions, blur/angle/JPEG quality, image and
reference paths and their hashes. Clean rows have zero blur/rotation and blank
JPEG quality. JSON preserves nested noise parameters and runner-compatible fields.

All pages and variants of a source text share `source_group_id`. Keep them in the
same group for subsequent splitting/analysis. Do not tune OCR parameters on images
derived from test text. This renderer neither predicts recruitment labels nor
computes CER/F1. Its reference files are rendered text, not independent human
transcriptions of real images.

Repeatability is byte-for-byte on the same text/order, seed, fonts and library
versions; identical pixels across different environments are not promised. Metadata
records font hashes, Python and Pillow versions, and CSV input hash when applicable.
Keep those inputs fixed when reproducing. Existing outputs are never overwritten;
choose a new directory. Failed runs leave no final dataset at the target path.
Generated images and text belong under ignored `data/ocr_pairs/`; do not commit
private source text or generated artifacts. Synthetic verification examples contain
placeholders instead of personal contact data.

## Verification

```bash
.venv/bin/python -m pytest tests/test_ocr_render.py -q
.venv/bin/python -m pytest tests -q
```

The checks use self-created input and available Vietnamese fonts. The optional
color-emoji test skips explicitly if no suitable emoji font is installed. The
local run passed it using Noto Color Emoji.
