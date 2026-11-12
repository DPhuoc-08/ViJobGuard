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
This generic input option does not validate frozen-split checksums; the
100-test-post task of #45 has its own command, described below.

Without `--template`, source rows cycle over the three layouts, font families,
sizes 18/20/22, and light/dark backgrounds; widths are 640 or 720 pixels selected
by seed. `--template` fixes the layout. `--height` sets clean-page height (default
960 px); frame dimensions must be at least 360 px. No real user identity or
contact information is inserted by the UI chrome.

## Rendering the 100 test posts (#45)

```bash
.venv/bin/python -m src.ocr.render_test_set --output data/ocr_pairs/synthetic_test_v2 \
  --fallback-font /usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf \
  --fallback-font /usr/share/fonts/truetype/noto/NotoSerifTibetan-Regular.ttf
```

`src/ocr/render_test_set.py` reads the current test split with
`load_data("test")`, so the frozen file's checksum is verified, keeps only
`recruitment_id` and `text_base`, samples 100 posts with seed 42 and renders
every page as one clean and one noisy PNG. Labels are never used and are not
written anywhere. `provenance.json` records the split checksum, sample size and
seed; `reference_check.json` confirms, per post, that the page references joined
together give back its `text_base` (whitespace aside), i.e. nothing was cut.

The run of 11/11/2026 on data v2 produced 100 posts → 141 pages → 282 images
(61 posts on one page, 37 on two, 2 on three), 100/100 posts fully displayed.
Thirty-nine pages contain emoji. Three pages of two posts contain styled Unicode
letters (bold or italic maths letters used as decorative text, some carrying
Vietnamese combining marks) and one post contains a Tibetan mark used as an
ornament; these need the two fallback fonts above. Without them the command stops
and lists the missing code points.

A styled letter with Vietnamese marks has no single font covering the whole
cluster. The renderer then draws the letter from the fallback font and places
each mark from a text font above, below or on the upper right of the letter's
ink box. The reference text keeps the original characters.

These images are for the final OCR evaluation only (rule 5 in #4): do not choose
an engine, a setting or a threshold on them. Keep all pages and both variants of
a post together through `source_group_id`. The folder stays outside Git; upload
it to the team Drive next to the real screenshots.

## How a multi-page post meets the clean/noisy pair requirement (#45)

The unit of the requirement is a source post. Each of the 100 posts has two
complete **versions**: a clean version and a noisy version. A long version spans
several PNG pages; there are exactly two image files for each page, not exactly
two files for every post. No post is dropped or truncated to force a two-file limit.

For example, a two-page post has `p001_clean`, `p002_clean` as its clean version
and `p001_noisy`, `p002_noisy` as its noisy version. Clean/noisy partners share
the same `source_group_id`, `page_index` and reference text/hash; noise changes
only pixels. Joining the ordered page references reconstructs all of `text_base`
(up to whitespace); `reference_check.json` checks this for all 100 source posts.

The current set has 61 one-page, 37 two-page and 2 three-page posts:
`61 + 37*2 + 2*3 = 141` pages, hence **141 complete clean/noisy page pairs**
(**282 PNGs**) representing 100 posts. Report both post and page counts; pages
and noise variants of one post must stay in one source group for analysis/splits.

Drive delivery must contain `synthetic_test_v2/`, including `clean/`, `noisy/`,
`ground_truth/`, metadata, manifest, provenance and the reference check. The
9-post `render_real_images_demo/` is a self-created demo and cannot substitute
for these 100 sampled test-v2 posts. Keep the issue's Drive checkbox open until
the exact final set is available to the five team members and checked by another member.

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

## Verified Drive hand-over (11 November 2026)

The exact `synthetic_test_v2/` set is available under
`images_data/data/ocr_pairs/synthetic_test_v2/` on the team Drive, alongside `real/`.
A downloaded copy contains 427 matching SHA-256 entries and matches every local
file: 100 test-v2 source posts, 141 page pairs, 282 PNGs, complete reference texts,
metadata, manifest and provenance. `reference_check.json` confirms all 100 posts
without missing text. This is the test set, not the nine-post self-created demo.

Access remains Restricted with the same four currently listed accounts, as
instructed by the data owner; no account was added or removed. The earlier
five-member wording is not reported as an observed five-account access list.
