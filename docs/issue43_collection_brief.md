# Issue #43 — 30 real recruitment images

## Completion and scope

The user requested completion of [issue #43](https://github.com/DPhuoc-08/ViJobGuard/issues/43).
On 10 November 2026, its GitHub acceptance checklist was observed with all five
items checked. This report records the completed collection and its validation.
Drive storage is recorded according to that checklist and the user's completion
confirmation; the agent did not perform the upload or independently verify Drive
permissions. The pull request delivers documentation; the images and metadata
remain outside Git.

## Deliverables

Collected **30 distinct real recruitment images** from **26 public source hosts**,
numbered `real_001`–`real_030` under `data/ocr_pairs/real/originals/`. The set contains
13 recruitment posters, 6 scanned announcements, 5 photographed notices and 6
Facebook/interface screenshots. These are existing published assets downloaded
from public sources, including employer/recruitment pages, educational institutions
and articles reproducing recruitment posts; they are not 30 fresh Facebook captures.

The private bundle includes `real_meta.csv`, original source URLs and collection
timestamps, acquisition methods, image dimensions, hashes, source-page snapshots,
retrieval records, date evidence and three private contact sheets. IDs are grouped
into three batches of ten for the transcription handoff in #46. Independent human
transcription and classification agreement remain separate tasks (#46 and #51).
The local upload archive is `data/ocr_pairs/issue43_real_images.zip`.

## Methods and reasons

Varied layouts, serif/sans-serif text, colored backgrounds, photography, scanned
documents, UI elements and emoji introduce different OCR difficulties and broaden
the earlier dark-mode Facebook pilot. This is a convenience sample, not a sample
representative of source frequencies or classification labels. One screenshot
contains publisher-masked text; deliberate letter-level obfuscation was not
independently verified and should not be claimed as a measured property.

Original downloaded bytes were preserved so later OCR can be traced to stable
inputs. Repeated views of the same notice, failed downloads, unrelated assets and
prominent fraud-warning graphics were excluded. Source context must not become a
classification label or be shown prematurely during independent annotation.

The user's date policy was applied by source: website posting date, printed issue
date for physical/scanned notices, and original Facebook post date. **14 exact
recruitment dates** were recovered: 8 web posting dates, 5 printed issue dates and
1 Facebook post date. Four additional Facebook screenshots retain partial or
relative labels; an application-opening date is stored separately. Twelve images
lack an exact applicable posting/issue date, with reasons recorded per image.
Camera capture dates and download dates remain separate fields. See
[the per-image date report](issue43_recruitment_dates.md).

Tesseract 5.5.0 with Vietnamese and English language files ran on all 30 images
for date extraction. Date-bearing notice lines and Facebook headers were visually
reviewed, including corrections to handwritten days in two scanned notices.
This was not a CER/F1 evaluation or independent reference transcription.

## Validation and privacy

All 30 initial source-page requests returned HTTP 200. Files decode successfully,
metadata maps one-to-one to consecutive IDs, and original SHA-256 hashes remain
unchanged. There are zero exact file or decoded-pixel duplicates. Original files
total 16,836,348 bytes; widths range from 414 to 4,096 pixels and heights from 400
to 3,507 pixels. The archive passes its integrity check.

Seven date-semantics tests passed, with no failures or skips. Tests cover date
meaning, EXIF offsets/subseconds, malformed timestamps, relative Facebook labels,
application-opening versus issue dates and invalid calendar dates. Audit scripts,
synthetic-fixture tests and raw evidence are included in the private bundle.

Images, metadata, snapshots, OCR text and contact sheets remain ignored by Git.
No unredacted visual example or personal contact detail is included in these
reports. Create and review redacted copies before using visuals in reports or
slides. `data/splits/v2/` and `reports/progress1/results.csv` were not read or modified
by this collection/date-audit work. Existing user changes were preserved.
