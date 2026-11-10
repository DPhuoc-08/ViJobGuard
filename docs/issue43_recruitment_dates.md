# Recruitment dates by source type — issue #43

Updated on 10 November 2026 using the user-requested rules: website posting date for web recruitment; visible issue/publication date on physical or scanned notices; original post date for Facebook screenshots. These are distinct from camera capture dates and our download dates.

**Results: 14 exact dates** — 8 web posting dates, 5 printed notice issue dates, and 1 Facebook post date. Four further Facebook screenshots retain partial or relative date labels. One notice gives an application-opening date only, stored separately. Twelve images still lack an exact applicable publication/post date.

Tesseract 5.5.0 with Vietnamese and English language files ran on all 30 originals using a fixed page-segmentation mode. OCR text and engine/model checksums are saved privately under `date_audit/ocr/`. Date-bearing notice lines and Facebook headers were visually checked; handwritten OCR errors in real_005 and real_022 were corrected. This was date extraction, not a model comparison, CER evaluation, or independent reference transcription.

For web pages, inspection included visible main-post bylines and JobPosting datePosted, rather than only Open Graph metadata. Related-post dates, application deadlines, business registration dates, footer clocks and mismatched image/listing dates were not selected. The `real_015` structured initial posting date differs from its current application window; this is noted in the CSV.

Facebook screenshot real_025 explicitly gives 21 December 2020 at 21:51. real_029 gives 8 August at 18:07 but no year. real_027, real_028 and real_030 show relative labels without a known screenshot time. The containing article date cannot anchor those labels reliably. The two supplementary screenshots linked by the real_026 source article also omit the original post date, and the article exposes no original-post permalink.

## Per-image result

| Image | Requested date type | Exact date | Partial/other visible date | Status |
|---|---|---|---|---|
| real_001 | web_listing_posted | 2023-09-20 |  | reviewed_source_date |
| real_002 | web_listing_posted | Unknown |  | matching_listing_post_date_not_exposed |
| real_003 | web_listing_posted | 2025-06-03 |  | reviewed_source_date |
| real_004 | web_listing_posted | 2023-02-10 |  | reviewed_source_date |
| real_005 | poster_issue_date | 2017-09-14 |  | OCR_and_visual_review |
| real_006 | poster_issue_date | Unknown |  | no_issue_date_visible_after_OCR_and_review |
| real_007 | poster_issue_date | 2021-08-05 |  | OCR_and_visual_review |
| real_008 | poster_issue_date | Unknown |  | no_issue_date_visible_after_OCR_and_review |
| real_009 | poster_issue_date | Unknown |  | no_issue_date_visible_after_OCR_and_review |
| real_010 | web_listing_posted | Unknown |  | matching_listing_post_date_not_exposed |
| real_011 | poster_issue_date | Unknown |  | no_issue_date_visible_after_OCR_and_review |
| real_012 | poster_issue_date | Unknown |  | no_issue_date_visible_after_OCR_and_review |
| real_013 | web_listing_posted | 2021-02-02 |  | reviewed_source_date |
| real_014 | web_listing_posted | Unknown |  | matching_listing_post_date_not_exposed |
| real_015 | web_listing_posted | 2024-11-14 |  | reviewed_source_date |
| real_016 | web_listing_posted | Unknown |  | matching_listing_post_date_not_exposed |
| real_017 | web_listing_posted | Unknown |  | matching_listing_post_date_not_exposed |
| real_018 | web_listing_posted | 2020-12-05 |  | reviewed_source_date |
| real_019 | poster_issue_date | Unknown | Application opens 2023-06-15 | only_application_start_visible |
| real_020 | poster_issue_date | 2022-09-26 |  | OCR_and_visual_review |
| real_021 | poster_issue_date | 2020-12-04 |  | OCR_and_visual_review |
| real_022 | poster_issue_date | 2022-02-16 |  | OCR_and_visual_review |
| real_023 | web_listing_posted | 2024-09-17 |  | reviewed_source_date |
| real_024 | web_listing_posted | 2024-03-23 |  | reviewed_source_date |
| real_025 | facebook_posted | 2020-12-21 |  | visible_absolute_post_date |
| real_026 | facebook_posted | Unknown |  | post_header_has_no_visible_date_even_in_source_supplement |
| real_027 | facebook_posted | Unknown | 8 giờ | relative_label_without_capture_anchor |
| real_028 | facebook_posted | Unknown | Đã đăng 3 tuần trước | relative_label_without_capture_anchor |
| real_029 | facebook_posted | Unknown | 8 Tháng 8 lúc 18:07 | year_not_visible |
| real_030 | facebook_posted | Unknown | 6 giờ | relative_label_without_capture_anchor |

## Files and interpretation

`real_meta.csv` now includes `web_posted_date`, `poster_issue_date`, `facebook_post_date`, raw date text, `recruitment_date`, its type, precision, status and evidence. `recruitment_date` is the applicable exact date under the requested rule. Empty values are explained per row. `capture_date` remains reserved for embedded camera/image capture evidence, so the previous EXIF finding is preserved without mixing date meanings.

For example, real_022 was issued on 16 February 2022, while its hosting page was posted on 22 December 2022. real_019 opens applications on 15 June 2023 and was posted online on 19 June 2023; neither proves a printed issue date. The current same-title detail page for real_016 gives 21 April 2026, but does not link the collected historical poster, so that candidate was not assigned to this image.

All date decisions and limitations are recorded in `date_audit/real_NNN.recruitment_date.json`. The original capture-date audit remains in `DATE_AUDIT.md`. The updated ZIP includes both audits and OCR evidence. Originals retain their existing checksums; data/splits/v2/ and results.csv were not read or modified by this work.

Validation: 7 tests passed, 0 failed, 0 skipped. Tests cover publication versus capture semantics, modification dates, EXIF offsets/subseconds, malformed timestamps, relative Facebook dates, application-opening versus issue dates and invalid calendar dates.

Re-run saved date decisions with `.venv/bin/python data/ocr_pairs/real/tools/record_reviewed_dates.py`. OCR reproduction requires Tesseract 5.5.0 plus vie/eng traineddata; the run used the official Ubuntu packages extracted into `/tmp/vijobguard-tesseract/runtime/`, without installing system packages. The fixed mode was `--psm 3`, languages `vie+eng`, with upscaling of small images for reading. Review notes refer to unchanged original images.
