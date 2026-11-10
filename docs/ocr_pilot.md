# OCR pilot on 10 real Facebook screenshots

This document records the historical pilot and its original rendering settings.
The renderer was subsequently updated for issue #42; current input options,
three UI layouts, pagination, font fallback and PNG outputs are documented in
[ocr_render.md](ocr_render.md). Historical CER figures below do not evaluate
the updated renderer or its self-created verification images.

Original filenames real_001.png through real_010.png are unchanged. Dataset
manifest: data/ocr_pairs/real/manifest.json. Body crops are in crops/ and
visually checked reference texts in ground_truth/. The previous draft texts
remain in ground_truth_draft/. Contact details stay local and must be redacted
in published examples. No recruitment classification labels were inferred.

References were visually reviewed by the assistant before inference. This does
not replace independent human reference review; results, when available, must
be labelled preliminary until a second reviewer checks the texts.

The body crop excludes Facebook account names, dates, engagement counts,
comments and attached posters/photos. real_004 starts with the visibly clipped
UYỂN; the missing initial character is not reconstructed. real_003 excludes
the comment thread. Poster/collage text is outside this pilot's scoring scope.

## Comparison protocol

The recognizers do not have equivalent Vietnamese character coverage: the
downloaded Latin PP-OCRv3 dictionary lacks 50 of 67 accented lowercase letters.
Sharing detected regions does not remove this difference. Current dictionary
evidence, accent-error analysis and the bounded engine choice are documented in
[ocr_notes.md](ocr_notes.md); historical CER is not a language-equivalent model
benchmark.

- Paddle TextDetection: PP-OCRv5_mobile_det, CPU, default detection thresholds.
- Identical perspective-rectified line crops and reading order for both models.
- A: Paddle TextRecognition, latin_PP-OCRv3_mobile_rec.
- B: VietOCR vgg_transformer, greedy decoding, CPU.
- MKL-DNN is disabled for Paddle CPU inference on this Windows environment.
- CPU thread counts and recognition batch size are explicit run parameters.
- Both receive identical raw line-crop pixels; model-specific resizing is internal.
- Keep every detected region, without recognition-confidence filtering.
- Reading order: group vertical centers into rows, then sort left to right.
  Intended for these single-column screenshots, not general document layouts.
- Confidence values across models are not assumed calibrated or comparable.
- Raw predictions, line crops, versions, manifest hash and timings are retained.
- Timings exclude model loading/download; they are first-pass pilot observations,
  not a warmed-up or repeated latency benchmark.
- Normalize both sides with NFC, collapse whitespace, remove decorative Unicode
  So symbols and leading bullets, map dash variants to ASCII hyphen. Preserve
  Vietnamese accents, capitalization, digits, contact information and negation.
- CER = sum character substitutions/deletions/insertions / reference length.
  Corpus CER = total edits / total reference characters. Empty predictions
  count as deletions. No dropped failed samples or invented predictions.

The detector is shared: body CER includes shared detection/ordering mistakes,
but the paired difference primarily compares recognizers. It is not a test
of the engines' independently configured end-to-end default pipelines.
Do not tune settings on this pilot and describe it as an independent test.

## Run from the project root (PowerShell)

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-ocr.txt
.venv/Scripts/python.exe -X utf8 -m src.ocr.prepare_real  # (script removed with the pilot; historical)
.venv/Scripts/python.exe -X utf8 -m src.ocr.pilot
```

The pilot downloads all official model assets once into data/ocr_pairs/models,
then runs both the real and synthetic datasets. If weights are already present,
it skips download. Inference uses local model directories and a local merged
VietOCR config; it does not probe hosting platforms or download another config.
prepare_models.py records source URLs, SHA-256 values and incomplete assets.
Package versions are recorded per run; requirements are version ranges rather
than a validated frozen lockfile. A failed or blocked run writes run_status.json
under data/ocr_pairs/runs/ and does not produce fabricated CER results.

## Current execution status

Image preparation and local crop/checksum validation succeeded. PaddleOCR,
PaddlePaddle, VietOCR, PyTorch, jiwer and OpenCV are now installed. PaddleX cache
was redirected into data/ocr_pairs/model_cache because the default user-profile
cache is not writable in this session.

The installed legacy gdown package imported removed pkg_resources solely for
its version string. Its local __init__.py was patched to use importlib.metadata;
the original is backed up at data/ocr_pairs/gdown_init_before_compat.py. A normal
fresh install can instead satisfy the setuptools<81 constraint recorded in
requirements-ocr.txt. No model inference algorithm was modified.

All libraries and official pretrained model assets are now installed locally.
The first actual detector inference failed with PaddlePaddle 3.3.1's oneDNN
runtime error: ConvertPirAttribute2RuntimeAttribute does not support
pir::ArrayAttribute<pir::DoubleAttribute>. Both TextDetection and TextRecognition
now explicitly receive enable_mkldnn=False. Subsequent real model calls passed
the failing operation and produced paired predictions and CER checkpoints.

Warnings about missing ccache and nested tensors are non-fatal. Partial runs
interrupted while setting CPU threading/batching remain in their own folders
and are not included in completed-run reports. src.ocr.pilot evaluates both
datasets using local model assets and stops on an actual failed stage.

## Synthetic evaluation pairs prepared

src/ocr/render.py sampled 100 posts from processed test with seed 42. Only
recruitment_id and text_base were read, never labels/explanations. Each post
produced one clean PNG and one blurred, slightly rotated, JPEG-compressed image:
200 image/text pairs from 100 unique source posts. Three fonts, three sizes,
two widths and light/dark backgrounds vary the rendering. This is text-card
rendering; it is not a complete recreation of Facebook/phone UI templates.

The exact wrapped rendered text is the reference. Decorative symbols are
removed before rendering because these fonts do not cover all emoji. Noise
parameters, font settings, group IDs, seed and checksums are in
data/ocr_pairs/synthetic/manifest.json and provenance.json. Neither these
test-derived texts nor their images should be used to tune OCR settings.

The images and reference checksums were verified; clean/noisy previews were
visually inspected. 7 OCR helper tests pass, including CER character edits,
Unicode NFC equivalence, reading order, crop integrity and deterministic noise.

## Completed real-image pilot

Run 20261031T164616_790393Z completed all 10 real images. Corpus CER is 20.66%
for PaddleOCR and 7.67% for PaddleOCR + VietOCR (7291 reference characters,
1506 versus 559 edits). Both recognizers used exactly the same detected regions.
real_003 has a severe shared detection miss and was retained in the totals.
Results remain preliminary until independent human reference review.
The synthetic evaluation is separate; see reports/progress1/B7_ocr_results.md
for the latest completed dataset summaries.
