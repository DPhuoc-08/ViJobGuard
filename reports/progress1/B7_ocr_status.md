# B7 — OCR pilot status

> Historical snapshot of the 31 October 2026 pilot. The original ten-image
> dataset and run directory are absent from this checkout; the scores below
> have not been reproduced here. They do not describe the current 30-image
> collection. The old test-derived synthetic set must not be used for engine
> or threshold selection. Current model comparison and data-source decisions
> are documented in `docs/ocr_notes.md`.

The real-image pilot completed successfully on all 10 images using identical
detected regions for both recognizers. Corpus CER: PaddleOCR 20.66%; PaddleOCR
+ VietOCR 7.67%. See B7_ocr_results.md and B7_ocr_results.csv for measured data.
Run: data/ocr_pairs/runs/20261031T164616_790393Z.

The CPU failure was PaddlePaddle 3.3.1's oneDNN PIR attribute conversion error.
Both Paddle detector and recognizer now run with enable_mkldnn=False.
Pretrained weights and source images are unchanged. All 20 prediction records
and shared region identity were checked.

200 synthetic image/text pairs (100 clean + 100 noisy, from the same 100 test
posts) have been prepared. Their separate evaluation is running; there is no
completed synthetic CER in this status report yet. The pilot automatically
updates the combined B7 report after the synthetic run completes.

Real-image references were reviewed visually by the assistant, not independently
by a second person. Scores are preliminary. One high-error case, real_003,
contains a severe shared detection miss and remains included in the score.
The target of roughly 30 real screenshots still needs about 20 more samples.
No model settings were selected based on the test-derived synthetic images.
