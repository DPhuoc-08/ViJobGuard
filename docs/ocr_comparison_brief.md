# OCR comparison — progress and decision brief

Checked on 10 November 2026 against [issue #41](https://github.com/DPhuoc-08/ViJobGuard/issues/41)
and its [review](https://github.com/DPhuoc-08/ViJobGuard/issues/41#issuecomment-6742375435).
Detailed results and reproduction commands: [OCR notes](ocr_notes.md).

## Where the issue stands

| Requirement | Evidence and current status |
|---|---|
| Receive comparison notes and about ten trial images | Historical handoff and pilot documented in the review. The original ten images, references and run are absent from this checkout. |
| Separate OCR environment | `requirements-ocr.txt` exists and the isolated environment ran successfully, but OCR-only packages remain duplicated in `requirements.txt`; the review's dependency cleanup is incomplete. |
| Compare Paddle recognition with Paddle detection + VietOCR | Historical ten-image comparison is recorded, but not reproduced here. A fresh comparison now covers four recognizers on 24 generated images from 12 independently written texts. |
| Compare CER and accent errors; choose an engine | Completed locally: CER with/without diacritics, accent substitution counts and model-dictionary inspection. Selected Paddle detector + VietOCR. |
| Decision 5: combine real and generated pairs | Documented: retain both sources and report real, clean generated and noisy generated images separately. |
| Decision 6: reserve 20% for threshold calibration | A compliant development-group interpretation is proposed, excluding test-derived images under #4. Team confirmation of that scope is pending. No threshold or split was selected; execution remains deferred to progress milestone 2. |
| Review and integration | Changes remain local; no commit, push, PR, merge or GitHub checklist update performed in this continuation. |

## Work completed in this continuation

- Rechecked dictionaries shipped with the downloaded models. Missing accented
  lowercase Vietnamese letters: Paddle v3 **50/67**, v5 **45/67**, v6 **44/67**;
  VietOCR **0/67**. Shared detection does not remove this recognition-capacity
  difference, so the comparison must not be described as language-equivalent.
- Generated 24 images from 12 self-written posts, seed 42, using three layouts
  and three font families. No project train/validation/test split was read.
  The existing local G1–G3 preregistration was authorized before inference.
- Completed four recognizers on the same detected/rectified regions: **96
  predictions**. Verified image/reference hashes, shared regions and reading
  order, and recomputed edit counts against every saved prediction.
- Ran relevant OCR checks: **53 passed, 0 failed, 1 skipped**. The skip requires
  the absent private ten-image pilot; it does not verify the historical CER.
- Marked the old B7 reports as historical, preserving their original scores.

## Result and reason for the choice

| Recognizer | Clean CER | Noisy CER | Clean CER without accents | Noisy CER without accents |
|---|---:|---:|---:|---:|
| Paddle Latin v3 | 20.93% | 25.26% | 3.38% | 7.76% |
| Paddle Latin v5 | 12.29% | 15.55% | 11.71% | 13.93% |
| Paddle v6 medium | 11.69% | 16.10% | 10.33% | 12.74% |
| VietOCR vgg_transformer | **2.55%** | **7.24%** | **2.21%** | **6.57%** |

Choose **PP-OCRv5_mobile_det + VietOCR vgg_transformer** for the next OCR runner
stage. VietOCR covers the required characters and had the lowest CER on every
clean/noisy image in this development trial. The old real pilot points in the
same direction, but its 20.66%/7.67% scores remain historical evidence.

Accent stripping explains much of v3's excess error. It does not rescue v5/v6,
which often delete whole accented characters. G3 was only partly supported:
v6 beat v5 on clean images but lost on noisy images. All outcomes are retained.
The 24 images represent **12 text groups**, not 24 independent recruitment posts.
These controlled examples do not establish accuracy on real-world screenshots.

## Reproduction evidence and remaining limits

Private run: `data/ocr_pairs/runs/20261110T130612_730995Z/`.
It contains `run_status.json`, `ocr_outputs.csv`, `predictions.json`,
`comparison_summary.json`, `comparison_integrity.json` and
`local_preregistration.json`. Inputs are in
`data/ocr_pairs/engine_trial_20261110/`. These files remain outside Git.

One empty VietOCR line has non-finite confidence in the raw output. Its deletion
errors are included in CER. Keep that raw evidence; represent unavailable
confidence explicitly in the runner before threshold calibration under #44.
Confidence scores from different engines are not interchangeable probabilities.

The current real collection has no independent human ground truth, so no new
real-image CER or accent-loss rate is claimed. Its separate run
`20261110T124646_242835Z` has only an eleven-image checkpoint and is not counted
as a completed thirty-image comparison. Do not reuse the old ten-image ground
truth for new screenshots merely because their IDs overlap.

Remaining delivery steps are team review/integration, independent real-image
references, and the deferred threshold-calibration work. If the original pilot
is to be reproduced, its exact images/references/run must first be restored.
Frozen v2 data, existing model settings and historical scores were not changed.

## Description/comment cross-check

The original description explicitly requests synthetic images from **test text**
alongside real screenshots. This remains the final evaluation design in decision
5; the twelve self-written posts are additional development evidence, not a
replacement for #45 or proof that test-derived pairs have been delivered.

The review comment also covers work beyond the engine decision:

- The unfair character-dictionary comparison is explained in `ocr_notes.md`
  and linked from the historical pilot protocol. Report section 4.6 was not
  located in this checkout and has not been updated here.
- The 100 old synthetic recruitment IDs have not been checked against v2.
  That #45/RQ3 check remains pending under the instruction not to read v2.
- OCR dependencies still appear in both requirements files. Creating the
  dedicated file alone does not complete separation.
- `scripts/activate.sh` and `src/data/preprocess.py` still exist. Schema/demo
  removals are staged, and the branch is still named `OCR`; the PR cleanup is
  not complete. These existing changes were not altered during this audit.
- GitHub/project checklists and integration remain unchanged. A documented
  local choice is not team approval or a merged result.

Thus the main decision/analysis documents are prepared locally, but the issue
and the full review comment must not be described as completely resolved.
