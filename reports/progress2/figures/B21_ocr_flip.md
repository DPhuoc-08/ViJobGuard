# B21: OCR-induced prediction flips and the OCR-confidence review threshold (real images)

300 real images from 300 source groups. Both the human-transcript branch and the OCR branch are normalized with `preprocess_free_text()` (never `build_text()`); combined models use the variant without missing-field flags. A flip is a different predicted label on the OCR text than on the human transcript for the same frozen model; a flip is not necessarily an error. 95% CI from 1,000 bootstrap resamples of source groups, seed 42.

| model | images | flips | flip rate % [95% CI] | CER < 10% | 10% ≤ CER < 25% | CER ≥ 25% |
|---|---|---|---|---|---|---|
| `b8_lr` | 300 | 30 | 10.0 [6.7, 13.3] | 4/62 (6.5%) | 8/55 (14.5%) | 18/183 (9.8%) |
| `svm` | 300 | 35 | 11.7 [8.0, 15.7] | 2/62 (3.2%) | 3/55 (5.5%) | 30/183 (16.4%) |
| `phobert` | 300 | 63 | 21.0 [16.0, 26.0] | 9/62 (14.5%) | 4/55 (7.3%) | 50/183 (27.3%) |
| `phobert_ens` | 300 | 54 | 18.0 [13.7, 22.7] | 6/62 (9.7%) | 3/55 (5.5%) | 45/183 (24.6%) |

## Manual-review threshold (evaluation split)

Images whose mean OCR confidence q is below tau, or that have no confidence, go to manual review. Source groups were split with seed 42 and selection fraction 0.5. The evaluation split contains 150 images from 150 source groups. Each available tau was selected exclusively on the selection split (`--select-only`), recorded in `reports/progress2/registry.csv`, and applied once here to the evaluation split. Reviewing x% of images at random catches x% of flips in expectation, so `gain vs random pp = flips caught % - review %` measures the lift in percentage points over a random-review baseline; if its 95% CI includes 0, there is no evidence that OCR confidence outperforms random review. 95% CIs for flips caught and gain vs random use 1,000 bootstrap resamples of source groups. Models with zero selection flips show N/A for tau and threshold-based metrics. The deployed app uses the tau of the winning model selected at G2.

| model | tau | images | flips | sent to review | review % | flips caught [95% CI] | gain vs random pp [95% CI] | flip rate among auto-accepted % |
|---|---|---|---|---|---|---|---|---|
| `b8_lr` | 0.8913862903251121 | 150 | 15 | 124 | 82.7 | 13/15 (86.7% [66.7, 100.0]) | +4.0 [-15.3, +19.3] | 7.7 |
| `svm` | 0.8918506305747785 | 150 | 17 | 126 | 84.0 | 15/17 (88.2% [71.4, 100.0]) | +4.2 [-12.6, +18.0] | 8.3 |
| `phobert` | 0.8873236694520986 | 150 | 23 | 113 | 75.3 | 18/23 (78.3% [59.1, 94.7]) | +2.9 [-14.8, +18.0] | 13.5 |
| `phobert_ens` | 0.8843795723716983 | 150 | 26 | 105 | 70.0 | 20/26 (76.9% [58.3, 93.1]) | +6.9 [-9.4, +22.8] | 13.3 |


## Supplementary analysis (B21-of): order-free character error and image source

Supplementary breakdown registered on 2026-11-24 (`B21-of`) after observing B7-300 (where multi-column website reading order inflates standard CER while order-free character error stays low) and before generating RQ3 predictions. Primary conclusions follow `B21` above.

| model | images | flips | flip rate % [95% CI] | order-free < 5% | 5% ≤ order-free < 10% | order-free ≥ 10% |
|---|---|---|---|---|---|---|
| `b8_lr` | 300 | 30 | 10.0 [6.7, 13.3] | 18/220 (8.2%) | 9/72 (12.5%) | 3/8 (37.5%) |
| `svm` | 300 | 35 | 11.7 [8.0, 15.7] | 27/220 (12.3%) | 8/72 (11.1%) | 0/8 (0.0%) |
| `phobert` | 300 | 63 | 21.0 [16.0, 26.0] | 51/220 (23.2%) | 12/72 (16.7%) | 0/8 (0.0%) |
| `phobert_ens` | 300 | 54 | 18.0 [13.7, 22.7] | 43/220 (19.5%) | 11/72 (15.3%) | 0/8 (0.0%) |

| model | images | flips | recruitment_website flip % [95% CI] | public_facebook_recruitment_page flip % [95% CI] | public_facebook_recruitment_group flip % [95% CI] | facebook (all) flip % [95% CI] |
|---|---|---|---|---|---|---|
| `b8_lr` | 300 | 30 | 24/228 (10.5% [6.6, 14.5]) | 6/65 (9.2% [3.1, 16.9]) | 0/7 (0.0% [0.0, 0.0]) | 6/72 (8.3% [2.8, 15.3]) |
| `svm` | 300 | 35 | 31/228 (13.6% [9.2, 18.0]) | 4/65 (6.2% [1.5, 12.3]) | 0/7 (0.0% [0.0, 0.0]) | 4/72 (5.6% [1.4, 11.1]) |
| `phobert` | 300 | 63 | 54/228 (23.7% [18.0, 29.8]) | 8/65 (12.3% [4.6, 21.5]) | 1/7 (14.3% [0.0, 42.9]) | 9/72 (12.5% [5.6, 20.8]) |
| `phobert_ens` | 300 | 54 | 47/228 (20.6% [15.4, 25.9]) | 6/65 (9.2% [3.1, 16.9]) | 1/7 (14.3% [0.0, 42.9]) | 7/72 (9.7% [2.8, 16.7]) |

