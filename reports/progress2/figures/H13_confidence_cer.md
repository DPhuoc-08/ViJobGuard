# H13: OCR confidence and CER by image type

Pipeline `vietocr:vgg_transformer`. Confidence is the mean recognizer score of the lines of an image; lines without a score are skipped and images without any scored line are counted, not imputed. Spearman rho between confidence and CER per image, 95% CI from 1,000 bootstrap resamples of source groups. Descriptive only: the manual-review threshold of RQ3 is selected on a held-out part of the real images, not from this table.

| image type | images | images without confidence | source groups | median confidence | Spearman rho | 95% CI low | 95% CI high |
|---|---|---|---|---|---|---|---|
| synthetic_clean | 141 | 0 | 100 | 0.891 | -0.689 | -0.779 | -0.576 |
| synthetic_noisy | 141 | 0 | 100 | 0.887 | -0.746 | -0.837 | -0.621 |
| real | 300 | 0 | 300 | 0.874 | -0.488 | -0.574 | -0.386 |

## Runs

- `20261112T073342_094944Z`: 282 images, 0 without reference text; paddleocr 3.7.0, vietocr 0.3.13
- `20261123T134033_006383Z`: 300 images, 0 without reference text; paddleocr 3.7.0, vietocr 0.3.13

Registration commit: `33efd46` (`H13`).
