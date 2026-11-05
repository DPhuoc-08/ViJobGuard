# H2: missing fields by label (train, v2)

Empty = cell is "" after base cleaning. Values such as "Không yêu cầu" count as filled.

| field (% empty) | clean | warning | seeding | all | warning - clean |
|---|---|---|---|---|---|
| title | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| job_type | 0.2 | 1.4 | 0.1 | 0.6 | 1.2 |
| body | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| experience | 21.2 | 22.6 | 16.9 | 20.6 | 1.4 |
| education | 20.8 | 38.2 | 15.1 | 25.1 | 17.4 |
| certification | 74.7 | 75.7 | 71.3 | 74.2 | 1.0 |
| benefit | 67.9 | 74.7 | 57.8 | 67.7 | 6.8 |
| company_name | 4.8 | 29.1 | 6.9 | 13.3 | 24.3 |
| location | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| phone | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| contact_name | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| vacancy | 59.0 | 58.8 | 48.7 | 56.4 | -0.2 |
| contact_type | 0.2 | 1.4 | 0.1 | 0.6 | 1.2 |
| salary_type | 0.6 | 5.5 | 0.7 | 2.2 | 4.9 |
| min_salary | 5.5 | 28.9 | 6.7 | 13.5 | 23.4 |
| max_salary | 11.8 | 41.9 | 11.2 | 21.5 | 30.1 |
| gender | 0.1 | 1.3 | 0.1 | 0.5 | 1.2 |
| min_age | 11.7 | 40.2 | 13.9 | 21.6 | 28.5 |
| max_age | 19.3 | 45.2 | 19.0 | 27.7 | 25.9 |

| company_name empty vs company_aspect | negative | neutral | not_mentioned | positive |
|---|---|---|---|---|
| empty | 26 | 21 | 1066 | 6 |
| filled | 2787 | 395 | 19 | 4117 |

| min_salary empty vs other_aspect | negative | not_mentioned | positive |
|---|---|---|---|
| empty | 612 | 305 | 221 |
| filled | 349 | 3 | 6947 |

Shortcut check: LR on the 19 missing-field flags only, out-of-fold over the 5 predefined folds: Macro F1 = 0.478 (fold sd 0.010); F1 clean 0.504, warning 0.538, seeding 0.390. Majority-class baseline: 0.201.
