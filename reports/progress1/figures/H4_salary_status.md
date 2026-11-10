# H4: salary status by label (train, v2)

`src/features/salary.py`. Assumptions: 26 work days/month, 8 hours/day, 4.33 weeks/month, 1 USD = 23,500 VND, plausible range 0.5–500.0 million VND/month. Hourly/daily pay taken from salary_type but >= 500,000 / 1,000,000 VND is read as monthly; bare numbers 100–999 under a monthly type are ambiguous (NaN).
unreadable = every status other than ok.

| salary status (%) | clean | warning | seeding | all |
|---|---|---|---|---|
| ok | 95.8 | 73.1 | 96.2 | 88.4 |
| empty | 4.1 | 25.6 | 3.8 | 11.1 |
| negotiable | 0.0 | 0.0 | 0.0 | 0.0 |
| unparsed | 0.0 | 0.0 | 0.0 | 0.0 |
| out_of_range | 0.2 | 1.3 | 0.0 | 0.5 |
| unreadable | 4.2 | 26.9 | 3.8 | 11.6 |
