# B9a: manual review of near-duplicate pairs (#8)
Rater: Phước. Question per pair: is it the same job posting (reposted)? Round 1: 20 pairs in [0.8, 0.95), cosine shown. Blind round: 15 new pairs in [0.5, 0.8) plus 3 round-1 pairs repeated, cosine and ids hidden, order shuffled.

| cosine | same_post | share | wilson95 |
|---|---|---|---|
| [0.50, 0.60) | 1/3 | 0.33 | 0.06-0.79 |
| [0.60, 0.70) | 1/4 | 0.25 | 0.05-0.70 |
| [0.70, 0.80) | 8/8 | 1.0 | 0.68-1.00 |
| [0.80, 0.90) | 10/10 | 1.0 | 0.72-1.00 |
| [0.90, 0.95) | 10/10 | 1.0 | 0.72-1.00 |
| >= 0.70 (pooled) | 28/28 | 1.0 | 0.88-1.00 |

Repeat consistency: 3/3 repeated pairs got the same label as in round 1.
