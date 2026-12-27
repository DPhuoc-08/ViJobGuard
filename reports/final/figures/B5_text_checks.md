# B5 checks: reposted ads and post length (train, v2)

## Top 15 n-grams with one post per near-duplicate cluster

Same method as B5. All posts: 8437; one post per `cluster_id` (first in train order): 7410. `kept` = n-grams of the original top 15 still in the new top 15.

| label | kept | left the top list | entered the top list | (trống) n-grams in the new list |
|---|---|---|---|---|
| clean | 12 | khách, xxx, bán | đa 7, nghề nhân, phục vụ | 0 |
| warning | 9 | xe, bánh kẹo, kẹo, lơ, lơ xe, xế | 10 năm, toán, kế toán, kế, thuế, tìm | 8 |
| seeding | 13 | lương tháng, tháng 13 | bhyt bhxh, bhtn | 0 |

## Share of posts (%) containing a phrase, by length group

Fields: title, body, benefit, after P0. Length = whitespace-separated syllables of these fields, quartiles over all train posts. Substring match, so shares can differ slightly from B14 (word segmentation).

| phrase | length group | clean | warning | seeding |
|---|---|---|---|---|
| tuyển gấp | Q1 (shortest) | 4.0 | 7.2 | 19.3 |
| tuyển gấp | Q2 | 4.8 | 10.5 | 17.3 |
| tuyển gấp | Q3 | 6.5 | 16.2 | 20.4 |
| tuyển gấp | Q4 (longest) | 9.1 | 14.0 | 16.0 |
| làm ngay | Q1 (shortest) | 2.7 | 3.5 | 9.1 |
| làm ngay | Q2 | 5.8 | 8.7 | 7.4 |
| làm ngay | Q3 | 7.0 | 19.3 | 11.7 |
| làm ngay | Q4 (longest) | 9.1 | 21.9 | 18.1 |
| nhận việc | Q1 (shortest) | 2.0 | 3.7 | 2.4 |
| nhận việc | Q2 | 8.3 | 9.9 | 12.7 |
| nhận việc | Q3 | 11.6 | 20.4 | 16.1 |
| nhận việc | Q4 (longest) | 11.5 | 30.7 | 16.5 |
