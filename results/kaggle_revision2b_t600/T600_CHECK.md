# Fix 7c at 600 ms, and fix 7b at stricter scar thresholds

Counts per b are region missing / timing > 2.2 ms / hidden, over valid atria (healthy tissue activates every node). Region = at least 20 remote nodes.

| run | valid | b=0.05 | b=0.1 | b=0.2 | b=0.4 | b=0.7 |
| --- | --- | --- | --- | --- | --- | --- |
| human cell, 350 ms | 9 valid | 0/0/9 | 2/1/6 | 3/2/4 | 3/4/2 | 3/5/1 |
| human cell, 600 ms | 10 valid | 0/0/10 | 3/1/6 | 3/3/4 | 3/5/2 | 3/6/1 |
| AP, k=2 | 10 valid | 3/4/3 | 3/5/2 | 3/6/1 | 3/6/1 | 3/6/1 |
| AP, k=2.5 | 10 valid | 0/5/5 | 0/6/4 | 0/7/3 | 0/8/2 | 0/8/2 |
| AP, k=3 | 10 valid | 1/3/6 | 1/3/6 | 1/3/6 | 1/4/5 | 1/4/5 |

## Per atrium, human cell: 350 ms -> 600 ms

| case | healthy ms | valid | missing-region nodes b=0.05 / 0.1 / 0.4 | remote ms b=0.05 / 0.4 | category b=0.05 / 0.4 |
| --- | --- | --- | --- | --- | --- |
| 06SR5R | 213 -> 213 | yes -> yes | 0/0/0 -> 0/0/0 | 0.11 / 2.19 -> 0.11 / 2.19 | hidden / hidden -> hidden / hidden |
| 0RZDK2 | 272 -> 272 | yes -> yes | 0/0/0 -> 0/0/0 | 0.33 / 48.87 -> 0.33 / 48.87 | hidden / timing -> hidden / timing |
| 1D7CUD | 346 -> 346 | yes -> yes | 0/846/846 -> 0/894/913 | 0.06 / 23.88 -> 0.06 / 23.88 | hidden / region -> hidden / region |
| 1GU15S | 263 -> 263 | yes -> yes | 0/0/0 -> 0/0/0 | 0.20 / 4.49 -> 0.20 / 4.49 | hidden / timing -> hidden / timing |
| 1MHBF3 | 223 -> 223 | yes -> yes | 0/0/947 -> 0/611/947 | 0.00 / 0.00 -> 0.00 / 0.00 | hidden / region -> hidden / region |
| 23X6SY | 265 -> 265 | yes -> yes | 0/0/0 -> 0/0/0 | 2.19 / 10.23 -> 2.19 / 10.23 | hidden / timing -> hidden / timing |
| 38CWS7 | 248 -> 248 | yes -> yes | 0/0/0 -> 0/0/0 | 0.02 / 0.38 -> 0.02 / 0.38 | hidden / hidden -> hidden / hidden |
| 3C2QTU | 210 -> 210 | yes -> yes | 0/0/0 -> 0/0/0 | 0.18 / 4.23 -> 0.18 / 4.23 | hidden / timing -> hidden / timing |
| 3DA0T2 | 350 -> 429 | no (271) -> yes | 0/0/0 -> 0/0/0 | 0.46 / 14.42 -> 0.45 / 14.25 | hidden / timing -> hidden / timing |
| 4498CA | 238 -> 238 | yes -> yes | 0/140/157 -> 0/157/157 | 0.55 / 23.29 -> 0.55 / 23.29 | hidden / region -> hidden / region |

Reading: if the b = 0.05 twin still leaves the walled-off regions unreached at 600 ms, slow tissue at that conductivity fails to
conduct in the human cell (it acts as block, so 'hidden' stands). If it now reaches them, the 350 ms counts were cut short: use the 600 ms row.