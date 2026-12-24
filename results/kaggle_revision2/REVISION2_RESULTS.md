# Revision 2 results

All entries are exploratory: designed after the earlier results on the same atrium. See each script's docstring for the exact test.

## Fix 2. Probes for 95 % worst-case power (none = not reached by 3,000)

| pool | timing SD ms | position SD mm | omnibus | optimal | optimal, clock unknown |
| --- | --- | --- | --- | --- | --- |
| remote (>= 5 mm) | 2.2 | 0 | 1500 | 100 | 150 |
| remote (>= 5 mm) | 2.2 | 2 | none | 750 | 1500 |
| remote (>= 5 mm) | 2.2 | 5 | none | none | none |
| remote (>= 5 mm) | 4.4 | 0 | none | 300 | 750 |
| remote (>= 5 mm) | 4.4 | 2 | none | 1000 | 2000 |
| remote (>= 5 mm) | 4.4 | 5 | none | none | none |
| remote (>= 5 mm) | 8.7 | 0 | none | 1500 | 3000 |
| remote (>= 5 mm) | 8.7 | 2 | none | 2000 | none |
| remote (>= 5 mm) | 8.7 | 5 | none | none | none |
| remote near (5-15 mm) | 2.2 | 0 | 200 | 30 | 500 |
| remote near (5-15 mm) | 2.2 | 2 | none | 500 | none |
| remote near (5-15 mm) | 2.2 | 5 | none | none | none |
| remote near (5-15 mm) | 4.4 | 0 | none | 150 | none |
| remote near (5-15 mm) | 4.4 | 2 | none | 500 | none |
| remote near (5-15 mm) | 4.4 | 5 | none | none | none |
| remote near (5-15 mm) | 8.7 | 0 | none | 500 | none |
| remote near (5-15 mm) | 8.7 | 2 | none | 1000 | none |
| remote near (5-15 mm) | 8.7 | 5 | none | none | none |
| remote far (> 15 mm) | 2.2 | 0 | 3000 | 150 | 200 |
| remote far (> 15 mm) | 2.2 | 2 | none | 1000 | 1500 |
| remote far (> 15 mm) | 2.2 | 5 | none | none | none |
| remote far (> 15 mm) | 4.4 | 0 | none | 500 | 750 |
| remote far (> 15 mm) | 4.4 | 2 | none | 1500 | 2000 |
| remote far (> 15 mm) | 4.4 | 5 | none | none | none |
| remote far (> 15 mm) | 8.7 | 0 | none | 2000 | 3000 |
| remote far (> 15 mm) | 8.7 | 2 | none | 3000 | none |
| remote far (> 15 mm) | 8.7 | 5 | none | none | none |

## Fix 5b, re-read. Share of repeats called 'block' (mean over the fibre fields; plain twin, not mismatch-aware)

| fibre SD deg | correction fields | probes | real block | slow tissue | gap mean | gap max |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | 0 | 300 | 0.12 | 0.12 | 0.00 | 0.01 |
| 15 | 0 | 1000 | 0.12 | 0.12 | 0.00 | 0.00 |
| 15 | 0 | 3000 | 0.12 | 0.12 | 0.00 | 0.00 |
| 15 | 10 | 300 | 0.36 | 0.35 | 0.01 | 0.06 |
| 15 | 10 | 1000 | 0.42 | 0.39 | 0.03 | 0.10 |
| 15 | 10 | 3000 | 0.46 | 0.43 | 0.02 | 0.12 |
| 15 | 40 | 300 | 0.00 | 0.01 | 0.00 | 0.01 |
| 15 | 40 | 1000 | 0.16 | 0.17 | 0.01 | 0.06 |
| 15 | 40 | 3000 | 0.38 | 0.41 | 0.04 | 0.14 |
| 10 | 0 | 300 | 0.10 | 0.10 | 0.00 | 0.01 |
| 10 | 0 | 1000 | 0.12 | 0.11 | 0.00 | 0.02 |
| 10 | 0 | 3000 | 0.12 | 0.12 | 0.00 | 0.00 |
| 10 | 10 | 300 | 0.36 | 0.33 | 0.03 | 0.09 |
| 10 | 10 | 1000 | 0.42 | 0.40 | 0.03 | 0.10 |
| 10 | 10 | 3000 | 0.48 | 0.46 | 0.02 | 0.09 |
| 10 | 40 | 300 | 0.00 | 0.00 | 0.00 | 0.00 |
| 10 | 40 | 1000 | 0.14 | 0.16 | 0.02 | 0.08 |
| 10 | 40 | 3000 | 0.38 | 0.42 | 0.03 | 0.12 |
| 5 | 0 | 300 | 0.04 | 0.03 | 0.01 | 0.07 |
| 5 | 0 | 1000 | 0.03 | 0.02 | 0.01 | 0.05 |
| 5 | 0 | 3000 | 0.01 | 0.00 | 0.01 | 0.04 |
| 5 | 10 | 300 | 0.33 | 0.31 | 0.01 | 0.04 |
| 5 | 10 | 1000 | 0.39 | 0.35 | 0.04 | 0.11 |
| 5 | 10 | 3000 | 0.42 | 0.37 | 0.04 | 0.19 |
| 5 | 40 | 300 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5 | 40 | 1000 | 0.13 | 0.14 | 0.01 | 0.04 |
| 5 | 40 | 3000 | 0.36 | 0.41 | 0.05 | 0.15 |

## Fix 7b. LGE scars, Aliev-Panfilov (remote ms, block vs slow scar b)

| case | k SD | scar share of wall | largest patch mm2 | blocked nodes | b=0.05 | b=0.1 | b=0.4 | b=0.7 | scar not fully active, b=0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 06SR5RBREL | 2.0 | 0.04 | 125.24 | 118 | 0.74 | 1.56 | 3.99 | 5.16 | 0 |
| 0RZDK210BS | 2.0 | 0.29 | 2447.40 | 2790 | 16.69 | 46.97 | 99.96 | 115.94 | 0 |
| 1D7CUD1955 | 2.0 | 0.33 | 2555.90 | 4392 | 14.58 | 22.24 | 32.54 | 36.16 | 0 |
| 1GU15S0GJ6 | 2.0 | 0.07 | 92.35 | 168 | 2.66 | 5.44 | 12.78 | 16.04 | 0 |
| 1MHBF3G6DC | 2.0 | 0.53 | 3750.88 | 5062 | 0.00 | 0.00 | 0.01 | 0.01 | 0 |
| 23X6SY44VT | 2.0 | 0.17 | 404.51 | 835 | 9.03 | 15.97 | 30.90 | 36.98 | 0 |
| 38CWS74285 | 2.0 | 0.12 | 617.59 | 674 | 0.30 | 0.58 | 1.46 | 1.94 | 0 |
| 3C2QTUNI08 | 2.0 | 0.07 | 71.88 | 228 | 2.15 | 4.25 | 9.24 | 11.21 | 0 |
| 3DA0T2V6JJ | 2.0 | 0.04 | 119.34 | 254 | 3.03 | 6.21 | 11.10 | 12.51 | 0 |
| 4498CA6DZW | 2.0 | 0.51 | 4348.70 | 7375 | 7.28 | 13.84 | 32.08 | 39.37 | 0 |

Atria where b = 0.4 differs from block by more than 2.2 ms: 8 of 10.

## Fix 7c. LGE scars, human atrial cell (remote ms)

| case | k SD | scar share of wall | largest patch mm2 | blocked nodes | b=0.05 | b=0.1 | b=0.4 | b=0.7 | scar not fully active, b=0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 06SR5RBREL | 2.0 | 0.04 | 125.24 | 169 | 1.13 | 2.11 | 7.32 | 10.53 | 79 |
| 0RZDK210BS | 2.0 | 0.29 | 2447.40 | 4440 | 3.74 | 7.75 | 34.40 | 55.54 | 4281 |
| 1D7CUD1955 | 2.0 | 0.33 | 2555.90 | 4722 | none | none | none | none | 4647 |
| 1GU15S0GJ6 | 2.0 | 0.07 | 92.35 | 299 | 1.18 | 2.07 | 16.31 | 28.40 | 149 |
| 1MHBF3G6DC | 2.0 | 0.53 | 3750.88 | 5077 | 0.07 | 0.02 | 0.03 | 0.04 | 5062 |
| 23X6SY44VT | 2.0 | 0.17 | 404.51 | 2259 | 2.96 | 6.60 | 50.41 | 88.83 | 2032 |
| 38CWS74285 | 2.0 | 0.12 | 617.59 | 813 | 0.28 | 0.68 | 2.30 | 4.18 | 655 |
| 3C2QTUNI08 | 2.0 | 0.07 | 71.88 | 234 | 1.49 | 2.91 | 16.86 | 24.40 | 85 |
| 3DA0T2V6JJ | 2.0 | 0.04 | 119.34 | 496 | 0.70 | 1.38 | 2.10 | 2.65 | 396 |
| 4498CA6DZW | 2.0 | 0.51 | 4348.70 | 7748 | none | none | none | none | 7719 |

Atria where b = 0.4 differs from block by more than 2.2 ms: 6 of 10.

## Fix 8. Lesion probes with a registration offset, worst-case power

| noise | offset mm | 1 probe | 3 | 5 | 10 |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.05 | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.05 | 5 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.05 | 10 | 0.74 | 0.73 | 1.00 | 1.00 |
| 0.1 | 0 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.1 | 2 | 0.92 | 1.00 | 1.00 | 1.00 |
| 0.1 | 5 | 0.54 | 0.99 | 1.00 | 1.00 |
| 0.1 | 10 | 0.19 | 0.15 | 0.45 | 1.00 |
| 0.2 | 0 | 0.99 | 0.91 | 0.87 | 1.00 |
| 0.2 | 2 | 0.22 | 0.45 | 0.57 | 0.85 |
| 0.2 | 5 | 0.13 | 0.35 | 0.70 | 0.99 |
| 0.2 | 10 | 0.08 | 0.07 | 0.12 | 0.27 |
