# Revision 2b results

Exploratory checks (designed after the earlier results on the same atrium). Scripts: scripts/revision2b/.

## Fix 2. Probes for 95 % worst-case power, up to 8,000 (- = not reached)

| pool | timing SD ms | position SD mm | omnibus | likelihood ratio | LR, clock unknown |
| --- | --- | --- | --- | --- | --- |
| remote (>= 5 mm) | 2.2 | 0 | 1500 | 100 | 150 |
| remote (>= 5 mm) | 2.2 | 2 | - | 750 | 1500 |
| remote (>= 5 mm) | 2.2 | 5 | - | 4000 | 6000 |
| remote (>= 5 mm) | 4.4 | 0 | - | 300 | 750 |
| remote (>= 5 mm) | 4.4 | 2 | - | 1000 | 2000 |
| remote (>= 5 mm) | 4.4 | 5 | - | 4000 | 8000 |
| remote (>= 5 mm) | 8.7 | 0 | - | 1500 | 3000 |
| remote (>= 5 mm) | 8.7 | 2 | - | 2000 | 4000 |
| remote (>= 5 mm) | 8.7 | 5 | - | 6000 | - |
| remote near (5-15 mm) | 2.2 | 0 | 200 | 30 | 500 |
| remote near (5-15 mm) | 2.2 | 2 | - | 500 | - |
| remote near (5-15 mm) | 2.2 | 5 | - | - | - |
| remote near (5-15 mm) | 4.4 | 0 | - | 150 | - |
| remote near (5-15 mm) | 4.4 | 2 | - | 500 | - |
| remote near (5-15 mm) | 4.4 | 5 | - | - | - |
| remote near (5-15 mm) | 8.7 | 0 | - | 500 | - |
| remote near (5-15 mm) | 8.7 | 2 | - | 1000 | - |
| remote near (5-15 mm) | 8.7 | 5 | - | - | - |
| remote far (> 15 mm) | 2.2 | 0 | 3000 | 150 | 200 |
| remote far (> 15 mm) | 2.2 | 2 | - | 1000 | 1500 |
| remote far (> 15 mm) | 2.2 | 5 | - | 4000 | - |
| remote far (> 15 mm) | 4.4 | 0 | - | 500 | 750 |
| remote far (> 15 mm) | 4.4 | 2 | - | 1500 | 2000 |
| remote far (> 15 mm) | 4.4 | 5 | - | 6000 | - |
| remote far (> 15 mm) | 8.7 | 0 | - | 2000 | 3000 |
| remote far (> 15 mm) | 8.7 | 2 | - | 3000 | 6000 |
| remote far (> 15 mm) | 8.7 | 5 | - | - | - |

## LGE scars, Aliev-Panfilov

Valid atria (healthy tissue activates every node): 10 of 10.

| case | scar % of wall | blocked nodes | total ms | b=0.05 | b=0.1 | b=0.4 | missing-region nodes, b=0.4 | category b=0.05 | category b=0.4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 06SR5R | 4.2 | 118 | 262 | 0.74 | 1.56 | 3.99 | 0 | hidden | timing > 2.2 ms |
| 0RZDK2 | 29.4 | 2790 | 298 | 16.69 | 46.97 | 99.96 | 0 | timing > 2.2 ms | timing > 2.2 ms |
| 1D7CUD | 33.0 | 4392 | 358 | 14.58 | 22.24 | 32.54 | 913 | region missing | region missing |
| 1GU15S | 7.3 | 168 | 294 | 2.66 | 5.44 | 12.78 | 0 | timing > 2.2 ms | timing > 2.2 ms |
| 1MHBF3 | 53.4 | 5062 | 265 | 0.00 | 0.00 | 0.01 | 947 | region missing | region missing |
| 23X6SY | 17.3 | 835 | 293 | 9.03 | 15.97 | 30.90 | 0 | timing > 2.2 ms | timing > 2.2 ms |
| 38CWS7 | 11.7 | 674 | 250 | 0.30 | 0.58 | 1.46 | 0 | hidden | hidden |
| 3C2QTU | 6.9 | 228 | 241 | 2.15 | 4.25 | 9.24 | 0 | hidden | timing > 2.2 ms |
| 3DA0T2 | 4.2 | 254 | 434 | 3.03 | 6.21 | 11.10 | 0 | timing > 2.2 ms | timing > 2.2 ms |
| 4498CA | 50.6 | 7375 | 264 | 7.28 | 13.83 | 32.07 | 157 | region missing | region missing |

b = 0.05: region missing 3, timing > 2.2 ms 4, hidden 3 (of 10)
b = 0.1: region missing 3, timing > 2.2 ms 5, hidden 2 (of 10)
b = 0.4: region missing 3, timing > 2.2 ms 6, hidden 1 (of 10)
b = 0.7: region missing 3, timing > 2.2 ms 6, hidden 1 (of 10)

## LGE scars, human atrial cell

Valid atria (healthy tissue activates every node): 9 of 10. Invalid: 3DA0T2 (271 nodes)

| case | scar % of wall | blocked nodes | total ms | b=0.05 | b=0.1 | b=0.4 | missing-region nodes, b=0.4 | category b=0.05 | category b=0.4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 06SR5R | 4.2 | 120 | 213 | 0.11 | 0.30 | 2.19 | 0 | hidden | hidden |
| 0RZDK2 | 29.4 | 2950 | 272 | 0.33 | 1.72 | 48.87 | 0 | hidden | timing > 2.2 ms |
| 1D7CUD | 33.0 | 4410 | 346 | 0.06 | 15.26 | 23.88 | 846 | hidden | region missing |
| 1GU15S | 7.3 | 172 | 263 | 0.20 | 0.47 | 4.49 | 0 | hidden | timing > 2.2 ms |
| 1MHBF3 | 53.4 | 5071 | 223 | 0.00 | 0.00 | 0.00 | 947 | hidden | region missing |
| 23X6SY | 17.3 | 882 | 265 | 2.19 | 3.40 | 10.23 | 0 | hidden | timing > 2.2 ms |
| 38CWS7 | 11.7 | 697 | 248 | 0.02 | 0.06 | 0.38 | 0 | hidden | hidden |
| 3C2QTU | 6.9 | 228 | 210 | 0.18 | 0.51 | 4.23 | 0 | hidden | timing > 2.2 ms |
| 4498CA | 50.6 | 7378 | 238 | 0.55 | 1.05 | 23.29 | 157 | hidden | region missing |

b = 0.05: region missing 0, timing > 2.2 ms 0, hidden 9 (of 9)
b = 0.1: region missing 2, timing > 2.2 ms 1, hidden 6 (of 9)
b = 0.4: region missing 3, timing > 2.2 ms 4, hidden 2 (of 9)
b = 0.7: region missing 3, timing > 2.2 ms 5, hidden 1 (of 9)

## Fix 8. Lesion probes, worst-case power: goodness of fit (revision 2) / likelihood ratio (2b)

| noise | offset mm | 1 probe | 3 probes | 5 probes | 10 probes |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 0.05 | 2.0 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 0.05 | 5.0 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 0.05 | 10.0 | 0.74 / 1.00 | 0.73 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 0.1 | 0 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 0.1 | 2.0 | 0.92 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 0.1 | 5.0 | 0.54 / 1.00 | 0.99 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| 0.1 | 10.0 | 0.19 / 0.96 | 0.15 / 1.00 | 0.45 / 1.00 | 1.00 / 1.00 |
| 0.2 | 0 | 0.99 / 1.00 | 0.91 / 1.00 | 0.87 / 1.00 | 1.00 / 1.00 |
| 0.2 | 2.0 | 0.22 / 0.99 | 0.45 / 1.00 | 0.57 / 1.00 | 0.85 / 1.00 |
| 0.2 | 5.0 | 0.13 / 0.83 | 0.35 / 1.00 | 0.70 / 1.00 | 0.99 / 1.00 |
| 0.2 | 10.0 | 0.08 / 0.53 | 0.07 / 1.00 | 0.12 / 1.00 | 0.27 / 1.00 |
