# Probe budget (probes needed for 95% power at 5% false alarm)

| timing error | b (reported scar conductivity) | random, within 5 mm of scar | random, anywhere | best sites (oracle, lower limit) | best sites (held-out design) | RMS delta (% of total) |
| --- | --- | --- | --- | --- | --- | --- |
| 1% | 0.05 | 65 | >300 | 11 | 12 | 0.48 |
| 1% | 0.1 | 28 | 190 | 7 | 7 | 0.64 |
| 1% | 0.2 | 26 | 180 | 7 | 29 | 0.65 |
| 1% | 0.4 | 28 | >300 | 2 | 2 | 0.45 |
| 1% | 0.7 | 10 | 45 | 1 | 1 | 1.28 |
| 1% | 1.0 | 7 | 20 | 1 | 1 | 2.10 |
| 4% | 0.05 | >300 | >300 | >300 | >300 | 0.48 |
| 4% | 0.1 | >300 | >300 | >300 | >300 | 0.64 |
| 4% | 0.2 | >300 | >300 | >300 | >300 | 0.65 |
| 4% | 0.4 | >300 | >300 | >300 | >300 | 0.45 |
| 4% | 0.7 | 160 | >300 | 8 | 8 | 1.28 |
| 4% | 1.0 | 50 | >300 | 3 | 3 | 2.10 |

Worst case over all slow alternatives (b < 1), greedy max-min site choice:

- timing error 1%: 15 probes
- timing error 4%: >300 probes

Oracle best sites were chosen knowing the target twin and are a lower limit. Independent Gaussian errors assumed.
