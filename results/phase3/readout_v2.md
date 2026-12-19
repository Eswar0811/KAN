# Phase 3 version 2 results (follow-up chosen after seeing version 1)

**Status: EXPLORATORY.** Designed after Version 1's result was known, and an easier test (all held-out b lie inside the
design range). Report it as exploratory next to Version 1, never as the planned result.
Raw files: results/phase3_v2/ (results.json, report.md; checksums in results/phase3_checksums.txt).

Run: Kaggle notebook eswar08/phase3-probe-budget, Version 2 (run 383662974), CPU, succeeded in 659.2 s on 2026-12-16.
Design: design_v2.md (fixed before the run). The log shows "version 2 text ok" (hash fa64d87a16a3).
Version 1 (readout.md) stays on record and is reported with this. Numbers are copied from the run log.

## Checks
- Remote RMS (% of healthy total): b=0.1 0.627, b=0.4 0.399, b=1.0 2.05. Same as version 1.
- Measured false-alarm rates 0.040 to 0.057.

## Activation-time probes
| position error | timing error (ms) | designed (exploratory) | power / false alarm / plain chi2 false alarm | design set | designed, 5 mm apart | random near (p10-p90) | random anywhere (p10-p90) | power at 15 designed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 mm | 0.5% (1.1) | 4 | 0.954 / 0.047 / 0.048 | 4 | 3 | 10 (6-15) | 70 (45-95) | 1.000 |
| 0 mm | 1% (2.2) | 29 | 0.962 / 0.049 / 0.054 | 33 | >300 | 81 (66-96) | >300 (>300->300) | 0.814 |
| 0 mm | 2% (4.3) | >300 | 0.687 / 0.052 / 0.051 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.212 |
| 0 mm | 4% (8.7) | >300 | 0.151 / 0.051 / 0.053 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.081 |
| 2 mm | 0.5% (1.1) | >300 | 0.234 / 0.048 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.151 |
| 2 mm | 1% (2.2) | >300 | 0.207 / 0.052 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.125 |
| 2 mm | 2% (4.3) | >300 | 0.138 / 0.045 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.102 |
| 2 mm | 4% (8.7) | >300 | 0.114 / 0.048 / 0.945 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.066 |
| 5 mm | 0.5% (1.1) | >300 | 0.070 / 0.051 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.061 |
| 5 mm | 1% (2.2) | >300 | 0.084 / 0.052 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.070 |
| 5 mm | 2% (4.3) | >300 | 0.067 / 0.050 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.057 |
| 5 mm | 4% (8.7) | >300 | 0.072 / 0.049 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.057 |

Added rule designed_near (0 mm): 4 at 0.5% (power 0.952), 27 at 1% (power 0.954, false alarm 0.046),
not reached at 2% (0.720) or 4% (0.154). Not reached anywhere with 2 or 5 mm position error.

Probes per alternative, designed rule, 0 mm, 1%:
design 0.03: 33, 0.05: 13, 0.07: 9, 0.1: 7, 0.15: 8, 0.2: 13, 0.3: 31, 0.4: 3, 0.55: 1, 0.7: 1;
held-out 0.04: 18, 0.085: 8, 0.125: 7, 0.25: 29, 0.35: 13, 0.475: 1, 0.625: 1.

## Lesion probes (no position error)
| noise | features | probes (held-out) | design set | power | false alarm |
| --- | --- | --- | --- | --- | --- |
| 0.05 | amplitude | 1 | 1 | 1.000 | 0.047 |
| 0.05 | downslope | 2 | 4 | 0.968 | 0.051 |
| 0.05 | both | 1 | 1 | 1.000 | 0.050 |
| 0.1 | amplitude | 1 | 1 | 1.000 | 0.057 |
| 0.1 | downslope | >60 | >60 | 0.475 | 0.046 |
| 0.1 | both | 1 | 1 | 1.000 | 0.056 |
| 0.2 | amplitude | 1 | 1 | 0.999 | 0.045 |
| 0.2 | downslope | >60 | >60 | 0.089 | 0.048 |
| 0.2 | both | 1 | 2 | 0.997 | 0.040 |

## Reading
- "15 probes at 1%" is still not reproduced: 29 are needed; 15 give 0.814 (target 0.95).
- Version 2 is an easier test than version 1. Random probes do not use the design set, and they also improved
  (148 to 81 near the scar at 1%), so part of the gain is from the test set and not from better selection.
- The result relies on a dense design grid near b = 0.25-0.3, the hardest region. It covers 0.03-0.7 only.
- With position error, no rule reaches 95%. At 2 mm and 0.5% or 1% timing error, designed power is LOWER than in
  version 1 (0.234 vs 0.476; 0.207 vs 0.331).
