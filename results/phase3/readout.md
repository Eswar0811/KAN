# Phase 3 results: probe budget with a held-out test

**Status: PRIMARY.** Design and test sets were fixed before the run (design.md). This is the headline probe result.
Raw files: results/phase3_v1/ (results.json, report.md; checksums in results/phase3_checksums.txt).

Run: Kaggle notebook eswar08/phase3-probe-budget, Version 1 (run 383644730), CPU, succeeded in 338.7 s on 2026-12-16.
Design: design.md (fixed before the run). The typed script passed its hash check (e2a4a1ecf554).
Numbers below are copied from the run log. results.json and report.md are in the run output (not yet downloaded).

## Checks
- Remote RMS difference (% of healthy total): b=0.1 0.627, b=0.4 0.399, b=1.0 2.05 (match the values expected beforehand).
- Healthy total 16.86; usable sites 8529; sites within 5 mm of the scar 356.

## Activation-time probes
Probes needed for 95% power against the worst held-out alternative at 5% false alarm (">300" = not reached).

| position error | timing error (ms) | designed | power / false alarm / plain chi2 false alarm | design set | designed, 5 mm apart | random near (p10-p90) | random anywhere (p10-p90) | power at 15 designed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 mm | 0.5% (1.1) | 67 | 0.981 / 0.049 / 0.048 | 2 | 17 | 17 (10-24) | 112 (76-151) | 0.686 |
| 0 mm | 1% (2.2) | >300 | 0.742 / 0.050 / 0.050 | 14 | >300 | 148 (129-167) | >300 (>300->300) | 0.167 |
| 0 mm | 2% (4.3) | >300 | 0.164 / 0.051 / 0.049 | 168 | >300 | >300 (>300->300) | >300 (>300->300) | 0.073 |
| 0 mm | 4% (8.7) | >300 | 0.069 / 0.050 / 0.048 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.055 |
| 2 mm | 0.5% (1.1) | >300 | 0.476 / 0.053 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.184 |
| 2 mm | 1% (2.2) | >300 | 0.331 / 0.049 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.081 |
| 2 mm | 2% (4.3) | >300 | 0.090 / 0.049 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.062 |
| 2 mm | 4% (8.7) | >300 | 0.054 / 0.055 / 0.987 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.057 |
| 5 mm | 0.5% (1.1) | >300 | 0.060 / 0.049 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.058 |
| 5 mm | 1% (2.2) | >300 | 0.058 / 0.054 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.059 |
| 5 mm | 2% (4.3) | >300 | 0.061 / 0.052 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.056 |
| 5 mm | 4% (8.7) | >300 | 0.054 / 0.051 / 1.000 | >300 | >300 | >300 (>300->300) | >300 (>300->300) | 0.048 |

Probes needed per alternative, designed rule, 0 mm, 1% (from results.json):
design b=0.05: 14, 0.1: 7, 0.2: 13, 0.4: 13, 0.7: 1; held-out b=0.03: 35, 0.07: 9, 0.15: 7, 0.3: not reached, 0.55: 1.

## Lesion (electrogram) probes, 60 available, no position error

| noise | features | probes (held-out) | design set | power | false alarm |
| --- | --- | --- | --- | --- | --- |
| 0.05 | amplitude | 1 | 1 | 1.000 | 0.045 |
| 0.05 | downslope | 4 | 2 | 0.955 | 0.050 |
| 0.05 | both | 1 | 1 | 1.000 | 0.044 |
| 0.1 | amplitude | 1 | 1 | 1.000 | 0.051 |
| 0.1 | downslope | >60 | >60 | 0.291 | 0.049 |
| 0.1 | both | 1 | 1 | 1.000 | 0.052 |
| 0.2 | amplitude | 1 | 1 | 0.963 | 0.042 |
| 0.2 | downslope | >60 | >60 | 0.069 | 0.054 |
| 0.2 | both | 2 | 1 | 1.000 | 0.050 |

## What this changes
- The earlier "15 probes at 1% timing error" does not survive the held-out test. On the design set the budget is 14, but
  15 designed probes have 0.167 worst-case power on the held-out set, and 300 reach only 0.742. b=0.3 is the case missed.
- Random probes within 5 mm of the scar (148, p10-p90 129-167) beat the designed set at 1%.
- With 2 mm or 5 mm position error, no activation-time rule reaches 95% with up to 300 probes.
- A test that ignores position error is unusable: false-alarm rate 0.99-1.00 instead of 0.05.
- Over the lesion, amplitude needs 1 probe at all three noise levels.

## Limits to state with the lesion result
- Solver recordings compared with solver recordings: no neural-twin fitting error (Phase 2 found amplitude overlapped for some twins).
- No probe position error in the lesion test; the lesion location is taken as known; one lesion, one pacing site.
- Word as "for the alternatives tested, at this noise level". Numerical result, not a theorem.

## Open
- Guide step 3.7: compare 1.1-8.7 ms with a published mapping error and cite it (none found yet).
