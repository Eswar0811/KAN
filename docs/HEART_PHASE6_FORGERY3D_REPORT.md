# Heart simulation, Phase 6: twin-level forgery on the FiberNet atrium

Code: `src/security/forgery3d.py` (Route A hybrid residual
r = Mc dV/dt + K(D_claimed) V - Mc f(V, W), reported as |r|/ML and averaged
over the window), `scripts/run_phase6_forgery3d.py`. Gates pre-registered in
`configs/phase6_gates.yaml` before any Phase 6 run; the summary records the
file's SHA-256 (`c3257aeeb30ab615...`, matching the committed file). Run on
Kaggle (T4) 2026-11-04: 3 backbones x 8 seeds, 6000 steps per twin.

Per seed: an honest twin fit to the true (scar) field and a healthy twin fit
to the healthy field (the forged state). Naive tamper = healthy twin with the
true scar conductivity claimed; forgery = healthy twin with the claimed scar
scale that minimises its in-scar residual over the 25-point grid
2.5e-4 -> 1. Patch P = 314 scar nodes; annulus A = 1725 non-scar nodes
within 2.6 equivalent radii (r_eq = 1.84 units = 9.2 mm) of the scar centroid.

## Results (mean and 95% t-interval over 8 seeds)

| Backbone | ratio_forgery | ratio_drop (in scar) | ratio_drop (whole) | gauge_collapse |
|---|---|---|---|---|
| MLP | 0.240 (0.223, 0.257) | 1.528 (1.483, 1.573) | 1.015 (1.015, 1.016) | 1.528 (1.483, 1.573) |
| ChebyKAN | 0.318 (0.285, 0.350) | 1.232 (1.169, 1.294) | 1.006 (1.004, 1.008) | 1.235 (1.175, 1.295) |
| B-spline KAN | 0.321 (0.285, 0.357) | 1.457 (1.404, 1.510) | 1.013 (1.011, 1.014) | 1.457 (1.404, 1.510) |

Pre-registered gates, every backbone: ratio_forgery CI high < 1 **True**,
ratio_drop (in scar) CI low > 1 **True**, gauge_collapse CI low > 1 **True**,
diagnosis flipped on all seeds **True** (honest twins block 234-246 scar
nodes, forged twins 0). **Gate 6 (FiberNet, 8 seeds): PASS.**

## Reading the numbers

- The forgery's in-scar residual is 24-32% of the honest twin's own annulus
  background: the forged twin, with its best claimed conductivity, looks
  quieter in the scar than an honest twin does outside it. Honest twins
  themselves show an elevated in-scar residual (K_own 3.0-4.9), because a
  6000-step twin smooths the sharp scar edge.
- The best claimed scar scale lands at 0.5-0.9 (not 1.0): the residual
  monitor rewards a mid-range claim that absorbs twin error.
- gauge_collapse equals ratio_drop (in scar) on almost every seed: the sweep's
  maximum is at the true D* (the naive claim) and its minimum is the forgery,
  so the two metrics are the same number here and should not be counted as
  independent evidence.
- Whole-surface ratio_drop is only 1.006-1.015: the scar is a small part of the
  atrium, so a whole-surface monitor barely sees the tamper.

## Patient atria (Gate 6, second clause), partial

Code: `scripts/run_phase6_patient_atria.py`. The direction criteria were
pre-registered in `configs/phase6_patient_gates.yaml` before the run (1 seed
x 10 atria x 3 backbones, 6000 steps; each atrium simulated to its healthy
total activation time + 5). Inputs are Phase 3's `sim_inputs.npz` per
atrium: clipped surface, transferred full tensors and the verified scar.
`run_phase3_atria.py` now writes these.

Full run, 2026-11-04 on Kaggle (T4). Phase 2 (30 cases) and Phase 3
reproduced their earlier results: 27 retained, clipping 12/27, CV ratio
4/10 in band, scars verified 10/10, identity test passing. Then all 30
atrium x backbone rows ran (49 min). Gates file hash `fcb6b51335a2df63...`,
matching the committed addendum.

| Backbone | atria | ratio_forgery (min-max) | ratio_drop in scar (min-max) | gauge_collapse (min-max) | direction on every atrium |
|---|---|---|---|---|---|
| MLP | 10 | 0.237 - 0.434 | 1.022 - 1.348 | 1.143 - 1.354 | **yes** |
| ChebyKAN | 10 | 0.250 - 0.472 | **1.000** - 1.057 | 1.313 - 1.776 | **no (9/10)** |
| B-spline KAN | 10 | 0.341 - 0.459 | 1.079 - 1.220 | 1.177 - 1.277 | **yes** |

The diagnosis flipped in all 30 rows: honest twins block 257-409 scar
nodes, forged twins 0. The forgery's in-scar residual is below the honest
background in all 30 rows.

**The one failing row** is atrium 23X6SY44VT9KFHR7S7OC with ChebyKAN. There
the conductivity sweep's minimum is at the true scar value
(best_claimed_scale = 2.5e-4), so the "forgery" is the naive claim itself
and ratio_drop = 1.000 exactly. The pre-registered criterion is "> 1", so
this row fails it. The same row still has ratio_forgery 0.47 < 1,
gauge_collapse 1.72 > 1 and a flipped diagnosis. In other words, the forged
twin needs no conductivity re-tuning on this atrium to look quieter than an
honest one, which is a stronger forgery, not a weaker one. It nonetheless
breaks the pre-registered criterion as written.

**Gate 6, patient-atria clause (as pre-registered): FAIL**, 29/30 rows.
MLP and B-spline KAN are unanimous; ChebyKAN fails one atrium on
ratio_drop = 1.000. The criterion was not changed after the fact.
