# Phase 5 design: which saved file feeds each figure

Written 2026-12-16, before the figures were drawn. Scripts: `scripts/phase5_prepare.py` (gathers inputs),
`scripts/phase5_figures.py` (draws figures and tables, reads only `results/phase5/inputs/`). Both run on Kaggle.

| Item | Saved input | Kaggle source |
| --- | --- | --- |
| Fig. 1 study overview | `atrium.json`, planar config | rerun atrium run |
| Fig. 2 planar tissue to T = 60 | `planar_T60.npz` (new: solver only), `boundary.json` | notebook1d06a2f0e9 |
| Fig. 3 planar residual maps | `planar_residuals.npz` (new: from the saved seed-0 checkpoints), `seed0.json` | notebook1d06a2f0e9, `results_corrections.zip` |
| Fig. 4 atrium | `atrium_fields.npz`, `atrium.json` | notebookb4eb22aa7f |
| Fig. 5 main figure | `slow_solver_all_b.json` (new: solver only), `slow_twins.json` | notebookae9b2ba60f, `phase2_full.zip` |
| Fig. 6 probe budget | panel a: `results/phase3_v1/results.json` (primary); panel b: `results/phase3_v2/results.json` (exploratory) | phase3-probe-budget, Versions 1 and 2 |
| Fig. 7 ten patient atria | `atria10.json`, `slow_family.json` | phase4-ten-atria |
| Table 1 | `table1.json`, `boundary.json`, `inverse.json`, `atrium.json` | as above |
| Table 2 | `results/phase3_v1/results.json` (primary rows), `results/phase3_v2/results.json` (exploratory rows, labelled) | phase3-probe-budget |
| Supplement | `geometries.json`, `fk.json`, `noise.json`, `mismatch.json` | notebookb4eb22aa7f, notebooka138154bb5 |

Choices made here:

- Nothing is trained. The three new files come from the finite-difference or surface solver, or from saved checkpoints.
- Fig. 5: the slow-conduction summary and the twin summary score the residual over different time windows and the
  electrogram over different probe sets. The solver line therefore uses the twin scoring at all six b values, so line
  and points are comparable. The values at b = 0.2, 0.4, 1.0 and at the true scar must match the stored ones.
- Fig. 4 residual maps are solver-level fields, not neural twins, and are labelled so.
- Fig. 6 panel a shows Version 1 (primary: more than 300 probes at 1% timing error; 0.167 power with 15). Panel b, or the
  supplement, shows Version 2 with "exploratory" in its caption (designed after Version 1's result; 29 probes). Table 2 reports
  both, with a status column. Changed 2026-12-19 (Misalignment_fixes.md, Fix 1).
- Fig. 7 rows use a transferred scar, not each patient's own scar. Data: Xiong et al., 2021.
- Noise and mismatch runs are atrium runs from 2026-11-04 (tensor B). They predate the planar solver correction,
  which does not touch the surface solver.
