# Heart simulation, Phase 7 (partial): electrogram probe-budget AUROC

Code: `src/security/electrograms.py` (infinite-medium unipolar
pseudo-electrogram phi = -int (D grad V) . grad(1/|x - x_e|) as a precomputed
lead-field matrix; per-probe scores), `scripts/run_phase7_probe_auroc.py`.
FiberNet atrium, 20 honest/forged pairs of 6000-step MLP twins (the honest
twin is fit to the true scar field, the forged twin to the healthy field),
electrodes 1 mm off the surface. Each twin's electrograms use its claimed
conductivity, so the forged twin claims healthy tissue in the scar. Observed
electrograms come from the solver's true field. Candidate electrodes: 314
scar nodes, 356 border nodes (non-scar, <= 5 mm from scar), 400 random nodes.
Run on Kaggle (T4) 2026-11-04.

## Scores

- **shape** = 1 - Pearson r, the la_sim prototype metric. It was the only
  score in the first run, which gave scar AUROC 0.00
  (`results/probe_auroc/summary_shape_v1.json`).
- **amplitude** = |ln(peak-to-peak twin / peak-to-peak observed)|, the
  voltage-mapping idea: scar shows up as low electrogram amplitude.
- **rel_error** = ||twin - observed|| / ||observed||.

amplitude and rel_error were added after the first run and are labelled
exploratory in `summary.json`. Gate 7 needs only "reported with CI", so no
gate was redefined.

## AUROC (95% bootstrap CI over 20 pairs; mean score honest / forged)

| Score | Placement | m = 1 | m = 3 | m = 8 | m = 20 |
|---|---|---|---|---|---|
| shape | scar | **0.00** [0.00, 0.00] (1.131 / 0.203) | 0.00 | 0.00 | 0.00 |
| shape | border | 0.29 [0.10, 0.50] | 0.66 [0.46, 0.84] | 0.23 [0.07, 0.43] | 0.15 [0.00, 0.31] |
| shape | random | 0.99 [0.97, 1.00] | 1.00 | 1.00 | 0.99 [0.98, 1.00] |
| amplitude | scar | **1.00** [1.00, 1.00] (0.212 / 0.699) | 1.00 | 1.00 | 1.00 |
| amplitude | border | 0.18 [0.07, 0.32] | 0.28 [0.14, 0.46] | 0.58 [0.39, 0.76] | 0.60 [0.41, 0.78] |
| amplitude | random | 0.98 [0.95, 1.00] | 0.94 [0.86, 0.99] | 0.93 [0.84, 0.99] | 1.00 |
| rel_error | scar | 0.00 [0.00, 0.00] (3.385 / 1.125) | 0.00 | 0.00 | 0.00 |
| rel_error | border | 0.00 | 0.00 | 0.00 | 0.00 |
| rel_error | random | 0.01 [0.00, 0.04] | 0.25 [0.10, 0.45] | 0.18 [0.04, 0.33] | 0.27 [0.10, 0.46] |

A perfect forger is the healthy solver field itself, with no twin error.
Its mean scores against the observations are:

| Placement | shape | amplitude | rel_error |
|---|---|---|---|
| scar | 0.207 | 0.732 | 1.089 |
| border | 0.121 | 0.154 | 0.471 |
| random | 0.066 | 0.050 | 0.233 |

## What this shows

- **Gate 7 (probe part):** the scar m = 1 AUROC is reported with a 95% CI
  over 20 pairs. It is 0.00 on the prototype shape score and 1.00 on the
  amplitude score.
- Over the scar, the forgery's electrogram has a similar shape (perfect
  forger r = 0.79) but about twice the amplitude (e^0.73), because it claims
  conducting tissue under the electrode. An amplitude-blind score cannot see
  this, and a voltage-mapping score sees it with one probe.
- The honest twins fail the shape and rel_error scores over the scar
  (r = -0.13, error 3.4x the signal) even though their amplitude is about
  right. A likely cause is that the electrogram above a scar is set by the
  small V gradient across the scar's edge ring, which a 6000-step twin
  (rel L2 0.059) smooths away. Twin error, not the forgery, then dominates
  any shape- or error-based comparison. This has not been tested yet; the
  20000-step twins from Phase 5 (rel L2 0.029) would test it.
- At random sites, both shape and amplitude separate well (AUROC 0.93 to
  1.00), because the activation downstream of the scar differs. At the
  border, nothing separates reliably.

## EDGAR heart-torso (Steps 7.1-7.3), Charles_PSTOV-12-07-29

Code: `scripts/run_phase7_edgar.py` -> `results/edgar3d/summary.json`. Run
on Kaggle 2026-11-04 from the private dataset `eswar08/charles-pstov-12-07-29`.

**Setup.**
- Geometry: the registered myocardium (350 nodes, median edge 15.3 mm) is
  refined twice to 5 600 nodes for the surface solver. The torso has 352
  nodes and 120 electrodes. Everything stays in 3-D.
- Forward model: the case's own forward matrix (120 x 350) applied to -V on
  the original heart nodes.
- Recordings: the 22 CARTO pacing sites (17 LV, 5 RV) were each paced in
  the model. The nearest mesh node is a median 6.8 mm from the CARTO
  coordinate. They were compared with all 17-34 recorded beats per site
  (120 leads, 306 samples at 2 kHz).

**Validation (Gate 7, first clause).**

| Quantity | Value |
|---|---|
| Time scale (fitted once, all sites) | 2.5 ms per model unit |
| **Median per-lead Pearson r, simulated vs measured BSPM** | **0.30** (quartiles -0.48 / 0.30 / 0.72) |
| Pacing-site identification (best-matching simulation = true site) | 4/22 = 0.18 (chance 0.045) |
| Median distance between true and picked site | 47 mm |

The median is reported, as the guide asks, without over-claiming. The model
is crude: a closed epi+endo surface with isotropic conduction, no fibres, no
transmural path, and a uniform double-layer source. So a moderate 0.30 is
plausible. Identifying the pacing site at 4x chance shows the simulated
torso maps carry some site-specific information, but not enough to localise
reliably.

**Body-surface defence (Step 7.3).** A 15 mm scar disc on the LV, 40 mm
from LV site 1: 107 triangles, 69 nodes, 40 of them blocked. The true
(scarred) and forged (healthy) torso signals were compared lead by lead:

| Quantity | Value |
|---|---|
| Per-lead r, true vs forged | median **0.9989**, min 0.9917; 0% of leads below 0.99 |
| Per-lead amplitude difference abs(ln ratio) | median 0.003, max 0.013 |

The body surface essentially cannot see this scar, even for a perfect
forger with zero twin error. That matches the guide's prediction ("weak
separation far from the lesion"). Together with the electrogram results
above, the defence has to come from catheter electrograms over the scar,
using the amplitude score, not from a body-surface ECG.

## Adaptive adversary (Step 7.3, third bullet)

Code: `scripts/run_phase7_adaptive.py` -> `results/adaptive_adversary/summary.json`.
Run on Kaggle (T4) 2026-11-04 with 5 seeds and 6000-step MLP twins.

**Setup.**
- Probes: 10 electrodes over the FiberNet scar, 1 mm off the surface. The
  attacker knows the locations of 5 of them; the other 5 are held out.
- Forged twin: fit to the healthy field (it claims healthy tissue) plus an
  extra term, λ times the relative squared error between its claimed
  electrograms and the observed ones at the 5 known probes.
- Detection: the amplitude score (the primary score for scar probes), as
  AUROC of forged vs honest twins.
- Leak: the forged twin's in-scar Route A residual under its claimed
  (healthy) conductivity, divided by the honest twin's annulus background.
  This is ratio_forgery with b = 1; above 1 means the residual monitor
  would flag the twin.

| λ | leak (residual / honest background) | amplitude AUROC, known probes | amplitude AUROC, held-out probes | forged twin still shows no block |
|---|---|---|---|---|
| 0 (plain forgery) | 0.24 | **1.00** | **1.00** | 5/5 |
| 0.3 | 0.85 | 0.00 | 0.24 | 5/5 |
| 1 | 0.89 | 0.00 | 0.28 | 5/5 |
| 3 | **1.15** | 0.00 | 0.28 | 5/5 |
| 10 | **1.56** | 0.04 | 0.20 | 5/5 |
| 30 | **2.08** | 0.20 | 0.24 | 5/5 |

Honest-twin amplitude scores are 0.19-0.36. They are limited by the
6000-step twins' own error near the scar.

**What this shows (the trade-off curve the guide asks for).**
- Matching the electrograms is cheap for the attacker. Already at λ = 0.3
  the forged twin's electrograms match the observations better than honest
  twins do, at known probes (AUROC 0) and also at held-out scar probes
  (0.24, since neighbouring scar probes are correlated). The diagnosis is
  still "no block" in every case.
- The price is paid in the physics residual. The leak rises steadily with
  λ, from 0.24 to 0.85, 0.89, 1.15, 1.56 and 2.08. At λ ≥ 3 the in-scar
  residual exceeds the honest background, so the Phase 6 monitor would
  flag the twin.
- **There is a window, λ ≈ 0.3-1, where the adaptive forgery beats both
  monitors at once**: the electrograms match and the residual is below
  background (0.85-0.89). Neither defence alone, nor this pair together,
  stops a probe-aware attacker at these settings. The margin is thin,
  though (leak 0.85-0.89 against a threshold of 1). Promising next steps:
  - a tighter residual threshold calibrated on honest twins;
  - more accurate honest twins (the 20 000-step budget), so honest
    electrogram scores drop;
  - probes the attacker cannot know (random placement at examination time).

## Not run
- The BEM torso transfer matrix.
