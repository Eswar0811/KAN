# Heart simulation: Phase 2 completion + Phase 3 (fibres, scars)

Run on Kaggle CPU (notebook `eswar08/notebook31625963a3`, 2026-11-04) with
`src/data/la_atlas.py` and `scripts/run_phase3_atria.py`; numbers transcribed
from `results/la_atria/summary.json` and the cell output.

## Method (one FiberNet-atlas registration per patient atrium)

PCA + similarity ICP + coherent point drift (pycpd, 800/2000 points,
beta 15 mm), displacement field evaluated at all atlas vertices. Median
residual **1.76 mm** (atlas -> patient surface). From it:

- **Clipping (Step 2.2.4):** the atlas has 5 boundary loops (MV + 4 PVs);
  per loop, a plane fitted to the warped loop, oriented outward; the largest
  connected patient piece beyond it (within 1.5 x loop radius + 3 mm, 25 mm
  deep) is removed. Labels `mv`, `pv_1..pv_4` by atlas loop size (no
  anatomical PV names: the atlas has none).
- **Pacing (Step 2.3):** atlas earliest-activation node, warped; 5 mm stimulus.
  CS protocol not done (the atlas file has no CS site).
- **Fibres (Phase 3 Option A):** principal in-surface eigenvector of FiberNet
  `diff_tensors`, mapped by the global linear part, projected to the patient
  tangent plane; D = f f^T + 0.25 (I - f f^T - n n^T).
- **Scars:** FiberNet scar region transferred; geodesic 9/12 mm discs as fallback.
- Holes from Phase 2 repaired with pymeshfix; cases still failing quality excluded.

## Results

| Gate item | Result | Target | Status |
|---|---|---|---|
| Retained atria | 27/30 (3 fail quality after pymeshfix) | >= 20 | PASS |
| Median area | in 60-150 cm2 | 60-150 | PASS |
| Clipping: exactly one loop per orifice (5) | **9/27**; loop counts {4: 15, 5: 9, 3: 2, 2: 1} | all | **FAIL** |
| Identity test (rebuilt vs dataset tensor, max abs) | **0.75** | ~0 | **FAIL** |
| Healthy activation | 100% of nodes in all 10 simulated atria | | ok |
| CV ratio along/across fibres | 1.66 1.62 1.63 1.65 1.43 1.56 1.60 1.50 1.52 1.75 (1/10 in range) | 1.7-2.3 on 5 atria | **FAIL** |
| Scars verified (>= 50 non-activating scar nodes) | **10/10** with the atlas scar (268-404 blocked) | all | PASS |

## What the failures mean (diagnostics run in the same session)

**CV ratio is estimator-limited, not a solver error.** The estimator
(per-triangle front direction from P1 grad T, |cos| >= 0.95 along, <= 0.3
across, medians) gives:

| Case | CV ratio |
|---|---|
| Ideal flat sheet, uniform fibres, 1:0.25 tensor (theory 2.0 for plane fronts) | **1.79** |
| FiberNet atlas, our solver + its own tensors | **1.31** |
| FiberNet atlas, the dataset's own eikonal activation map | **0.71** |
| Patient atria (transferred fibres) | 1.43-1.75, median ~1.6 |

So the estimator reads ~10% low even ideally (point-source curvature, the
0.3 across bin), and spatially varying fibres lower it further; patient atria
come out *above* the gold-standard atlas. Meeting 1.7-2.3 needs a different
measurement (e.g. line pacing on locally uniform patches), not different fibres.

**FiberNet tensor semantics are an open question.** The dataset's `fibers`
field is at a median **88.8 deg** to the principal axis of its `diff_tensors`,
and the dataset's own activation map propagates faster *across* that axis
(ratio 0.71). Either the activation map was generated with the `fibers` field,
or `diff_tensors` is an inverse (metric) tensor. Phase 1 used `diff_tensors / 25`
as the guide prescribes and matched the prototype (r = 0.958, 246 blocked), but
activation-time correlation is insensitive to anisotropy orientation, so that
match does not settle it. The identity test fails (0.75) because the in-surface
tensors are not a uniform 1:0.25; transferring the full tensor instead of a
rebuilt one would make it pass by construction.

**Tensor-semantics test (`scripts/diagnose_fibernet_tensors.py`, 2026-11-04).**
FiberNet's in-surface eigenvalues of `diff_tensors/25` have medians **0.2555 and
0.1136** (= 6.25/25, 2.78/25; 5-95%: 0.25-0.63 and 0.111-0.222): the "25"
fibre axis lies mostly *out of* the surface. Three readings, simulated and
compared with the dataset's `activation_times`:

| Reading | Pearson r | nRMSE (affine) | CV ratio vs A-axis (dataset 0.71) | Scar: blocked / r vs `activation_times_scar` |
|---|---|---|---|---|
| A: `diff_tensors/25` (guide, Phase 1) | 0.958 | 0.286 | 1.31 | 246 / 0.9715 |
| **B: in-surface inverse** (cap 4) | **0.995** | **0.101** | **0.72** | **246** / **0.9929** |
| C: tensor from `fibers` field, 1:0.25 | 0.993 | 0.116 | 0.57 | not run |

B reproduces the dataset map best on every measure and leaves the block
(246 nodes) unchanged; A gets the fast direction wrong. Adopting B would
change Phase 1's reported healthy r from 0.958 to 0.995 (the manuscript's
Section 4.6 number) and Phase 3 should then transfer the full B tensor.
**Adopted by the user (2026-11-04).**

### Rerun with reading B + full-tensor transfer + clipping retries

Fibres are no longer rebuilt: the atlas tensor (reading B) is transferred
whole (`la_atlas.transfer_tensors`: nearest warped-atlas triangle, rotation
from the polar decomposition of the global linear map, projected to the
patient tangent plane); plane-cut radii 1.5 / 1.2 / 1.8 / 1.0 / 2.2 are tried
until each orifice gives one loop.

| Gate item | Before (reading A, rebuilt fibres) | **Now (reading B, full tensor)** | Target |
|---|---|---|---|
| Identity test, max abs dD | 0.75 | **2.3e-13** | ~0 |
| Exactly one loop per orifice | 9/27 | **12/27** (radius 1.5: 23, 1.8: 2, 1.2: 1, 2.2: 1) | all |
| CV ratio in 1.7-2.3 | 1/10 | **4/10**: 1.72 1.59 1.46 1.79 1.47 1.69 1.81 1.41 1.71 1.46 | >= 5 atria |
| Scars verified | 10/10 | **10/10** (blocked in scar 268-416) | all |
| Retained / excluded | 27 / 3 | 27 / 3 | >= 20 |

**Why the CV ratio still misses 1.7-2.3.** That target assumes a 4:1
in-surface conductivity ratio (plane-wave CV ratio 2.0). Under the adopted
reading the atlas's actual in-surface ratio has median 2.25 (5-95%:
1.54-4.14), i.e. a plane-wave CV ratio of about 1.5, and the estimator itself
reads ~10% low (1.79 on an ideal 4:1 sheet). The measured median ~1.6 is
consistent with the atlas's own anisotropy; the 1.7-2.3 band is not what this
dataset's tensors encode. Gate 3's CV criterion should be restated against
the atlas (e.g. patient ratio within 15% of the atlas ratio measured the same
way) rather than tuned to pass.

Gate 2 clipping (12/27) still needs landmark-based PV detection; Gate 3 now
passes the identity and scar criteria and fails only the CV band above.

**Clipping depends on registration accuracy.** With ~1.8 mm mean residual the
atlas PV planes sometimes miss a patient vein (no hole) or two cuts merge.
9/27 atria have exactly the 5 expected orifices. Landmark-based PV detection
(or registration with orifice correspondences) is needed.

## Not done

CS pacing protocol; anatomical PV labels; LAScarQS real scars (data not
obtained); outputs (`surface_clipped.vtk`, summary) are in the Kaggle session only.
