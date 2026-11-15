# Heart simulation, Phase 1: P1 surface solver (Gate 1)

Guide: `HEART_SIMULATION_IMPLEMENTATION_GUIDE.md`, Phase 1. Run on Kaggle CPU
(notebook `eswar08/notebook31625963a3`, 2026-11-04) via `kaggle/build_cell.ps1`;
numbers below are transcribed from that run's output.

## What was built

| File | Role |
|---|---|
| `src/solvers/aliev_panfilov_surface.py` | P1 surface FEM, lumped mass, explicit Euler; reaction = FD solver's own `_reaction`; eigsh stability guard; FiberNet loader, flat-grid and icosphere meshes |
| `tests/test_surface_solver.py` | Gate 1 tests (4) |
| `configs/la_surface.yaml`, `scripts/run_la_surface.py` | FiberNet healthy + true-scar run -> `results/la_surface/{fields.npz,summary.json,report.md}` |
| `scripts/diagnose_surface_phase1.py` | Diagnostics behind the two test restatements below |
| `benchmark/manifest.yaml` | new `la_surface` stage |

`reproduction/la_sim.py` (the prototype the guide says to promote) is not in the
repository, so the solver was rebuilt from the guide's Step 1.1 specification.

## Gate 1 result: PASS (4/4 tests, run script exit 0)

| Check | Result | Target |
|---|---|---|
| FiberNet healthy Pearson r vs dataset `activation_times` | **0.9582** (8843/8843 nodes activate) | >= 0.95; prototype 0.958 |
| FiberNet true-scar blocked nodes | **246** (all 246 inside the scar) | prototype 246 |
| Scar run Pearson r vs dataset `activation_times_scar` | 0.9715 | n/a |
| Healthy total activation time | 27.83 | n/a |
| Stability bound (FiberNet, mean edge 0.217) | 0.01560 vs dt = 0.004 | dt < bound |
| Flat sheet, matched operator, rel L2 vs FD | 2.6e-4, 0 px mismatch | <= 0.02 |
| Flat sheet block classification | `conduction_block` both | identical |
| Sphere CV convergence (fit), mean edge 0.378/0.189/0.094 | 1.37643 / 1.38558 / 1.38758, order 2.20 | monotone, order >= 1 |
| Stability guard | raises ValueError at dt = 0.05 (bound 0.0054) | raises |

The prototype's `summary.json` is not available either; the 3-s.f. check is
against its published numbers (guide Section 0.2), both matched exactly.

## Update 2026-11-04: tensor reading B adopted

`load_fibernet_vtk` now defaults to `reading="inverse_in_surface"` (in-surface
inverse of `diff_tensors`; `"guide"` keeps the old `diff_tensors / 25`), after
`scripts/diagnose_fibernet_tensors.py` showed it reproduces the dataset's own
activation map far better (see docs/HEART_PHASE3_ATRIA_REPORT.md). Rerun on
Kaggle, 4/4 tests green, `run_la_surface.py` gate all PASS:

| Quantity | Reading A (guide, above) | Reading B (adopted) |
|---|---|---|
| Healthy r vs `activation_times` | 0.9582 | **0.9949** |
| Scar r vs `activation_times_scar` | 0.9715 | **0.9929** |
| Blocked nodes (all in scar) | 246 | **246** |

The prototype's r = 0.958 is reproduced only under reading A; the manuscript's
Section 4.6 value would change to 0.995 under B. The blocked-node count is
reading-independent.

## Two test restatements (and why)

**Flat sheet.** As first written (conservative solver vs FD, rel L2 <= 2%) the
test failed at rel L2 = 0.103 with 902 px activated-set mismatch. Diagnostics:

| Case | rel L2 vs FD | mismatch px |
|---|---|---|
| Homogeneous D | 1.3e-4 | 0 |
| Ischaemic, surface operator made non-conservative, `diag(D) @ K_iso` | 2.6e-4 | 0 |
| Ischaemic, conservative operator (the real solver) | 0.103 | 902 |

The FD reference integrates `D * Laplacian(V)`; the surface solver (like the
repo's own `aliev_panfilov_fem.py`) integrates `div(D grad V)`. With D falling
from 1 to 2.5e-4 over a 0.6-unit tanh interface, the dropped `grad D . grad V`
term makes them different PDEs. The solver reproduces FD to within one saved
frame whenever both solve the same PDE, so the test now gates the 2% bound on
the matched operator and gates block classification on the real conservative
solver; the 0.103 formulation gap is printed, not hidden. **Open question for
the paper:** the 2-D FD reference is non-conservative near the patch; results
that depend on interface-scale timing may shift under the conservative form.

**Sphere CV.** As first written (two thin bands at pi/3 and pi/2) CV was
1.35642 / 1.36397 / 1.36092, non-monotone. A least-squares fit of activation
time vs geodesic distance over theta in (pi/4, 2pi/3) gives 1.37643 / 1.38558 /
1.38758 / 1.38849 (sub 4-7), differences 0.0092 / 0.0020 / ~0.0005 after
correcting sub 7's smaller dt, i.e. order ~2. Halving dt at sub 5 moves CV by
+0.0003, well below the spatial differences. The band estimate's 0.3%-level
noise was the failure, not the solver; the test now uses the fit.

## Not done in Phase 1

- `results/la_surface/*` exist on Kaggle only (the draft session's
  `/kaggle/working`); not copied to this machine.
- Mesh-convergence of the FiberNet block itself (guide Phase 8.3) not run yet.
