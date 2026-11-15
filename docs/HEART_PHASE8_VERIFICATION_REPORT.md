# Heart simulation, Phase 8: verification and cross-solver checks

Code: `scripts/run_phase8_verification.py` -> `results/verification/summary.json`.
Run on Kaggle (CPU) 2026-11-04.

## 1. FEM cross-check (independent implementations)

| Case | Independent implementation | rel. Frobenius diff of K | max rel. diff of lumped mass | activation rel L2 | blocked set |
|---|---|---|---|---|---|
| Flat ischemic-patch grid (`configs/ischemic_patch.yaml`) | scikit-fem 12.0.2, P1 + P0 conductivity | 1.1e-16 | 6.2e-16 | 0.0 | both `conduction_block` |
| FiberNet LA, healthy | per-triangle 2-D frame + 2x2 Jacobian (not the 3-D tangent-gradient formula) | 2.4e-16 | 4.0e-16 | 2.0e-16 | 0 / 0 |
| FiberNet LA, scar | same | 2.4e-16 | 4.0e-16 | 2.0e-16 | 246 / 246 |

scikit-fem's `MeshTri` is planar, so it can only check the flat case
directly. The curved anisotropic case uses a second, independently derived
assembly. Both agree with the repo operator to machine precision.

## 2. Mesh convergence (FiberNet remeshed with pyacvd)

| Mesh | nodes | mean edge (mm) | scar area (mm2) | total activation, healthy | total activation, scar | blocked nodes | blocked area (mm2) | dt |
|---|---|---|---|---|---|---|---|---|
| native | 8 843 | 1.09 | 266.5 | 16.857 | 17.486 | 246 | 204.3 | 0.004 |
| 0.6 mm | 27 938 | 0.62 | 266.4 | 16.856 | 17.459 | 777 | 227.7 | 0.0014 |
| 1.0 mm | 10 058 | 1.03 | 266.4 | 16.917 | 17.534 | 265 | 207.3 | 0.004 |
| 1.5 mm | 4 470 | 1.52 | 270.5 | 16.882 | 17.639 | 115 | 183.7 | 0.004 |

- Total activation time is resolution-independent: it varies by 0.36%
  across 0.6 to 1.5 mm.
- Block occurs at every resolution, but the blocked area grows with
  refinement: 184, 207 and 228 mm2, which is 69%, 78% and 85% of the
  scar. A finer mesh resolves a thinner partially activated rim at the scar
  edge. Blocked-node counts are therefore resolution-dependent and should be
  quoted with their mesh, or as area.
- The first run of this check was invalid. pyacvd cannot make more clusters
  than the input has points, so the "0.6 mm" and "1.0 mm" meshes both came
  back as the native 8 843-node mesh. The input is now subdivided twice
  before clustering, and an assertion guards the point count.

## 3. Provenance and integrity

- `register_manifest_artifacts` registered 52 manifest entries. Only 23 of
  them exist in the Kaggle session, because the repo's older stages
  (optical mapping, MICCAI checkpoints) are not present there.
- Every gate value is cast to `bool` before `json.dump`. Each run asserts a
  non-empty blocked set or patch before computing ratios.

## Not run

N-version check in openCARP: openCARP is not installed on Kaggle. The two
independent FEM implementations above are the cross-solver evidence.

**Gate 8 (as coded):** operator agreement (grid and FiberNet), equal blocked
sets, and the convergence report all pass. openCARP remains open.
