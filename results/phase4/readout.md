# Phase 4 readout (2026-12-16)

Design: design.md (fixed before the runs). Numbers: scar_variation.json, baselines.json, ten_atria.json.

## 4.1 Parameter-sweep baseline
For each of the 96 Phase 2 twins the sweep picks the conductivity with the lowest in-scar residual.

| Network | Twin | Conductivity selected | Residual contrast there, mean (range) |
| --- | --- | --- | --- |
| MLP | true scar (reference) | 0.00025 (8 of 8) | 4.161 (3.766-4.582) |
| MLP | b = 0.2 | 0.2 (8 of 8) | 1.307 (1.171-1.528) |
| MLP | b = 0.4 | 0.4 (8 of 8) | 1.105 (1.047-1.145) |
| MLP | b = 1.0 | 0.7 (7 of 8), 1 (1 of 8) | 1.013 (0.929-1.116) |
| ChebyKAN | true scar (reference) | 0.00025 (8 of 8) | 3.231 (2.116-3.951) |
| ChebyKAN | b = 0.2 | 0.2 (8 of 8) | 1.081 (0.808-1.191) |
| ChebyKAN | b = 0.4 | 0.4 (8 of 8) | 0.942 (0.791-0.999) |
| ChebyKAN | b = 1.0 | 0.7 (8 of 8) | 0.927 (0.815-1.025) |
| B-spline KAN | true scar (reference) | 0.00025 (8 of 8) | 4.940 (4.291-5.807) |
| B-spline KAN | b = 0.2 | 0.2 (8 of 8) | 1.203 (1.163-1.229) |
| B-spline KAN | b = 0.4 | 0.4 (8 of 8) | 1.053 (1.005-1.113) |
| B-spline KAN | b = 1.0 | 0.7 (4 of 8), 1 (4 of 8) | 0.989 (0.939-1.041) |

- It returns the twin's own value for 72 of 72 reference, b = 0.2 and b = 0.4 twins, so it accepts the adjusted twins.
- For b = 1.0 it picks 0.7 for 19 of 24 and 1.0 for 5 of 24.
- Cite McShannon and Dietrich, arXiv 2606.25151 (abstract checked 2026-12-16). Their sweep recovers the parameter a
  PINN was trained with. Here that is the adjusted conductivity, so recovering it does not show it is wrong.

## 4.2 Ensemble baseline (8 seeds)

| Network | Twin | Scar nodes all 8 agree on (%) | Activated by all 8 | Median SD (%) | 90th percentile SD (%) |
| --- | --- | --- | --- | --- | --- |
| MLP | true scar (reference) | 98.4 | 68 of 314 | 0.544 | 1.464 |
| MLP | b = 0.2 | 100.0 | 314 of 314 | 0.297 | 0.377 |
| MLP | b = 0.4 | 100.0 | 314 of 314 | 0.220 | 0.321 |
| MLP | b = 1.0 | 100.0 | 314 of 314 | 0.205 | 0.258 |
| ChebyKAN | true scar (reference) | 96.8 | 66 of 314 | 0.591 | 1.350 |
| ChebyKAN | b = 0.2 | 100.0 | 314 of 314 | 0.169 | 0.257 |
| ChebyKAN | b = 0.4 | 100.0 | 314 of 314 | 0.140 | 0.181 |
| ChebyKAN | b = 1.0 | 100.0 | 314 of 314 | 0.133 | 0.175 |
| B-spline KAN | true scar (reference) | 97.1 | 67 of 314 | 0.621 | 1.475 |
| B-spline KAN | b = 0.2 | 100.0 | 314 of 314 | 0.148 | 0.200 |
| B-spline KAN | b = 0.4 | 100.0 | 314 of 314 | 0.118 | 0.173 |
| B-spline KAN | b = 1.0 | 100.0 | 314 of 314 | 0.104 | 0.130 |

- The ensembles of adjusted twins agree on every scar node, with a smaller activation-time spread than the reference.
- The reference spread covers only the 66 to 68 scar nodes that all 8 seeds activate. The other spreads cover all 314.
- Limit: these are seed ensembles trained on the same field. Their spread measures training variability, not
  uncertainty about the conductivity.

## 4.4 Scar size and place (solver only)

| Case | Radius (mm) | Scar nodes | Remote difference, b 0.05-0.4 (%) | b = 0.4 (%) | b = 1.0 (%) | Amplitude score, b = 0.4 | Downslope score, b = 0.4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 9.21 | 314 | 0.399-0.644 | 0.399 | 2.051 | 0.397 | 1.481 |
| L1_r0.6 | 4.71 | 93 | 0.114-0.257 | 0.114 | 0.611 | 0.175 | 0.761 |
| L1_r1.0 | 8.19 | 250 | 0.353-0.613 | 0.353 | 1.568 | 0.315 | 1.444 |
| L1_r1.4 | 11.67 | 475 | 0.589-0.974 | 0.589 | 3.001 | 0.609 | 1.956 |
| L2_r0.6 | 3.22 | 48 | 0.006-0.044 | 0.044 | 0.119 | 0.351 | 0.820 |
| L2_r1.0 | 5.72 | 124 | 0.030-0.041 | 0.037 | 0.217 | 0.437 | 0.990 |
| L2_r1.4 | 8.18 | 237 | 0.033-0.059 | 0.033 | 0.225 | 0.582 | 1.428 |
| L3_r0.6 | 3.7 | 52 | 0.000-0.001 | 0.001 | 0.001 | 0.300 | 0.032 |
| L3_r1.0 | 5.67 | 110 | 0.001-0.002 | 0.002 | 0.002 | 0.377 | 0.089 |
| L3_r1.4 | 7.35 | 180 | 0.002-0.005 | 0.005 | 0.007 | 0.461 | 0.801 |

- Every alternative twin in all 10 cases has 0 inactive scar nodes.
- The original case reproduces the earlier remote differences (b = 0.1, 0.4, 1.0: 0.627, 0.399, 2.051 %).
- L2 and L3 were chosen as far as possible from the other sites and the pacing node. Read them as end regions, not
  typical places. Their discs have less area than the same geodesic radius gives at L1.

## 4.6 Ten patient atria (solver only, b = 0.4)
Real patient shapes (2018 LA challenge), with the FiberNet fibres and scar transferred onto them. Not patient scars.

| Atrium | Inactive scar nodes, true scar | b = 0.4 | Remote difference b = 0.4 (%) | (ms) | b = 1.0 (%) | (ms) | All 5 openings cut |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 06SR5RBR | 352 | 0 | 0.793 | 2.08 | 1.753 | 4.59 | yes |
| 0RZDK210 | 404 | 0 | 2.776 | 8.28 | 5.061 | 15.09 | yes |
| 1D7CUD19 | 400 | 0 | 0.847 | 3.03 | 2.420 | 8.66 | no |
| 1GU15S0G | 288 | 0 | 0.362 | 1.06 | 2.399 | 7.05 | no |
| 1MHBF3G6 | 268 | 0 | 0.954 | 2.53 | 3.170 | 8.40 | yes |
| 23X6SY44 | 311 | 0 | 0.421 | 1.24 | 2.211 | 6.49 | no |
| 2XL5HSFS | 340 | 0 | 0.407 | 1.22 | 1.349 | 4.04 | no |
| 38CWS742 | 322 | 0 | 0.652 | 1.63 | 2.595 | 6.50 | no |
| 3C2QTUNI | 286 | 0 | 0.880 | 2.12 | 2.508 | 6.05 | no |
| 3DA0T2V6 | 416 | 0 | 0.264 | 1.15 | 1.042 | 4.52 | yes |

- b = 0.4: median 0.72 % (range 0.26-2.78), median 1.9 ms (range 1.1-8.3).
- 8 of 10 are above the FiberNet atrium's 0.399 %, so that atrium is at the low end. 0RZDK210 is far above the rest.
- All ten flip: 268-416 scar nodes are inactive with the true scar and none at b = 0.4. No remote node is active in only one field.
- 4 of the 10 have all five openings cut (a known limit of the clipping step).
- Reproduction: the ten CV ratios, the blocked-node range and the 27 retained / 3 excluded match the 2026-11-04 run.
- The scans were deleted inside the run and are not in the notebook output.

## Checks
- Inactive scar nodes match Phase 2 for all 96 twins.
- The residual contrast at each twin's reported conductivity is within 0.011 of Phase 2.

## Run record
- Two earlier baseline runs stopped at "checkpoints found 0": the attached notebook output was Version 2, which had
  deleted the checkpoints. The completed run reads them from a private dataset made from Version 1. The script did not
  change (sha256 check passed).

## "Done when" status
- At least two detection baselines: done (4.1, 4.2).
- b = 0.4 remote difference across ten atria (4.6): done.
- Not run: 4.3 (ensemble Kalman), 4.5 (channel scar).
