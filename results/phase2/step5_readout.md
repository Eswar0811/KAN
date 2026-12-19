# Phase 2, Step 5: neural twins for the slow family

96 fits (3 networks x 8 seeds x 4 fields), 20,000 steps. Mean [95% t-interval over seeds].
Trained in Kaggle run 383332386; re-scored from the saved checkpoints in run 383577550.

| Network | Field | K_own | Remote difference (%) | Lesion amplitude score | Downslope (median log ratio) | Flipped |
| --- | --- | --- | --- | --- | --- | --- |
| MLP | true scar (reference) | 4.157 [3.934, 4.380] | 0.458 [0.446, 0.471] | 0.370 [0.275, 0.464] | -0.531 [-0.687, -0.375] | - |
| MLP | b = 0.2 | 1.308 [1.199, 1.418] | 0.813 [0.773, 0.852] | 0.239 [0.231, 0.247] | 0.791 [0.746, 0.836] | 8 of 8 |
| MLP | b = 0.4 | 1.107 [1.075, 1.140] | 0.641 [0.625, 0.656] | 0.470 [0.459, 0.481] | 1.138 [1.091, 1.185] | 8 of 8 |
| MLP | b = 1.0 | 1.039 [0.986, 1.091] | 2.102 [2.055, 2.148] | 0.889 [0.879, 0.899] | 1.642 [1.586, 1.698] | 8 of 8 |
| ChebyKAN | true scar (reference) | 3.229 [2.746, 3.711] | 0.354 [0.345, 0.364] | 0.185 [0.062, 0.307] | -0.523 [-0.665, -0.381] | - |
| ChebyKAN | b = 0.2 | 1.083 [0.983, 1.183] | 0.713 [0.695, 0.731] | 0.199 [0.191, 0.207] | 0.763 [0.722, 0.804] | 8 of 8 |
| ChebyKAN | b = 0.4 | 0.944 [0.889, 0.999] | 0.509 [0.500, 0.518] | 0.449 [0.441, 0.458] | 1.069 [1.037, 1.100] | 8 of 8 |
| ChebyKAN | b = 1.0 | 0.973 [0.918, 1.028] | 2.069 [2.052, 2.087] | 0.913 [0.897, 0.929] | 1.612 [1.579, 1.644] | 8 of 8 |
| B-spline KAN | true scar (reference) | 4.933 [4.482, 5.384] | 0.364 [0.355, 0.373] | 0.215 [0.162, 0.268] | -0.538 [-0.645, -0.432] | - |
| B-spline KAN | b = 0.2 | 1.205 [1.185, 1.225] | 0.722 [0.710, 0.735] | 0.226 [0.221, 0.230] | 0.788 [0.754, 0.821] | 8 of 8 |
| B-spline KAN | b = 0.4 | 1.056 [1.024, 1.088] | 0.512 [0.502, 0.521] | 0.453 [0.443, 0.462] | 1.081 [1.053, 1.110] | 8 of 8 |
| B-spline KAN | b = 1.0 | 1.002 [0.976, 1.028] | 2.082 [2.068, 2.096] | 0.902 [0.895, 0.910] | 1.653 [1.613, 1.693] | 8 of 8 |

## The guide's five questions

| Question | Criterion in the guide | Outcome |
| --- | --- | --- |
| Does the diagnosis flip? | 8 of 8 for each b and network | **Met**, 9 of 9 cases |
| Does the residual check miss it? | Alternative K_own not above the reference interval | **Met**, all 9 intervals are entirely below |
| Do remote recordings miss it? | Intervals overlap for b = 0.2 and 0.4 | **Not met**, 0 of 6 overlap; the alternative is higher each time |
| Does lesion amplitude separate it? | Report either way | Mixed: overlaps at b = 0.2 (ChebyKAN, B-spline KAN) and b = 0.4 (MLP); MLP is lower at b = 0.2; higher elsewhere |
| Does the downslope separate it? | Report either way | Yes, in all 9 cases |

## What the failed criterion means for the text

- Do not write that remote recordings cannot tell the neural twins apart. Across seeds they can.
- The gap is small: 0.15 to 0.36 percentage points of the healthy total activation time (16.86 units),
  about 0.3 to 0.8 ms at 12.9 ms per unit. It is a difference between two RMS values over remote nodes.
- Whether a noisy recording with a limited number of probes can detect it is the Phase 3 question.
- pilot_decision.md planned the wording 'twin fitting error exceeds the slow-conduction remote signal'
  (solver signal 0.40% at b = 0.4). With 8 seeds that holds for MLP only (reference error 0.458%),
  not for ChebyKAN (0.354%) or B-spline KAN (0.364%).
