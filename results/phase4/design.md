# Phase 4 design, fixed before any run (2026-12-16)

Guide order: 4.6 first, then 4.2 and 4.4. 4.6 waits for the user's permission to fetch patient data, so 4.4 and
4.1/4.2 run first. Every case and every twin is reported; none is dropped. No pass mark is added after the run.

## 4.4 Scar size and place (solver only, CPU)
Script: scripts/phase4_scar_variation.py (typed copy sha256[:12] = 7be06b2e61a9).
It runs scripts/atrium_slow_conduction.py unchanged except for the scar mask (b = 0.05 0.1 0.2 0.4 0.7 1.0).
Cases: the original scar (check case), and geodesic discs of 0.6, 1.0 and 1.4 times its equivalent radius at three
places: L1 = the original scar's centre; L2, L3 = the nodes farthest from the places already chosen and the pacing site.
Report per case: inactive scar nodes, residual contrast K_own for the true scar and each b, remote RMS difference
(% of healthy total, nodes >= 5 mm from the scar), electrogram amplitude and downslope scores.
Note: this script's K_own uses the squared residual; do not put it in one table with the neural-twin K_own.

## 4.1 Parameter-sweep baseline and 4.2 Ensemble baseline (96 Phase 2 twins, no training, GPU)
Script: scripts/phase4_baselines.py (typed copy sha256[:12] = a3309466bde5).
4.1: for each twin, the claimed scar conductivity is chosen from {0.00025, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0} as the one with
the lowest mean in-scar residual (the rule used for the patient atria). Report the choice, the residual contrast there
and the inactive scar nodes.
4.2: the 8 seeds form an ensemble for each backbone and b. Report the fraction of scar nodes on which all 8 agree
(all activate or none), the number activated by all 8, and the median and 90th-percentile spread (SD, % of healthy
total) of activation time on those nodes.
Check: inactive scar nodes per twin must match Phase 2.

## Not in this run
4.3 (ensemble Kalman calibration) and 4.5 (channel scar).

## 4.6 Ten patient atria (added 2026-12-16, before the run; solver only, CPU)
The user approved fetching the data on 2026-12-16.
Data: the first 30 cases of the 2018 LA challenge training set (scripts/fetch_la2018.py 30, the same 30 as before),
kept outside the notebook output. Pipeline unchanged: run_phase2_la_meshes.py 30, then run_phase3_atria.py 10.
Cases: the first 10 atria with a verified scar from that run (the rule used for the earlier ten).
Script: scripts/phase4_ten_atria.py. Per atrium: true scar (D* = 2.5e-4), b = 0.4 and healthy (b = 1.0, from the
pipeline run), same pacing site and tensors, span 150.
Primary number: RMS activation-time difference between b = 0.4 and the true scar over non-scar nodes at least 5 mm from
any scar node, as % of that atrium's healthy total activation time (the FiberNet definition). Also in ms (12.9 ms per
unit), and the b = 1.0 difference for reference.
Also report: inactive scar nodes (true, b = 0.4), and remote nodes activated in one field but not the other (they drop
out of the RMS). Every atrium is reported. No pass mark.
Compare with the 2026-11-04 run as a reproduction check: CV ratios 1.72 1.59 1.46 1.79 1.47 1.69 1.81 1.41 1.71 1.46,
blocked scar nodes 268-416.
