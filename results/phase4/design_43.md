# Phase 4.3 design: ensemble Kalman baseline, fixed before any run (2026-12-19)

Guide: "Calibrate one scar conductivity value from remote activation times with an ensemble Kalman method, as in
Mamajiwala 2026. Report the uncertainty range and whether it includes both block and slow conduction."
(Mamajiwala 2026 has not been read in this work; this is a generic ensemble smoother with multiple data assimilation, ES-MDA, and
must not be described as a reproduction of that paper's method.)

Script: scripts/phase4_enkf.py. Runs on Kaggle, CPU only. Every condition is reported; none is dropped; no pass mark is added.

## Forward model
Activation times of the FiberNet left atrium (tensor B, same solver and pacing as scripts/atrium_slow_conduction.py,
run to T = 40) as a function of the scar conductivity b (x healthy). The solver is run on a grid of 17 values of b
(0.00025 to 1.0) and **linearly interpolated in log10 b** between them (an emulator, so the ensemble can be large).
Emulator check on 6 held-out b (0.005, 0.025, 0.12, 0.25, 0.35, 0.6): RMS error over remote nodes in % of the healthy total
(16.86 units), compared with the noise levels below.

## Unknown and prior
theta = log10 b, uniform prior on [log10 2.5e-4, 0]. Block (b = 2.5e-4) lies at the lower end, healthy at the upper end.

## Data
Remote activation times at M probe nodes (nodes >= 5 mm from any scar node), true field + independent Gaussian noise with SD
= 1%, 2% or 4% of the healthy total (2.17, 4.3, 8.7 ms). M = 15, 100 and all remote nodes. Placement: random among
remote nodes, or random among remote nodes within 15 mm of the scar.
Truths (none used in the emulator grid, so no inverse crime): the true block scar, and slow conduction at b = 0.12, 0.25, 0.35.

## Method
ES-MDA, 8 assimilation steps (alpha = 8 each), ensemble of 1000, bounded to the prior range after each update.
100 repeats per condition (new noise and new probe sites each time).

## Reported per condition
Median posterior mean b; median 95% interval (2.5 and 97.5 percent of the ensemble) and its width in log10 b;
fraction of repeats whose 95% interval contains: the truth; the block value (2.5e-4); b = 0.4; b = 1.0 (healthy).
Primary reading: for data from the true block scar, how often the interval excludes slow conduction, and for data from
slow conduction, how often it excludes block.

## Amendment 2026-12-19, before any Kaggle run
Conditions that use every remote node (about 8,000 probes) run 20 repeats instead of 100 because each repeat costs seconds of dense algebra; all other conditions run 100. The number of repeats is stored per condition.
