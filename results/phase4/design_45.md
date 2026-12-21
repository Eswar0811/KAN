# Phase 4.5 design: scar with a narrow conducting channel, fixed before any run (2026-12-19)

Guide: "Scar with a narrow conducting channel. Does the 5 mm remote difference still hide it?" (half a day, CPU).
Every case is reported; none is dropped; no pass mark is added after the run.

## Tissue
The FiberNet scar region is unchanged. In the true tissue the scar carries D* = 2.5e-4 x healthy everywhere except in a strip
(the channel), where conductivity is healthy (1.0). Channel = scar triangles whose centroid lies within w/2 of a straight line
through the scar centroid, measured in 3-D (the scar is nearly flat).
Orientations: "aligned" (line along the direction from the pacing site to the scar centroid, projected onto the scar's mean tangent
plane: the wave runs along the channel) and "across" (perpendicular to it, in the same plane: the wave meets the channel sideways).
Widths w = 2, 4, 6 mm. Six channel cases. The no-channel case (full block) is the existing slow-family run, used as reference.

## Alternative twins
Unchanged from the slow family: the whole scar region (channel included) reported at b x healthy, b = 0.05 0.1 0.2 0.4 0.7 1.0,
with the exact matching state. "Remote" = non-scar nodes >= 5 mm from any scar node (the FiberNet scar region, channel included),
RMS activation-time difference as a percentage of the HEALTHY total activation time (16.86).

## Reported per case and b
Channel triangles and share of scar area; inactive scar nodes in the true tissue (how much of the scar the wave still fails to reach);
true K_own; for each b: remote RMS (% healthy total and ms), K_own, electrogram amplitude and downslope scores.
Primary reading: the smallest remote difference over the family for each case, compared with the 1% timing error (2.17 ms);
and whether it is smaller or larger than for the no-channel scar (0.399% at b = 0.4 against the full block).

## Implementation
scripts/phase4_channel_scar.py runs scripts/atrium_slow_conduction.py with one source line changed: the true conductivity
becomes where(scar & ~channel, D*, 1.0). The state, residuals, remote set and electrogram code are the same. Kaggle, CPU.
