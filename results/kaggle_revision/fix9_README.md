# Fix 9 (clinical electroanatomical maps): final run

Kaggle run 387066685 (GPU T4 x2, 1,022 s). All 7 maps (Zenodo 10726677, CC BY 4.0; not redistributed here) were read with pyvista
and simulated, with diagnostics. (The `REV_MAPS` filter set in the last cell did not reach the script, so all 7 maps ran; this
is harmless and it reproduces P1-P5 exactly from the previous run, `fix9_attempt5_nan/`.)
Earlier attempts: `fix9_attempt2_timeout/`, `fix9_attempt3_crash/`, `fix9_attempt4_skipped/`, `fix9_attempt5_nan/`.

Mesh cleaning: P1 needed none; P2-P7 needed triangles with area < 0.1 x median or smallest angle < 10 deg removed
(0.05-0.12 % of surface area, see `clean` in the JSON) so that the explicit step bound is usable.

Why P6 and P7 gave NaN before: the earliest-activation site (the pacing site) lies inside the low-voltage scar
(P6: 54 of 54 stimulated nodes inside the scar; P7: 45 of 54). With the scar blocked, the wave never leaves it, so no remote
node activates in the blocked run. The script now detects this (`diag.blocked_active_in_q == 0`) and paces from the earliest
activating node at least 5 mm from the scar (`pace_fallback`: P6 9.4 mm, P7 26.8 mm from the scar). P6 and P7 are therefore
NOT paced from the same site as P1-P5; say so in the paper.

Remote difference (ms) at b = 0.4 against the local scatter of the exported times (median, a lower bound):
P1 3.92 / 3.47, P2 0.19 / 2.06, P3 0.45 / 1.78, P4 0.05 / 1.68, P5 0.62 / 1.24, P6 0.80 / 2.35, P7 1.36 / 2.04.
Caveats: isotropic conductivity (no fibre array in these files), scar = largest bipolar < 0.1 mV patch, one threshold only.
