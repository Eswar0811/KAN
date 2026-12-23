# Fix 9 (clinical electroanatomical maps): final run

Kaggle run 386860841 (GPU T4 x2, 1,165 s). All 7 maps (Zenodo 10726677, CC BY 4.0; not redistributed here) were read with pyvista
and simulated. Earlier attempts are in `fix9_attempt2_timeout/`, `fix9_attempt3_crash/`, `fix9_attempt4_skipped/`.

Mesh cleaning: triangles removed so that the explicit step bound is usable (P1 needed none; P2-P7 needed area < 0.1 x median or
smallest angle < 10 deg). Removed surface area: 0.05-0.12 % per map (see `clean` in the JSON).

Remote difference (ms) between the blocked scar and a slow-conduction scar of factor b = 0.4: P1 3.92, P2 0.19, P3 0.45, P4 0.05, P5 0.62.
Local scatter of the exported activation times (median, a lower bound): 3.47, 2.06, 1.78, 1.68, 1.24 ms.
P6 and P7: remote_ms is NaN (cause not yet determined; likely nodes never activated when the scar blocks).
Caveats: isotropic conductivity (no fibre array in these files), scar = largest bipolar < 0.1 mV patch, only one threshold used.
