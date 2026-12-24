# Fix 9, second attempt (pyvista reader): hit the 12 h limit

Kaggle run 386383620 (GPU T4 x2) was cancelled after 43,212 s ("timeout exceeded", exit 137).

- Reading worked: all 7 maps were found; P1 and P2 printed their arrays correctly.
- P1_with_erp_lat_bi: finished in 27 s (12,414 nodes, step 0.00119). Remote-difference values are in `fix9.log`.
- P2_with_erp_lat_bi: the log prints "dt lowered to 0.00000 for stability". The explicit step bound
  (Gershgorin) collapsed to ~0, so the run needed a practically endless number of steps. Cause: degenerate
  (zero-area or sliver) triangles in the P2 surface mesh.
- Fix in `kaggle/kaggle_fix9_rerun.ipynb` (third attempt): drop triangles with area < 0.1% of the median,
  print the step bound, and skip any map whose step bound is below 3e-4 instead of hanging.
