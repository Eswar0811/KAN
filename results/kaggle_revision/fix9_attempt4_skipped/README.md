# Fix 9, fourth attempt: finished, but only 1 of 7 maps was usable

Kaggle run 386827106 (222 s). `fix9_clinical_maps.json` was written.

- P1_with_erp_lat_bi: simulated (step bound 0.00119). Remote differences (ms) for b = 0.05, 0.1, 0.2, 0.4, 0.7, 1.0:
  0.29, 1.40, 2.64, 3.92, 5.14, 6.03. Scar (bipolar < 0.1 mV): 4,613 mm2, 3,543 blocked nodes, healthy total 270 ms.
- P2-P7: skipped ("step bound too small"). Removing zero-area triangles and unused nodes was not enough:
  the explicit step bound is still ~0 because clusters of very thin / tiny triangles remain.
- Next attempt (`kaggle/kaggle_fix9_rerun.ipynb`): `_clean_mesh` removes triangles by area and smallest angle with
  escalating thresholds until the step bound is usable, and records how much was removed for every map.
