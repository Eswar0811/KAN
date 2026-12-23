# Fix 9, third attempt: P2 crashed (no result file)

Kaggle run 386792559 (962 s). Kaggle reports "Successfully ran", but the job queue only catches errors:
the Fix 9 script itself crashed on map P2, so `fix9_clinical_maps.json` was NOT written.

- P1_with_erp_lat_bi: ran (28 s). Its partial numbers appear in `fix9.log` only.
- P2: "dropped 13 degenerate triangles" left some nodes untouched by any triangle. Their lumped mass is 0, so the
  step bound became nan ("invalid value encountered in divide"), my skip guard (`< 3e-4`) does not catch nan,
  and the solver stopped with "solution blew up".
- Fix (in `kaggle/kaggle_fix9_rerun.ipynb`): also drop nodes not used by any triangle, test the guard with
  `not (bound >= 3e-4)` so nan is caught, and let one failing map be recorded and skipped without aborting the rest.
