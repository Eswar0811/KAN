# Phase 3 design, fixed before the run (2026-12-16)

Script: scripts/probe_budget_heldout.py, sha256[:12] = 70cb1c840aa0 (trailing newline stripped).
No change to these choices after seeing results.
Additions beyond the guide: a probe set with 5 mm minimum spacing, and amplitude-only and downslope-only lesion rows.

Phase 3: probe budget with a held-out test. Design fixed before the first run (2026-12-16).

Design alternatives  b = 0.05 0.1 0.2 0.4 0.7   (used to CHOOSE probes)
Test alternatives    b = 0.03 0.07 0.15 0.3 0.55 (used only to SCORE them; worst case is reported)
Power 95% at 5% false alarm. Normalisation: healthy total activation time (b = 1.0).

Activation-time probes (non-scar nodes)
  timing error sigma = 0.5, 1, 2, 4% of the healthy total; position error sd = 0, 2, 5 mm (3-D Gaussian per
  coordinate, snapped to the nearest usable node, independent per probe).
  Statistic: sum (measured - E[twin])^2 / (sigma^2 + Var[twin]); E and Var over the position jitter of the twin
  under test. Threshold: 95th percentile of 10,000 simulated recordings of that twin (null). Also reported: the
  false-alarm rate of the plain chi-square test that ignores position error.
  Site rules: designed (greedy max-min over the design set), designed with probes >= 5 mm apart (an addition to
  the guide), random within 5 mm of the scar, random anywhere (500 draws, median and 10th-90th percentile).
  Random rules use the noncentral chi-square formula: exact at 0 mm, a normal approximation at 2 and 5 mm.

Lesion (electrogram) probes: 60 sites over the blocked scar, 1 mm off the surface, window t in [2.5, 30].
  White noise on every sample, sd = sigma x median probe RMS of the true-tissue electrograms, sigma = 0.05 0.1 0.2.
  Features: log peak-to-peak amplitude, log steepest downslope; standardised against noisy recordings of the twin
  under test; threshold calibrated by Monte Carlo. Probes chosen on the design set only.

Usage: python scripts/probe_budget_heldout.py      (CPU, a few minutes)
Writes results/probe_budget_heldout/{results.json, report.md}

The copy typed to Kaggle omits blank and comment lines; sha256[:12] of that copy = e2a4a1ecf554.
