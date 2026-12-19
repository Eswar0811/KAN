# Phase 3 version 2: design, fixed before the run (2026-12-16)

**Status: EXPLORATORY.** Fixed before this run, but after Version 1's result was known. Version 1 is the primary result.

This is a follow-up chosen AFTER seeing version 1. Version 1 stays on record and is reported with it.

Why: in version 1 the designed probes missed b=0.3, which lay between two design values, and random probes near the
scar beat the designed set at 1% timing error.

Changes (nothing else: same noise levels, position errors, thresholds, rules, random seed and pass mark):
1. Design set = every b already simulated: 0.03 0.05 0.07 0.1 0.15 0.2 0.3 0.4 0.55 0.7.
2. New test set, never simulated before: 0.04 0.085 0.125 0.25 0.35 0.475 0.625.
3. One added rule, designed_near: the same greedy choice restricted to sites within 5 mm of the scar.

Primary result: the "designed" rule, as in version 1. The other rules are reported, not substituted for it.
Limit: all test values lie inside the design range 0.03-0.7, so this is an easier test than version 1 (whose b=0.03
was outside its design range). Any guarantee covers 0.03-0.7 only.
No further change to the test set, pass mark or noise levels after seeing these results.

Script: scripts/probe_budget_heldout_v2.py. The copy run on Kaggle omits blank and comment lines; sha256[:12] = fa64d87a16a3.
