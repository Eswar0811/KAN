# Corrected claim wording (Fixes 1, 8, 9)

Drop-in text for the manuscript. Every number is copied from `results/paper_numbers.json` (sections named in brackets).
Generated 2026-12-19 from the raw files; regenerate rather than retype if a number changes. The editable manuscript source has not
been found yet, so nothing here has been placed in the paper.

## Methods: probe placement (Fix 1)
> Probe sites were chosen on one set of alternative twins and tested on another, fixed before the test was run. A second placement,
> designed after the first result was known, is reported as exploratory.

## Results: probe budget (Fix 1)  [probe_budget_1pct_heldout, probe_budget_1pct_exploratory]
> With 15 activation-time probes chosen on the design set, the power to reject a held-out slow-conduction twin was 0.167 at 1% timing error
> (2.2 ms). More than 300 probes were needed for 95% power at a 5% false-alarm rate (power 0.742 with 300; the missed twin was b = 0.3).
> An exploratory placement designed after this result needed 29 probes; all of its held-out twins lay inside the design range.

With 2 mm or 5 mm probe position error no rule reached 95% power with up to 300 probes at any timing error tested (both versions).

## Results: remote recordings and the neural twins (Fix 8)  [remote_separation_neural_twins]
> For every network, slow-conduction twins had a larger remote activation-time error than reference twins (b = 0.2 and 0.4; the 95% intervals
> did not overlap in any of 6 comparisons, and the alternative was higher in all 8 seeds each time). The difference was small,
> 0.15 to 0.36 percentage points (0.32 to 0.78 ms), below the 1% timing error assumed in the probe study.

## Results: fitting error against the signal (Fix 9)  [fitting_error_vs_signal]
> For the MLP twin, fitting error alone (0.458% of total activation time) exceeded the remote signal of slow conduction (0.40%).
> For both KAN twins it was smaller (0.354% and 0.364%).

## Gap 3, reworded (Fix 8)
> Remote recordings separate a slow-conduction twin from the true tissue only on average. At realistic timing error, many recordings are needed,
> and a recording over the lesion is more informative.

## Abstract and conclusion (Fixes 1 and 8)
- Remove "remote recordings miss it". Use: "remote recordings separate them only with many probes at low timing error".
- Probe number: "more than 300" (Version 1). Do not print 15 or 29 as the planned result.
- "Many probes" is now the finding: remote activation times alone cannot confirm a block at realistic timing error, so a lesion recording is needed.
- Lesion probes (Version 1, no position error): amplitude needs 1 probe at all three noise levels; downslope alone fails at noise 0.1 and 0.2.

## Timing-error sentence (Fix 3) - written without an invented value; Cantwell 2015 still unread
> One model time unit corresponds to 12.9 ms, so timing errors of 1% and 4% of total activation correspond to about 2.2 and 8.7 ms.
> One model time unit corresponds to 12.9 ms, so timing errors of 1% and 4% of the healthy total activation time are about 2.2 ms and 8.7 ms. We chose these to span the 1 ms sampling resolution of standard clinical annotation (Gaeta et al., 2021) up to several times that resolution; we did not take them from a measured clinical error.

(Details and what not to write: docs/TIMING_ERROR_CITATION.md.)

## Do not write
- "15 probes" or "29 probes" as the planned or headline result.
- "remote recordings cannot see / miss the slow twin" (0 of 6 intervals overlap).
- "twin fitting error exceeds the signal" without naming the MLP.
