# B-spline diagnostic (Phase 2A, Task 6)

**Diagnosis only — no hyperparameters changed.** This investigates why the
pilot's B-spline runs show poor `rel_L2` and frequent `NaN` `ell_c`, using a
dedicated instrumented probe (`scripts/diagnose_bspline.py`,
`results/bspline_diagnostic/diagnostic_runs.json`) that trains B-spline and
Chebyshev side-by-side at matched `(G, seed)` points — same reference
instance, same collocation batches (the sampler is seeded independently of
basis, so seed-matched runs see *identical* training data), same step
budget, same everything except the basis. This is real, measured evidence,
not speculation about which of the five candidate causes is responsible.

## Candidate causes, evaluated

### 1. Implementation — ruled out

`bspline_basis` (`src/utils/kan_basis_functions.py`) was numerically
validated during Phase 2 before any training used it: partition-of-unity
holds to `<1e-4` error at every tested `(degree, G)` combination including
exact domain endpoints, non-negativity holds, and an interior basis
function's empirical support width matched the theoretical `(p+1)h`
prediction to within 0.1%. This is not re-litigated here; the diagnostic
below assumes a correct basis and looks at training/estimator behavior.

### 2. Numerical instability — ruled out

Across all 3 diagnostic B-spline runs, the maximum gradient norm observed
was 4.2–4.3, comfortably under the `grad_clip=5.0` ceiling — the clip
*never triggered* for B-spline. By contrast, Chebyshev's gradient norm hit
exactly `5.0` (the clip ceiling) at every tested point. No loss trajectory
went non-finite; no run was flagged as diverged. If anything, B-spline's
raw gradients are *smaller* than Chebyshev's at this budget, the opposite
of an instability signature.

### 3. Optimization / insufficient training — real, measured contributor

Per-layer active-gradient-fraction (fraction of a `GenericKANLayer`'s
coefficients receiving a nonzero gradient in a given step, logged every 25
steps):

| run | layer 0 (input) | layer 1 (hidden) | layer 2 (output) |
|---|---|---|---|
| bspline G=8, step 0 | 1.000 | 0.455 | 0.389 |
| bspline G=8, step ~475 | 1.000 | 0.530 | 0.730 |
| bspline G=20, step 0 | 0.826 | 0.221 | 0.197 |
| bspline G=20, step ~475 | 0.826 | 0.315 | 0.654 |
| chebyshev (any G, any step) | 1.000 | 1.000 | 1.000 |

Chebyshev's global support means *every* collocation point contributes to
*every* coefficient's gradient, every step — dense signal throughout
training, exactly as Theorem 2 predicts structurally. B-spline's local
support means a substantial fraction of deeper-layer coefficients see zero
gradient in any given step (as low as 19.7% active at G=20, layer 2, step
0), and this fraction is *worse at higher G* (support shrinks with `G`, so
fewer of the fixed `n_interior=512` batch points fall inside any one
coefficient's window) — consistent with, and a direct mechanistic
explanation for, Mechanism A's "training sharpening" story in
`docs/SCALING_LAW_THEORY.md` Section 6.1, though here it manifests as
*slower effective convergence* rather than the exponent-steepening effect
that section discusses.

Consistent with this: at matched `(G, seed)` points using *identical*
training batches, B-spline's final loss is consistently higher than
Chebyshev's (e.g. G=8, seed=0: bspline `0.0497` vs. chebyshev `0.0256`,
roughly 2x). Both bases' losses are still decreasing substantially in the
second half of training (e.g. bspline G=20 seed=0: `0.056` at step 250 →
`0.014` at step 499, a 4x drop) — training has **not plateaued** by step
500 for either basis, but B-spline is further from convergence at this
fixed budget, plausibly *because* of the gradient-sparsity above. This
supports "insufficient training for this basis's harder optimization
landscape," not "training is fundamentally broken."

### 4. Correlation estimator — real, measured contributor, and the more surprising finding

Directly comparing the raw decay curves for two B-spline runs at the exact
same `(G=8)` that received *very similar* training outcomes (seed=0: final
loss `0.0497`; seed=1: final loss `0.0678` — comparable, both well past
initial loss `~1.2`) is revealing:

- **seed=0** (`ell_c=3.46`): correlation starts at `0.644`, decays to a
  clear minimum of `0.009` around `d=6.1` (essentially uncorrelated), then
  rises again at large distance.
- **seed=1** (`ell_c=NaN`): correlation starts at `0.829` (higher baseline),
  decays to a minimum of only `0.307` around `d=7.2`, then rises again.
  The `C(0)/e` threshold for this curve is `0.829/e ≈ 0.305` — the curve's
  minimum (`0.307`) **narrowly misses crossing it** by a margin smaller than
  the run-to-run noise between two otherwise-comparable training outcomes.

This is a genuine estimator-sensitivity finding: a small, plausibly noise-
driven difference in how deep the correlation decay dips (`0.009` vs.
`0.307`) — not a qualitative difference in training outcome — is enough to
flip `threshold_crossing` from a clean finite answer to `NaN`. This is
exactly the kind of finite-sample threshold sensitivity Mechanism B
(`docs/SCALING_LAW_THEORY.md` Section 6.2) is about, though the specific
mechanism observed here (a near-miss on the threshold from curve-shape
noise) is distinct from that section's coarse-binning-bias argument and
should be treated as a related but separate estimator-sensitivity
observation.

**Unexplained, flagged for follow-up, not further investigated here:** both
curves (B-spline *and*, per the same diagnostic run, Chebyshev) rise again
at large distance after their minimum, rather than staying near zero. This
pattern appears in every decay curve collected in this diagnostic
regardless of basis, so it is not a B-spline-specific artifact, but its
cause (a real domain-boundary/periodicity effect in the gradient structure,
vs. an artifact of small point-pair counts in the largest-distance bins) is
not determined by this diagnostic and is out of Task 6's scope.

## Conclusion

The evidence supports a **combination of causes 3 and 4** (optimization
difficulty from local-support gradient sparsity, compounded by estimator
threshold sensitivity near a borderline decay minimum), not a single root
cause, and specifically **rules out** causes 1 (implementation) and 2
(instability). This means:

- B-spline's poor pilot-scale `rel_L2` and frequent `NaN` `ell_c` do not
  indicate a broken implementation or an unstable basis.
- They do indicate that the 500-Adam-step budget tuned for Chebyshev
  (`configs/reference/chebykan_reference.yaml`) is very plausibly
  insufficient for B-spline to reach a comparably converged state, for a
  mechanistically understood reason (gradient sparsity from local support).
- The `NaN` `ell_c` outcomes are partly a real "estimator can't resolve a
  correlation length within the sampled range" signal and partly a
  borderline-threshold artifact that a different estimator method (e.g.
  `fit_spline_decay`, not tested in this diagnostic) or more bins/points
  might resolve more robustly.

This diagnostic does **not** recommend a specific fix (out of scope per
Task 6's "diagnose only" constraint) but the evidence points toward: more
training steps for local-support bases, and/or a training-budget or
learning-rate schedule that accounts for their sparser per-step gradient
coverage, as the most likely levers — to be evaluated in Phase 2B, not
applied now.
