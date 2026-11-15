# Phase 1 Completion Report — Formal Theory of the Scaling Law

Freezes `docs/SCALING_LAW_THEORY.md` as the Phase 1 deliverable. This
report inventories what is and is not done, and lists exactly what Phase 2
needs to run. No Phase 2 work has been started; no Phase 0 artifact was
modified while producing this report.

---

## Completed

**Propositions / Theorems (Proven or Derived, per `SCALING_LAW_THEORY.md`
Section 8's audit):**

- Theorem 1 (Compact-Support Scaling): `ell_c(G) = O(L/G)` — Proven,
  unconditional given A1-A4. `ell_c(G) = Theta(L/G)` with prefactor
  `(p+1)` — Derived, under the additional regularity Assumption A6.
- Theorem 2 (Support-Controllability): a basis admits a
  locality-controlled scaling exponent if and only if its support width is
  a controllable, decreasing function of `G` — Proven, structural,
  independent of cardiac electrophysiology. Corollary: `ChebyKANLayer`
  (`src/models/chebykan_layer.py`) has `G`-independent full support at
  every tested degree, grounded directly in its
  `df/dc_{i,o,d} = T_d(tanh(x_i))` gradient — Proven.

**Derivations (mechanisms, explicitly labeled Hypothesis, not Proven):**

- Mechanism A (training sharpening): candidate source of a super-`Theta(1/G)`
  correction, with a falsifiable prediction (optimization-quality
  dependence of the effective exponent).
- Mechanism B (estimator bandwidth): direction **derived** (not assumed)
  from `bin_by_distance`'s own documented Jensen-inequality bias — shown
  to bias the fitted exponent toward *flatter*, not steeper, contrary to a
  naive "bandwidth inflates the exponent" assumption.
- Mechanism C (output-field nonlinearity): shown to be **not separable**
  from Mechanism A under this repository's current, parameter-only `ell_c`
  definition; a distinct diagnostic (`ell_c^field`) is specified as the
  prerequisite for separating them.

**Assumptions.** Seven named assumptions (A1-A7: compact support, uniform
knot spacing, fixed degree, threshold-crossing estimator, 1D reduction,
intra-support decay regularity, global-basis definition), each stating
where its associated result would fail if violated.

**Predictions.** Five falsifiable predictions (Section 7 of the theory
document), each with a stated falsification condition and the Phase 2
experiment that would test it.

**Consistency check.** Every code path cited in the theory document
(`correlation_length.py`, `correlation_utils.py`, `chebykan_layer.py`,
`chebykan.py`, `bspline_kan.py`, `run_grid_sweep.py`, and the
`results/grid_sweep/` artifacts) was confirmed to exist in the repository.

---

## Not completed (explicitly out of Phase 1's scope)

- **No experiments were run.** Phase 1 is derivation only; this was a hard
  constraint on this work, not an oversight.
- **No exponent has been measured.** The only numbers touching this
  question in the repository are two `ChebyKAN` data points
  (`degree=12` mean over 3 seeds, one `degree=48` seed), from an
  interrupted 4-of-21-run sweep. Their implied two-point slope
  (~0.61) is recorded in the theory document's audit table as an
  explicitly non-evidentiary aside — it does not validate, and is not
  used to validate, any Theorem or Hypothesis.
- **No mechanism (A, B, or C) has been validated or refuted.** All three
  remain Hypotheses with untested Predictions.
- **The local-basis (B-spline) model does not exist.**
  `src/models/bspline_kan.py` remains an unimplemented stub; Theorem 1's
  positive case has no trained instantiation in this repository.

---

## Ready for Phase 2 — experiments required

In dependency order:

1. **Implement `src/models/bspline_kan.py`** (currently a stub). This is
   the prerequisite for every subsequent item that concerns the
   local-basis (Theorem 1 positive) case.
2. **Complete the `ChebyKAN` degree sweep**: the remaining 17 of 21 runs
   (`degree in {3,5,8,20,32}` all seeds, `degree=48` seeds 1-2) per
   `scripts/run_grid_sweep.py`'s own target list. Needed to even inspect
   Theorem 2's negative-case decay-curve *shape*, not just a two-point
   slope.
3. **Run the equivalent degree/grid sweep for the (once-implemented)
   B-spline model.** This is the actual test of Theorem 1's Derived
   prefactor claim and Mechanism A's predicted three-regime shape.
4. **Re-run at >= 2 training budgets** (the current sweep uses a 500-step
   Adam-only budget the sweep's own report flags as "directional... not
   converged, paper-final numbers"), to test Mechanism A's prediction that
   optimization quality shifts the effective exponent.
5. **Refit the completed sweep(s) at multiple `n_bins` values**
   (`{15, 20, 50, 100, 200}`), to test Mechanism B's derived direction.
6. **Implement a field-based correlation-length diagnostic (`ell_c^field`)**
   and run it alongside the existing parameter-gradient `ell_c^param` on
   the same sweep, to test whether Mechanism C is separable from A.
7. **Extract `p_eff(G)`** from existing `gradient_matrix` output across
   the sweep, to directly test Mechanism A's participation-count
   prediction.
8. **Fit `alpha` for both model classes** with the Section 6 mechanisms as
   explicit covariates (not post hoc narrative), only after items 1-7 are
   in hand.

---

## Phase 1 Status

**Completed: theory and derivation, 100% of what was in scope for this
phase.** (This is not "100% of the eventual paper" — it is 100% of the
derivation, assumption-statement, and prediction-generation work Phase 1
was scoped to produce. No experimental component was in scope.)

**Remaining work:** all 8 items in "Ready for Phase 2" above — entirely
experimental, none started.

**Scientific risks:**

- Theorem 1's Derived (not Proven) exact prefactor rests on Assumption A6,
  which is untested; if intra-support decay is not regular in practice,
  the measured prefactor could differ from `(p+1)` even where the
  `Theta(1/G)` order still holds.
- Mechanisms A and C being unseparable under the current `ell_c`
  definition means Phase 2's variance decomposition, without building
  `ell_c^field` first, will not be able to attribute a super-linear
  exponent uniquely to either mechanism.
- Mechanism B's derived direction (suppressing, not inflating, the
  exponent) means that if Phase 2 measures a super-`Theta(1/G)` exponent
  *and* finds it insensitive to `n_bins`, the two remaining candidates
  (A and C, currently conflated) would need to account for the entire
  effect — a two-mechanism-conflated-into-one attribution problem that
  should be flagged early in Phase 2 planning, not discovered late.
- The B-spline model's absence is a schedule risk: every experiment in
  the "Ready for Phase 2" list that concerns Theorem 1's positive case is
  blocked on item 1.

**Recommended next phase:** Phase 2, starting with items 1-2 of the
"Ready for Phase 2" list (implement the B-spline model; complete the
`ChebyKAN` sweep), since every other item depends on at least one of
those two.
