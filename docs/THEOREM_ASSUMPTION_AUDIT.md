# Theorem Assumption Audit (Phase 2B, Task 1)

Checks every completed pilot experiment (AP, FK, E3 — 216 runs total)
against the assumptions A1–A7 named in `docs/SCALING_LAW_THEORY.md`
Section 2. Where an assumption is a structural property of the code, it is
verified by inspection/test; where it is an empirical claim about how the
trained models actually behaved, it is checked against the pilot data. One
assumption is found to be **empirically violated in a way that materially
changes the Phase 2A headline conclusion** (Section 5 below) — this is
reported plainly, not softened.

---

## A1 (Compact support)

**Status: Verified, structurally.** `bspline_basis` (`src/utils/
kan_basis_functions.py`) was validated in Phase 2 before any training used
it: partition-of-unity holds to `<1e-4` at every tested `(degree, G)`, and
an interior basis function's support width matched `(p+1)h` to within
0.1%. Not re-derived here; this audit accepts it as established.

## A2 (Uniform knot spacing)

**Status: Verified, structurally.** `bspline_knot_vector` builds the
interior knot sequence via `torch.linspace(-1, 1, n_intervals+1)` —
uniform by construction, for every `G` tested. No empirical check needed;
this is guaranteed by the code, not an assumption that could silently fail.

## A3 (Fixed spline degree)

**Status: Verified, structurally.** `BSPLINE_DEGREE = 3`
(`src/models/generic_kan_layer.py`) is a module-level constant, not a
function of `G`, in every run of every experiment.

## A4 (Threshold-crossing estimator)

**Status: Verified as used; fragility confirmed empirically.** Every
experiment called `compute_correlation_length(..., method="threshold")`
uniformly. The assumption that this estimator behaves as a clean,
reliable readout of a hard cutoff is **not fully supported**: the
B-spline diagnostic (`docs/BSPLINE_DIAGNOSTIC.md`) found two
similarly-trained seeds (final loss `0.050` vs. `0.068`) producing finite
vs. `NaN` `ell_c` because one decay curve's minimum (`0.009`) crossed the
`C(0)/e` threshold and the other's (`0.307`) narrowly missed it
(threshold `~0.305`). This is a real, measured source of estimator
fragility near the decision boundary, consistent across the pilot's
27/72 (AP), 8/72 (FK), and 11/72 (E3) "excluded" runs.

## A5 (1D reduction)

**Status: Acknowledged limitation, not tested here.** The theory's `L`,
`G`, `h` are 1D quantities; the actual domain is 2D (`Lx=Ly=19.05`,
isotropic in this reference instance) and `ell_c` is measured via genuine
2D Euclidean distance. Since the domain is square and `G` is applied
identically per coordinate, the *order* of the scaling argument should
carry over, but this audit does not attempt to verify the exact 2D
prefactor — consistent with the theory document's own scope statement.

## A6 (Regularity of intra-support decay) — **empirically violated**

**Status: Violated.** This assumption (required only for the *exact*
Derived prefactor, not the Proven order) states the correlation profile
should decay smoothly without anomalous structure. The B-spline
diagnostic's raw decay curves show the opposite: **both** B-spline and
Chebyshev decay curves dip to a minimum and then **rise again** at large
distance (e.g. B-spline seed=0: `0.644 -> 0.009` (at `d=6.1`) `-> 0.631`
(at `d=25.2`)). This non-monotonic "rise again" structure is exactly the
"anomalous structure" A6 excludes. Its cause (domain-boundary effects vs.
small-sample noise in the largest-distance bins) is not determined here;
what is established is that A6 does not hold as stated for the trained
models actually produced by this pilot.

## A7 (Global-basis definition)

**Status: Verified, structurally** (`src/models/chebykan_layer.py`:
`T_d(tanh(x))` nonzero a.e., independent of `G` — Phase 1's Theorem 2
corollary). Chebyshev's *measured* behavior (positive, well-fit scaling in
2 of 3 experiments, Section 3 of `docs/PHASE2A_PILOT_REPORT.md`) does not
contradict this structural fact — Theorem 2's proof is about the *absence
of a hard-cutoff mechanism*, not a prediction that no other (soft) decay
mechanism can exist. It does mean the *informal* "global implies flat"
reading of A7's consequence is not empirically supported.

## Implicit assumption, not separately lettered in the theory doc: asymptotic support regime

Theorem 1's proof implicitly requires `G` large enough that
`(p+1)h` (support width) is meaningfully smaller than the domain — the
disjoint-support argument doesn't have clean meaning once a basis
function's support equals or exceeds the domain itself. **This audit
finds this implicit assumption is violated for a large fraction of the
pilot's tested `G` range**, and that this violation, not just B-spline's
optimization difficulty, materially drives the Phase 2A headline
exponent. See Task 2 (`docs/PHASE2B` companion section below,
`results/theorem_assumption_audit/`) for the quantitative test.

---

## Summary table

| Assumption | Status | Evidence |
|---|---|---|
| A1 compact support | Verified (structural) | Phase 2 numerical validation |
| A2 uniform knot spacing | Verified (structural) | Code inspection, `torch.linspace` |
| A3 fixed degree | Verified (structural) | Code inspection, module constant |
| A4 threshold-crossing estimator | Used as specified; fragile in practice | `docs/BSPLINE_DIAGNOSTIC.md` borderline-threshold case |
| A5 1D reduction | Acknowledged limitation | Not tested (order-only claim, per theory doc's own scope) |
| A6 regular intra-support decay | **Violated** | Non-monotonic "rise again" decay curves, both bases |
| A7 global-basis definition | Verified (structural); informal corollary not supported | Chebyshev's positive, well-fit exponent |
| (implicit) asymptotic support regime | **Violated for a large fraction of tested `G`** | Section below, quantitative refit |
