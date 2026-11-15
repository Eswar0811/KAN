# Locality-Controlled Scaling of the Gradient-Correlation Length

**Phase 1 (Formal Theory) — frozen.** This document is a predictive
theoretical framework, not a report of a measured result. It derives what
Phase 2/E3 should observe if the stated assumptions hold; it does not
explain or fit any exponent already in hand, because no such measurement
currently exists in this repository (Section 9). Every claim below is
tagged with one of six status labels (Section 8's audit uses the same six
labels applied sentence-by-sentence):

| Tag | Meaning |
|---|---|
| **Proven** | Follows from the stated assumptions by a complete, checkable argument in this document. |
| **Derived** | Follows from the stated assumptions plus one additional, explicitly named regularity assumption. |
| **Hypothesis** | A candidate mechanism, plausible but not derived from first principles; stated as a claim to be tested. |
| **Prediction** | A specific, measurable consequence of a Hypothesis or Theorem, to be checked against future data. |
| **Future experiment** | Work that must happen in Phase 2 before a Prediction can be evaluated. |
| **Unsupported** | A statement with no derivation and no repository evidence; flagged so it can be removed or downgraded. |

No sentence in this document asserts or implies that an exponent has been
experimentally measured. Where a specific number (e.g. an illustrative
two-point slope) appears, it is explicitly marked as an aside computed
from an incomplete run, never as a result.

---

## 0. Epistemic structure: theory to prediction, not observation to explanation

This document replaces an earlier draft that read
`theory -> observed exponent -> explanation`. That structure is not
available here, because the observation does not exist in this repository
(Section 9). The structure used throughout is:

```mermaid
flowchart LR
    A["Theorem 1 + Theorem 2<br/>(compact-support scaling,<br/>support-controllability)"] --> B["Falsifiable predictions<br/>(Section 6)"]
    B --> C["Phase 2 experiments<br/>(not yet run)"]
    C --> D["Measured exponent(s)<br/>(does not exist yet)"]
    D --> E["Confirm, reject, or<br/>refine Section 6 mechanisms"]
```

Nothing in this document depends on `D` already existing.

---

## 1. Notation

One symbol per quantity, used consistently throughout.

| Symbol | Meaning |
|---|---|
| `L` | Domain length (1D reduction; the codebase's domain is 2D, `Lx`, `Ly` — see Assumption A5) |
| `G` | Resolution/grid parameter: number of local-basis knots, or global-basis polynomial degree |
| `h` | Knot spacing, `h = L/G`, for a local (knot-based) basis only |
| `p` | Fixed basis degree (B-spline order, or Chebyshev polynomial degree per edge) |
| `phi_i` | The `i`-th basis function |
| `c_i` | The trainable coefficient multiplying `phi_i` |
| `f(x)` | The network output, `f(x) = sum_i c_i phi_i(x)` per scalar edge |
| `S(x)` | The active coordinate set at `x`: `{i : phi_i(x) != 0}` |
| `ell_c` | The estimated gradient-correlation length (Section 3) |
| `alpha` | Exponent in `ell_c(G) ~ G^{-alpha}` (never asserted as measured in this document) |
| `Theta(*)`, `O(*)`, `Omega(*)` | Standard asymptotic notation in `G` (or `1/h`), not in `x` |
| `p_eff(G)` | Effective active-coefficient count at resolution `G` (Section 6, Mechanism A) |

`alpha` is used exclusively as an unknown to be measured in Phase 2. It is
never assigned a numeric value in this document.

---

## 2. Assumptions

Every result in Sections 4-6 depends on some subset of these. Each
Theorem/Lemma below states which assumptions it uses; none is assumed
globally without being named.

- **A1 (Compact support).** The local-basis family `{phi_i}` has support
  `supp(phi_i)` of width exactly `(p+1)h` (B-spline, Cox-de Boor/Schoenberg).
  Fails for any basis without finite support (Section 5 covers that case
  directly, it does not need A1).
- **A2 (Uniform knot spacing).** Knots are evenly spaced, `h = L/G`
  constant. A non-uniform knot placement would make `h` a function of
  position, and Theorem 1's single global exponent would need to be
  replaced by a spatially-varying local exponent.
- **A3 (Fixed spline degree).** `p` does not change with `G`. If `p` were
  increased alongside `G` (as some KAN training schedules do), the support
  width `(p+1)h` would not shrink as `1/G` and Theorem 1's exponent would
  change accordingly (this is a distinct, nameable failure mode, not
  covered further here).
- **A4 (Threshold-crossing estimator).** `ell_c` is read off as the
  distance at which mean cosine similarity crosses `C(0)/e`
  (`correlation_utils.threshold_crossing`, the default/most robust of the
  three estimators in `estimate_correlation_length`). The other two
  estimators (`fit_exponential_decay`, `fit_spline_decay`) are not analyzed
  here and may behave differently near a hard cutoff.
- **A5 (1D reduction).** The derivation is carried out in 1D for clarity.
  The actual domain (`src/utils/sampler.Domain`) is 2D
  (`Lx`, `Ly`), and `ChebyKANLayer` applies its expansion per scalar input
  coordinate (edge-wise), so the 1D argument applies coordinate-wise; the
  2D Euclidean distance used by `correlation_utils.distance_matrix` mixes
  both coordinates, and extending the exact constant (not just the scaling
  order) to 2D is not carried out in this document.
- **A6 (Regularity of intra-support decay — only for the exact prefactor).**
  Where an exact prefactor (not just order `Theta(L/G)`) is claimed, an
  additional assumption is required: the correlation profile within the
  overlapping-support region decays smoothly and does not have anomalous
  structure that would move the `C(0)/e` crossing far from the geometric
  cutoff. This assumption is used only in the Derived (not Proven) part of
  Theorem 1.
- **A7 (Global-basis definition).** A "global" basis is one where
  `supp(phi_i) =` the entire domain for every `i`, independent of `G`.
  `ChebyKANLayer` (Section 5) satisfies this by construction.

---

## 3. Definition: what `ell_c` measures in this codebase

`ell_c` (`src/diagnostics/correlation_length.py`) is the decay length of
cosine similarity between per-point **parameter gradients**
`grad_c f(x)`, not a solution-field quantity. Pipeline:

1. Sample `N` spatial points at fixed time (`sample_spatial_points`).
2. Compute the gradient matrix `Grad in R^{N x n_params}`
   (`gradient_engine.compute_gradient_matrix`).
3. Form `C[i,j] = cos_similarity(Grad[i,:], Grad[j,:])`
   (`correlation_utils.cosine_similarity_matrix`).
4. Bin `(distance, correlation)` pairs into `n_bins` distance bins
   (`bin_by_distance`).
5. Read `ell_c` at the `C(0)/e` crossing of the binned, monotonic-smoothed
   curve (`threshold_crossing`; Assumption A4).

`correlation_length.py`'s own docstring states this diagnostic is
"deliberately independent of the physical certificate" — it never touches
the solution field `V`. This fact is load-bearing for Section 6,
Mechanism C.

---

## 4. Theorem 1 (Compact-Support Scaling)

**Status: Proven (order) / Derived (exact prefactor, under A6).**

**Statement.** Under A1-A4, for a local basis with support width `(p+1)h`,
`h = L/G`:

```
  ell_c(G) = O(L/G)              -- Proven, unconditional given A1-A4
  ell_c(G) = Theta(L/G)          -- Derived, under A6
```

Equality with an exact prefactor (`ell_c(G) = (p+1) L / G`) is **not**
claimed as Proven; it is the natural value under A6 and is stated as
**Derived**, not Proven, in this document.

**Proof (the Proven, order-of-magnitude part).**

- `df(x)/dc_i = phi_i(x)`, nonzero only for `i` with `x in supp(phi_i)`.
  Define `S(x) = {i : x in supp(phi_i)}`. By A1, `|S(x)| <= p+1` for every
  `x` (a fixed constant, independent of `G`).
- `grad_c f(x)` is supported on the coordinate set `S(x)`.
- For `x, x'` at distance `d`: `S(x)` and `S(x')` are each windows of
  `<= p+1` consecutive knot indices. By A2, they are **disjoint** whenever
  `d > (p+1)h`.
- Disjoint coordinate support implies `<grad_c f(x), grad_c f(x')> = 0`
  **exactly** (not asymptotically) — this is a hard, set-theoretic cutoff,
  a consequence of A1+A2 alone, with no genericity or training assumption
  needed for this direction.
- Consequently, `mean_correlation(d) = 0` for all `d > (p+1)h`. Any
  threshold-crossing estimator (A4) that is calibrated to a value strictly
  between "some positive baseline" and `0` must return a crossing point
  `<= (p+1)h`. Hence:

```
  ell_c(G) <= (p+1) L / G   =>   ell_c(G) = O(L/G).         [Proven]
```

**Derivation (the Derived, exact-order part, requires A6).** The Proven
statement above is only an upper bound: it is conceivable that the
correlation profile inside the overlapping-support region decays so
quickly that the `C(0)/e` crossing sits far below `(p+1)h`, giving a
smaller effective prefactor without changing the `O(1/G)` order. Under
A6 (regular/smooth intra-support decay, no anomalous structure), the
crossing point scales with the same `1/G` dependence and the natural
prefactor is `(p+1)`:

```
  ell_c(G) = Theta(L/G),   with prefactor -> (p+1) under A6.   [Derived]
```

**Limitation.** This theorem does not by itself predict the exact
numerical value of `alpha` that any specific trained network will exhibit
— it predicts the *order* `Theta(G^{-1})`, i.e. `alpha = 1` as the
zeroth-order value that Section 6's mechanisms perturb. Departures from
`alpha = 1` are the subject of Section 6, and are Hypotheses, not
consequences of this Theorem.

```mermaid
flowchart TD
    A["Compact support<br/>(Assumption A1)"] --> B["Support width = (p+1)h<br/>(fixed constant x h)"]
    B --> C["Disjoint support beyond d > (p+1)h<br/>=> correlation exactly 0"]
    C --> D["Threshold-crossing estimator<br/>reads off the cutoff"]
    D --> E["ell_c(G) = O(L/G) [Proven]<br/>ell_c(G) = Theta(L/G) [Derived, A6]"]
```

---

## 5. Theorem 2 (Support-Controllability): the structural condition for a locality-controlled exponent

**Status: Proven, and stated independently of cardiac electrophysiology.**

Theorem 1 shows that *one specific class* of basis (compact-support, with
support width shrinking as `L/G`) admits a controllable, `G`-dependent
correlation length. The question this section answers is structural and
general: **for which basis families does any such controllable exponent
exist at all?**

**Theorem 2 (abstract form, domain-independent).** Let `{phi_i(x; G)}` be
a parametric basis family indexed by a resolution parameter `G`. Define
`w(G) = sup_i |supp(phi_i(*; G))|` as the basis's support width at
resolution `G`.

- If `w(G)` is a controllable, strictly decreasing function of `G` (as in
  Theorem 1, `w(G) = (p+1)L/G`), the family admits a **locality-controlled
  exponent**: increasing `G` provably shrinks the region of the domain
  over which any single coordinate's gradient is active, and by the
  Theorem 1 argument, `ell_c(G) = O(w(G)) -> 0` as `G -> infinity`.
- If `w(G) = L` for every `G` (support is the entire domain, independent
  of resolution), **no locality-controlled exponent exists**: there is no
  mechanism by which increasing `G` shrinks any coordinate's active
  region, because that region was never resolution-dependent to begin
  with. This is not a claim that `ell_c` is measured to be constant, or
  that `alpha` is measured to be `0` — it is the absence, for every `G`, of
  the one mechanism (Theorem 1) that could force `ell_c -> 0`.

This is stated deliberately without reference to any PDE, cardiac
electrophysiology, or specific network architecture: it is a property of
basis-function support alone.

**Proof of the negative case.** If `w(G) = L` for all `G`, then for any
`x`, `S(x) = {i : x in supp(phi_i)}` contains every index whose basis
function is nonzero at `x`. If, additionally, every `phi_i` is nonzero
almost everywhere on the domain (true for Chebyshev/Fourier bases, and
for the concrete case in this repository — see the Corollary below), then
`S(x) = {0, ..., G}` (the full index set) for almost every `x`, for every
`G`. Consequently `S(x) cap S(x')` is the full index set for almost every
pair `(x, x')`, for every `G` — the disjoint-support argument that drove
Theorem 1's proof has no distance `d` at which it can trigger, at any
resolution. There is therefore no `G`-indexed family of hard cutoffs to
shrink. `QED`.

**Corollary (this repository's concrete global-basis case: ChebyKAN).**
`src/models/chebykan_layer.py`, `ChebyKANLayer.forward`:

```python
x = torch.tanh(x)
basis = chebyshev_basis(x, self.degree)      # (N, in_features, degree+1)
return torch.einsum("nid,iod->no", basis, self.coeffs)
```

so `df(x)/dc_{i,o,d} = T_d(tanh(x_i))`. Since `tanh(x_i) in (-1, 1)`
continuously for any real `x_i`, and `T_d` (a Chebyshev polynomial of
degree `d <= G`) is a nonconstant polynomial (nonzero almost everywhere on
`(-1, 1)`), the hypothesis of the negative case above holds for every
edge, for every degree `G`. **Support-controllability (A1's analogue)
fails structurally for `ChebyKANLayer`, at every tested degree, not only
at large degree.**

**What this Theorem does not claim.** It does not claim `alpha = 0` as a
measured or even asymptotic fact about `ChebyKAN`'s trained behavior. Any
residual, non-hard-cutoff decay of correlation with distance that a
trained `ChebyKAN` instance might exhibit (e.g. from the smoothness of
`T_d` producing similar-looking gradient vectors at nearby `x`, decaying
over the polynomial's local oscillation wavelength `~ L/(pi G)`) is a
**Hypothesis**, not a consequence of this Theorem, and is not analyzed
further here — it is a different, softer mechanism than the hard-cutoff
one Theorem 1 relies on, and there is no guarantee a `C(0)/e`
threshold-crossing estimator (calibrated for a hard cutoff) tracks it as a
clean power law.

**Corollary (local-basis analogue, for contrast).** `src/models/
bspline_kan.py` is the natural candidate to instantiate the
support-controllable side of Theorem 2 for this codebase's own model
family. As of this document, it is an unimplemented stub (Section 9) — the
file exists, but contains no working basis implementation. This Theorem's
positive case therefore currently has no trained model in this repository
to instantiate it; it is proven as mathematics, untested as an empirical
claim about a trained network here.

```mermaid
flowchart TD
    subgraph Local["Local (compact-support) basis"]
    L1["Support width w(G) shrinks<br/>as G increases"] --> L2["Finite, G-dependent<br/>active region S(x)"]
    L2 --> L3["Locality-controlled exponent<br/>exists (Theorem 1)"]
    end
    subgraph Global["Global basis (e.g. ChebyKAN)"]
    G1["Support width w(G) = L<br/>for every G"] --> G2["Active region S(x) = full<br/>index set, for every G"]
    G2 --> G3["No locality-controlled<br/>exponent exists (Theorem 2)"]
    end
```

---

## 6. Correction mechanisms: Hypotheses and Predictions, not results

Theorem 1 gives the zeroth-order prediction `alpha = 1` for a
support-controllable local basis. The three subsections below name
candidate reasons a *trained* network's measured exponent could differ
from 1. Each is explicitly a **Hypothesis**: plausible, argued, but not
proven from A1-A7 alone. Each subsection follows the same four-part
structure and ends in a **Prediction** plus the **Future experiment**
(Phase 2, not run) that would test it. None of these mechanisms is
asserted to be confirmed, ruled out, or measured.

### 6.1 Mechanism A — Training sharpening

**Physical intuition.** The physical reaction-diffusion front has an
intrinsic width `w_phys = sqrt(D/k)` (this repository's `front_width`
metric — a property of the *reference solution*, not the fit; it is
constant across degree in the one available partial sweep,
`results/grid_sweep/table_results.csv`: `front_width_mean = 0.3536` at the
one completed degree). Theorem 1 bounds how many coefficients *could* be
active at a point (`<= p+1`); it says nothing about how many end up with
non-negligible magnitude after training.

**Mathematical argument (Hypothesis, not proof).** As `G` grows and the
network becomes capable, for the first time, of representing features
narrower than `h`, gradient descent on a PDE-residual loss has an
incentive to concentrate weight onto an effective sub-window smaller than
the full geometric support `(p+1)h`. Write `p_eff(G) <= p` for the
effective number of coefficients with non-negligible magnitude at a
typical point. If `p_eff(G)` itself decreases with `G` in some
intermediate regime, `ell_c_eff(G) ~ (p_eff(G)+1) L/G` is asymptotically
*steeper* than `Theta(G^{-1})` in that regime, i.e. an effective exponent
`alpha_eff > 1`, followed by a flattening (`alpha_eff -> 0` locally) once
`h` becomes small enough to fully resolve `w_phys` (further increasing `G`
then sharpens nothing new).

**Prediction.** `p_eff(G)/p` is directly computable from
`gradient_engine.compute_gradient_matrix`'s output (no new
instrumentation): count, per collocation point, the number of gradient
coordinates whose magnitude exceeds some fixed small fraction of the
per-point max. **Prediction:** this ratio decreases with `G` over the
range where a fitted exponent exceeds 1, and flattens once `h` drops below
`w_phys`. A distinguishable consequence: **increasing optimization quality
(e.g. longer training, better convergence to the residual minimum) at
fixed `G` should increase the measured effective exponent**, since a more
fully converged fit sharpens `p_eff(G)` further; a poorly-converged fit
should show `alpha_eff` closer to Theorem 1's baseline of 1.

**Experimental validation (Future experiment, Phase 2 — not run).** Run
the full degree sweep (Section 9's gap list) at two or more training
budgets (e.g. the current 500-Adam-step short budget vs. a substantially
longer one) and check whether the fitted exponent moves toward a larger
value with more training, as predicted. Falsification: if `p_eff(G)/p` is
flat across the tested range regardless of training budget, this mechanism
contributes ~0.

### 6.2 Mechanism B — Estimator bandwidth

**Physical intuition.** The `ell_c` *estimator* itself has finite
resolution (a fixed number of distance bins over a fixed domain diameter),
independent of `G`. As the true correlation length shrinks with `G`, it
can become comparable to or smaller than the estimator's own bin width,
degrading the estimate.

**Mathematical argument (Derived, not Hypothesis — this mechanism's
*direction* follows from the estimator's own documented behavior, not
from a guess).** `correlation_utils.bin_by_distance`'s docstring states,
and quantifies, a convexity (Jensen) bias: a bin's mean correlation is
systematically `>=` the true decay curve evaluated at the bin center,
because correlation decay is convex. Calibrated on a synthetic
`exp(-d/3)` reference: 15 bins overestimate `ell_c` by approximately 30%,
50 bins by approximately 9%. `n_bins` (hence the *absolute* bin width, set
by the sampled domain diameter divided by `n_bins`) is held fixed across a
degree sweep (`scripts/run_grid_sweep.py` varies only `degree`), so the
*fractional* bias grows as `G` grows and the true `ell_c` shrinks toward
and below the fixed bin width. **This is asymptotically equivalent to a
bias that grows with `G`, and it acts to suppress the fitted exponent
(bias the measured curve flatter, not steeper), not inflate it above
Theorem 1's baseline of 1** — the opposite of what would be needed to
explain any excess-of-1 exponent as an artifact of this mechanism alone.

**Prediction.** Changing the estimator's kernel width (`n_bins`) at fixed
`G` changes the measured exponent. Specifically: **as `n_bins` increases
(finer bins, less Jensen bias), the fitted exponent should move toward, or
past, Theorem 1's baseline of 1 — not away from it.** If Phase 2 instead
observes the fitted exponent *decreasing* toward 1 as bins get finer, that
falsifies the direction derived here and the sign should be re-derived,
not assumed.

**Experimental validation (Future experiment, Phase 2 — not run).** Refit
the same degree sweep at `n_bins in {15, 20, 50, 100, 200}`. Falsification:
exponent insensitive to `n_bins` over a wide range (mechanism contributes
~0), or exponent moving in the direction opposite to the one derived here
(direction, not just magnitude, would need to be revisited).

### 6.3 Mechanism C — Output-field nonlinearity

**Physical intuition.** A finer grid represents a sharper true reaction
front more accurately; the front's own nonlinear reaction kinetics could,
in principle, couple grid spacing `h` to an observed correlation length in
a way distinct from pure parameter-space geometry.

**Mathematical argument (Hypothesis, and explicitly not separable from
Mechanism A under the current diagnostic).** As stated in Section 3,
`ell_c` as implemented in this repository is a **parameter-gradient**
quantity; it never reads the solution field `V`. So this mechanism, taken
literally ("read off the solution field"), does not act on the quantity
this repository actually computes. The only channel by which the reaction
term's nonlinearity could still matter is indirect: the coefficients `c_i`
are fit by minimizing a residual loss that depends on that nonlinearity,
so a finer grid's ability to represent a sharper front shapes which
coefficients end up large — which is the same `p_eff(G)` story as
Mechanism A. **Under the current, parameter-only `ell_c` definition,
Mechanisms A and C are not distinguishable.**

**Prediction.** A field-based correlation-length estimator differs from
the parameter-gradient estimator if, and only if, Mechanism C is a real,
independent effect. Concretely: define `ell_c^field` from spatial
correlation of `dV(x,t)/dV(x',t)` sensitivity (or local wavefront
curvature), computed alongside the existing `ell_c^param`. **If
Mechanism C is real and independent of A, `ell_c^field` should track the
physical front width `w_phys` (roughly `G`-independent) while
`ell_c^param` continues to shrink with `G`. If the two move together
across the sweep, Mechanism C is not a distinct contributor and folds
entirely into Mechanism A.**

**Experimental validation (Future experiment, Phase 2 — not run).**
`ell_c^field` does not exist yet as a diagnostic in this repository; it
must be implemented before this prediction can be tested. Until then,
Mechanism C is carried as a Hypothesis folded into Mechanism A, not as an
independently falsifiable line item.

```mermaid
flowchart LR
    A[Geometry<br/>Theorem 1 baseline: alpha=1] --> B[Training<br/>Mechanism A: alpha_eff possibly > 1,<br/>then flattening]
    B --> C[Estimator<br/>Mechanism B: biases exponent<br/>toward flatter, per derivation]
    C --> D["Observed exponent<br/>(not yet measured — Section 9)"]
```

---

## 7. Falsifiable-prediction summary

| Mechanism | Status | Prediction | Falsification condition | Future experiment |
|---|---|---|---|---|
| Theorem 1 | Proven (order) / Derived (prefactor, A6) | `ell_c(G) = Theta(L/G)` for a support-controllable basis | Fitted exponent far from 1 at coarse `G`, before A/B/C should matter | Implement `src/models/bspline_kan.py`; run its own degree/grid sweep |
| Theorem 2 | Proven, structural | No locality-controlled exponent for `ChebyKAN` at any degree | A clean, hard-cutoff-shaped decay curve observed for `ChebyKAN` (would require revisiting the proof) | Complete the `ChebyKAN` degree sweep (all 7 degrees x 3 seeds) and inspect decay-curve *shape*, not just fitted value |
| A: Training sharpening | Hypothesis | Increasing optimization quality (longer training) increases the effective exponent at fixed `G` | `p_eff(G)/p` flat regardless of training budget | Re-run the sweep at >=2 training budgets; measure `p_eff(G)` from `gradient_matrix` |
| B: Estimator bandwidth | Derived (direction), Hypothesis (magnitude) | Changing `n_bins` changes the measured exponent; finer bins move it toward, not away from, 1 | Exponent insensitive to `n_bins`, or moves opposite to the derived direction | Refit the same sweep at `n_bins in {15,20,50,100,200}` |
| C: Output-field nonlinearity | Hypothesis (currently unseparable from A) | A field-based estimator (`ell_c^field`) differs from the parameter-gradient estimator (`ell_c^param`) if C is real | The two track each other across the sweep | Implement `ell_c^field`; run alongside `ell_c^param` on the same sweep |

---

## 8. Statement-by-statement classification audit

This audit walks every substantive scientific claim in this document and
tags it. No sentence outside this list makes a claim not covered by one of
these tags.

| # | Statement | Tag |
|---|---|---|
| 1 | Compact-support basis functions have support width `(p+1)h` (B-spline, Cox-de Boor) | Proven (standard mathematical fact, cited) |
| 2 | `grad_c f(x)` is supported on `S(x)`, `|S(x)| <= p+1` | Proven (Section 4) |
| 3 | Disjoint support beyond `d > (p+1)h` implies correlation is exactly 0 | Proven (Section 4) |
| 4 | `ell_c(G) = O(L/G)` | Proven (Section 4) |
| 5 | `ell_c(G) = Theta(L/G)` with prefactor `(p+1)` | Derived, under A6 (Section 4) |
| 6 | A support-controllable basis admits a locality-controlled exponent | Proven, structural (Section 5) |
| 7 | A basis with `G`-independent full support admits no locality-controlled exponent | Proven, structural (Section 5) |
| 8 | `ChebyKANLayer` has `G`-independent full support (via `T_d(tanh(x))`) | Proven, grounded in `src/models/chebykan_layer.py` (Section 5) |
| 9 | `ChebyKAN`'s measured `ell_c` will show `alpha = 0` | **Not claimed** — explicitly avoided per Task 4; the claim made instead is "no locality-controlled exponent exists" |
| 10 | Training sharpening produces `alpha_eff > 1` at intermediate `G` | Hypothesis (Section 6.1) |
| 11 | Increasing training quality increases the measured effective exponent | Prediction, derived from Hypothesis 10 (Section 6.1) |
| 12 | Coarse-binning bias suppresses (not inflates) the fitted exponent | Derived from the estimator's own documented Jensen bias (Section 6.2) — a directional claim, not a Hypothesis, though its *magnitude* on real data is untested |
| 13 | Mechanisms A and C are not separable under the current `ell_c` definition | Proven, from the definition in Section 3 (`ell_c` never reads `V`) |
| 14 | The observed exponent is approximately 1.3-1.4 | **Unsupported in this repository** — removed from all claims in this document; see Section 9 |
| 15 | The two available `ChebyKAN` data points imply an exponent near 0.61 | Reported as an illustrative aside from an incomplete (4-of-21-run), partially-diverged-adjacent campaign — explicitly **not** a measurement, **not** used anywhere as support for any Theorem or Hypothesis above |
| 16 | `src/models/bspline_kan.py` is unimplemented | Verified against the repository (Section 9) |
| 17 | The `ChebyKAN` degree sweep is incomplete (4 of 21 runs) | Verified against `results/grid_sweep/` (Section 9) |

Any statement about this scaling law appearing outside this document
(e.g. in a paper draft) should be checked against this table before being
asserted as more than its listed tag.

---

## 9. Limitations

- **`src/models/bspline_kan.py` is an unimplemented stub.** Its current
  contents: `"B-spline-basis KAN layer/model... Not yet implemented."`
  Theorem 1's Proven/Derived claims are about exactly this model class.
  Until it exists, Theorem 1 has no trained model in this repository to
  instantiate it against.
- **The `ChebyKAN` degree sweep is incomplete.**
  `scripts/run_grid_sweep.py` targets `degree in [3,5,8,12,20,32,48] x seed
  in [0,1,2]` (21 runs). Only 4 completed: `degree=12` (3 seeds),
  `degree=48` (1 seed). `results/grid_sweep/logs/` has no artifacts for
  degrees `{3,5,8,20,32}` or the remaining two `degree=48` seeds.
  `results/grid_sweep/report.md`'s own scientific-check section (H1-H4)
  explicitly reports `null` verdicts, e.g. H1: *"fewer than 2 degrees
  produced a finite ell_c."*
- **No exponent has been measured.** The two available `ChebyKAN` points
  imply an illustrative two-point slope of approximately 0.61 (Section 8,
  item 15) — not a measurement, not statistically meaningful (`n=2`), and
  for the wrong model class to test Theorem 1's positive case (`ChebyKAN`
  is the Theorem 2 negative case).
- **Every mechanism in Section 6 is unvalidated.** None has been checked
  against real data. Their Predictions (Section 7) are the mechanism by
  which they could be validated or falsified — they are not evidence in
  themselves.
- **The exact prefactor in Theorem 1 depends on Assumption A6**, which has
  not been checked against a real trained local-basis model (none exists
  in this repository yet).
- **The 2D-to-1D reduction (A5) is not resolved for the exact constant.**
  The order-of-magnitude claim (`Theta(L/G)`) is expected to survive the
  2D generalization; the exact prefactor is not derived for 2D here.
- **This document does not, and should not, claim statistical
  significance for anything**, since no dataset large enough to compute
  significance currently exists for this question.

This is exactly why Phase 2 exists: to implement the missing model, run
the missing sweeps, and evaluate the Predictions in Section 7 against
real, complete data.

---

## 10. Repository consistency check

Every code path referenced in this document was checked to exist at the
time of writing:

| Reference | Exists | Role in this document |
|---|---|---|
| `src/diagnostics/correlation_length.py` | Yes | Defines `ell_c`'s computation pipeline (Section 3) |
| `src/diagnostics/correlation_utils.py` | Yes | `cosine_similarity_matrix`, `bin_by_distance`, `threshold_crossing`, `estimate_correlation_length` (Sections 3, 4, 6.2) |
| `src/models/chebykan_layer.py` | Yes | `ChebyKANLayer.forward`, grounds the Theorem 2 corollary |
| `src/models/chebykan.py` | Yes | Wraps `ChebyKANLayer` into the trained network used by `scripts/run_grid_sweep.py` |
| `src/models/bspline_kan.py` | Yes (stub only — see Section 9) | The unimplemented local-basis model Theorem 1 is about |
| `scripts/run_grid_sweep.py` | Yes | Source of the (incomplete) `ChebyKAN` degree sweep |
| `results/grid_sweep/report.md`, `results/grid_sweep/logs/` | Yes | Source of the incompleteness finding (Section 9) |

No statement in this document cites a file, function, or result that does
not exist in the repository as of this writing.

---

## 11. Summary and transition to Phase 2

This document derives a predictive theory: a Proven/Derived scaling
Theorem for support-controllable bases, a Proven structural Theorem ruling
out a locality-controlled exponent for globally-supported bases (grounded
concretely in `ChebyKAN`'s own code), and three explicitly-labeled
Hypotheses with falsifiable Predictions for the departure of any measured
exponent from the Theorem 1 baseline. No claim in this document asserts,
or is intended to be read as asserting, that any exponent has been
measured. Phase 2's job is exactly, and only, to run the experiments in
Section 7 and populate the missing evidence identified in Section 9.
