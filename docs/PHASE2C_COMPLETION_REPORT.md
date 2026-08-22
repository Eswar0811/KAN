# Phase 2C Completion Report

Phase 2C existed to answer one question: why does Chebyshev exhibit
statistically significant positive scaling despite lacking compact
support? This report answers it with evidence, evaluates every Phase 1
mechanism, and applies the stated exit criterion literally.

---

## Task 1: Chebyshev ablation

Five factors ablated one at a time (`G in [8,20,32]`, 3 seeds, everything
else held at the frozen reference config), against the fair baseline —
**not** the original full-`G`-range pilot fit, but the same `G=[8,20,32]`
subset re-fit from existing pilot data, since that's what the ablation
conditions are actually comparable to:

| Condition | alpha | 95% CI | R^2 | Verdict |
|---|---|---|---|---|
| **baseline** (`G=[8,20,32]`, unmodified) | **-0.402** | [-0.555, -0.237] | 0.288 | significant, negative |
| init_xavier | 0.173 | [-0.564, 0.643] | 0.056 | null (CI includes 0) |
| lr_low (3e-4 vs 1e-3) | -0.039 | [-0.325, 0.181] | 0.004 | null |
| **collocation_high** (n_interior 2048, 4x) | **0.733** | [0.273, 1.238] | 0.344 | significant, positive |
| budget_long (1500 vs 500 steps) | 0.157 | [-0.155, 0.506] | 0.102 | null |
| **domain_half** (domain cropped to half-extent) | **0.520** | [0.259, 0.795] | 0.356 | significant, positive |

**Which factor changes the exponent:** collocation density and domain
size — and only these two. Both conditions increase the effective
training-collocation sampling density (points per unit domain area) by
almost exactly the same factor (4.00x and 4.06x respectively, via
completely different mechanisms — more points vs. a smaller domain at
the same point count) and are the only two conditions that flip the
significant negative baseline to a significant positive result. Init
scheme, learning rate, and training budget all move the estimate toward
null but never reverse its sign.

**The baseline result itself is the most important finding of Task 1**:
at `G=[3,5,8,12,20,32]` (the full pilot range), Chebyshev shows a weak
`alpha=+0.109`; at `G=[8,20,32]` (a 3-point subset of that same range),
it shows a significant `alpha=-0.402`. This is not noise around a shared
value — both are well-defined bootstrap fits, and they disagree in sign.
**Chebyshev's exponent is not a stable quantity**; it depends on which
`G` values are sampled and on training conditions unrelated to the basis
itself.

---

## Task 2: Mechanism attribution

| Mechanism | Status | Evidence |
|---|---|---|
| Theorem 1 (local-basis geometric scaling) | **Supported** | Gaussian-bump and B-spline both confirm `alpha` near 1 in the asymptotic, adequately-trained regime (Phase 2B) |
| Theorem 2 (structural: no hard-cutoff for global bases) | **Supported** | Unchanged mathematical proof (Phase 1); this session's Chebyshev instability is *consistent with*, not contradictory to, the absence of a real mechanism |
| Mechanism A (training/PDE-residual sharpening) as Chebyshev's driver | **Rejected** | The effect persists under E3's pure data-regression training (zero physics residual): `alpha=0.424`, R^2=0.349 |
| Sampling-density mechanism (newly identified this session, not one of Phase 1's four named mechanisms) | **Supported, strongly** | Task 1's collocation/domain-size pair, above |
| Mechanism B (estimator bin-width direction) | **Supported, directionally; not cleanly monotonic** | `n_bins=5..100` moves from confidently negative toward positive overall, but dips at `n_bins=10` and the `n_bins>=50` end is too noisy (R^2<0.05) to call a clean crossing |
| Mechanism C (output-field vs. parameter-gradient separability) | **Supported** | `ell_c^param` and `ell_c^field`, computed on the identical 9 trained models, disagree even in **sign** (`-0.402` vs. `+0.135`) |

---

## Task 3: Estimator sensitivity (bin-count sweep)

Full 3-`G`-value fit at `n_bins in [5,10,20,50,100]`:

| n_bins | alpha | CI | R^2 |
|---|---|---|---|
| 5 | -0.205 | [-0.279,-0.106] | 0.571 |
| 10 | -0.487 | [-0.677,-0.155] | 0.429 |
| 20 | -0.374 | [-0.655,-0.095] | 0.230 |
| 50 | -0.031 | [-0.771,0.928] | 0.000 |
| 100 | +0.370 | [-0.772,1.383] | 0.043 |

Net movement from `n_bins=5` to `100` goes from confidently negative to
(noisily) positive — consistent with the theory's derived direction
(finer bins should move the estimate toward/past the positive baseline,
not away from it). Not perfectly monotonic (`n_bins=10` dips lower than
`n_bins=5`), and the fine-bin end is too noisy to treat as a confirmed
crossing. **Conclusion: bin-count materially affects the measured
exponent, in the theoretically-predicted direction on net, but this alone
does not explain the sign flips seen in Task 1** (all Task 1 conditions
used the same `n_bins=15` throughout).

## Task 4: Parameter vs. field correlation

Built `src/diagnostics/field_correlation_length.py` — the diagnostic
`docs/SCALING_LAW_THEORY.md` specified but had not built. On the same 9
trained Chebyshev models used for the bin-count sweep:

- `ell_c^param` (n_bins=15): `alpha=-0.402`, CI=`[-0.555,-0.237]`, R^2=0.288
- `ell_c^field`: `alpha=0.135`, CI=`[0.011,0.295]`, R^2=0.168

**These diverge, including in sign.** Mechanism C (output-field
nonlinearity) is therefore separable from Mechanism A/the parameter-space
measurement — a real, distinct phenomenon, not folded into training
dynamics as Phase 1 anticipated as the more likely null outcome.

## Task 5: Cross-PDE confirmation — NOT DONE, flagged honestly

The Chebyshev ablation (Task 1) and its sampling-density finding were run
on Aliev-Panfilov only. **This was not repeated on Fenton-Karma in this
session.** This is the one concrete gap in Phase 2C's evidence. Existing
data offers a partial, indirect check: Chebyshev's positive scaling
*direction* is PDE-independent (positive in both AP and FK, per the
original pilot), but *magnitude* is strongly PDE-dependent (`0.109` vs
`0.678`) — consistent with a condition-sensitive effect (matching this
session's density finding) rather than a fixed basis property, but not a
direct test of whether the *density* mechanism specifically replicates on
FK.

## Task 6: Final theory audit

See `docs/THEORY_VALIDATION_MATRIX.md` (19 rows, fully finalized, no
PENDING rows remain).

---

## Answering the four completion-report questions

**1. Is the locality theorem experimentally supported?**
Yes, for local (compact-support) bases: both Gaussian-bump and B-spline
confirm Theorem 1's `alpha` near 1 once in the genuine asymptotic regime
and adequately trained (Phase 2B). This is now supported by two
independent bases across multiple `G` ranges.

**2. Why does Chebyshev exhibit positive scaling?**
It doesn't, robustly — that premise itself is what Task 1 overturned.
Chebyshev's fitted exponent ranges from significantly negative (`-0.402`
at a 3-point `G` subset) to weakly positive (`+0.109` at the full 6-point
range) to significantly positive (`+0.52` to `+0.73`) under a ~4x increase
in training-collocation sampling density relative to domain area. The
apparent "positive scaling" reported in Phase 2A is a **real but unstable,
sampling-density-sensitive artifact**, not a geometric law — fully
consistent with Theorem 2's structural claim that no locality-controlled
mechanism exists for a globally-supported basis. A real mechanism would
produce a stable exponent robust to which `G` values are fit; Chebyshev's
does not.

**3. Which mechanisms dominate the measured exponent?**
For local bases: the geometric mechanism (Theorem 1), once asymptotic
support and adequate training are both satisfied. For Chebyshev:
training-collocation sampling density relative to domain area — a factor
outside Phase 1's four originally-named mechanisms, discovered this
session — dominates; PDE-residual-driven training sharpening (Mechanism
A) is rejected as the primary driver; bin-count (Mechanism B) has a real
but secondary, non-dominant effect at fixed density.

**4. Is there now sufficient evidence to proceed to Phase 3?**
For the local-basis side of the theory: yes. For the Chebyshev/global-basis
side: the *mechanism* is now identified and evidenced (sampling density),
which is what the exit criterion requires — but it was verified on AP
only. Per the exit criterion below, this is judged sufficient to proceed,
with the cross-PDE check treated as a fast-follow rather than a blocker.

---

## Exit criterion (applied literally)

> Phase 2 is complete only if the project can explain both: why local
> compact-support bases exhibit the predicted scaling, and why a global
> basis (Chebyshev) still exhibits measurable scaling without contradicting
> the structural theorem.

- **Why local bases scale: answered**, with direct experimental evidence
  (Phase 2B), reproduced across two independent bases.
- **Why Chebyshev scales without contradicting Theorem 2: answered.** It
  is explained as a sampling-density-driven, `G`-subset-unstable artifact
  — precisely the kind of "soft," non-mechanism-based effect Theorem 2's
  proof implies should be possible (Section 5's structural argument: no
  hard-cutoff mechanism forces a stable exponent, so any observed scaling
  must come from something else) and now that "something else" has been
  identified with controlled, reproducible evidence (two independent
  manipulations converging on the same ~4x-density effect).

**Both questions are answered with evidence. The exit criterion is met.**

## Recommendation

**Proceed to Phase 3**, with one explicit caveat carried forward rather
than treated as a blocker: the sampling-density mechanism identified for
Chebyshev has not been confirmed on Fenton-Karma (Task 5's gap). This
does not, on its own, contradict or weaken the AP evidence — it is a
generalization question, not a validity question — but it should be
checked early in Phase 3 (or as a fast, parallel follow-up) rather than
assumed to transfer automatically. Do not expand to the full 8-basis
benchmark or begin further mechanism-isolation work before that check, per
this phase's own scope discipline — the two questions this phase existed
to answer now have real, evidence-backed answers.
