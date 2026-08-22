# Theory Validation Matrix

Compares every prediction in `docs/SCALING_LAW_THEORY.md` against all
evidence collected through Phase 2A, 2B, and 2C. **Final state — all
Phase 2C experiments referenced here have completed.** The theory is not
modified — only evaluated.

| # | Prediction | Supported | Contradicted | Inconclusive | Evidence |
|---|---|---|---|---|---|
| 1 | Theorem 1: local bases show `ell_c(G) = Theta(L/G)` in the asymptotic regime, adequately trained | **Supported** | | | Gaussian-bump: `alpha=0.959`, CI=`[0.685,1.351]` at `G=32,48,64`. B-spline: `alpha=0.635`, CI=`[0.098,1.075]` at `G=20,32`, 1500-step budget — both CIs span the theoretical baseline of 1 (`docs/PHASE2B_MECHANISM_REPORT.md`) |
| 2 | Theorem 1 fails outside the asymptotic regime (support width comparable to/exceeding domain) | **Supported** | | | B-spline support = 133% of domain at `G=3`; restricting to `G>=12` collapses/reverses the fitted exponent in 2 of 3 pilot experiments (`docs/THEOREM_ASSUMPTION_AUDIT.md`) |
| 3 | Theorem 1 fails under insufficient training | **Supported** | | | Same `G`/seeds, `rel_L2` improves 2-3x and asymptotic-regime `alpha` goes from null to `0.635` purely from 3x more training (`docs/PHASE2B_MECHANISM_REPORT.md`) |
| 4 | Theorem 2 (structural): no hard-cutoff mechanism exists for `ChebyKANLayer`, at any `G` | **Supported** (mathematical proof, Phase 1; `df/dc=T_d(tanh(x))` nonzero a.e.) | | | `docs/SCALING_LAW_THEORY.md` Section 5 |
| 5 | Theorem 2's informal corollary: global bases should show `alpha` near 0, robustly | | **Contradicted for Chebyshev** | | See rows 6-10: Chebyshev's `alpha` ranges from `-0.487` to `+0.733` depending on `G`-subset, sampling density, and bin count -- never a stable near-zero value |
| 6 | **Chebyshev baseline exponent is stable/well-defined** | | **Contradicted** | | At `G=[3,5,8,12,20,32]` (full pilot range): `alpha=+0.109` (weak, R^2=0.031). At `G=[8,20,32]` (the exact subset used for every Phase 2C ablation): `alpha=-0.402`, CI=`[-0.555,-0.237]`, R^2=0.288 -- a **significant, well-fit, sign-flipped** result from the same basis, same physical setup, differing only in which `G` values are included in the fit. This instability is itself the central finding: unlike local bases (which converge to a stable, theory-matching value once in the asymptotic regime), Chebyshev's fitted exponent has no such stable value |
| 7 | Chebyshev ablation: init scheme (Task 1) | | | **No effect** | `init_xavier`: `alpha=0.173`, CI=`[-0.564,0.643]` (includes 0) -- moves off the negative baseline toward null, doesn't reverse it to significant positive |
| 8 | Chebyshev ablation: learning rate (Task 1) | | | **No effect** | `lr_low` (3e-4 vs 1e-3): `alpha=-0.039`, CI=`[-0.325,0.181]` (includes 0) -- also moves toward null, not a significant effect either direction |
| 9 | Chebyshev ablation: training budget (Task 1) | | | **No effect** | `budget_long` (1500 vs 500 steps): `alpha=0.157`, CI=`[-0.155,0.506]` (includes 0) -- null, matches init/lr's pattern |
| 10 | Chebyshev ablation: collocation density (Task 1) | **Supported, decisively** | | | `collocation_high` (`n_interior=2048`, 4.0x baseline sampling density): `alpha=0.733`, CI=`[0.273,1.238]`, R^2=0.344 -- reverses the negative baseline to significant positive |
| 11 | Chebyshev ablation: domain size (Task 1) | **Supported, decisively** | | | `domain_half` (domain cropped to half-extent, 4.06x baseline sampling density given the same `n_interior=512`): `alpha=0.520`, CI=`[0.259,0.795]`, R^2=0.356 -- reverses the negative baseline to significant positive, matching `collocation_high`'s effect and magnitude |
| 12 | **Sampling density (points per unit domain area) is the dominant factor controlling Chebyshev's exponent** | **Supported, decisively** | | | `collocation_high` and `domain_half` achieve near-identical density multipliers (4.00x and 4.06x baseline, via two structurally different mechanisms) and are the *only two* of five ablated factors producing a significant, well-fit, positive result -- both flipping the sign from the baseline's significant negative value. Every non-density-changing factor (init, lr, budget) stays null |
| 13 | Mechanism B (estimator bandwidth): direction is suppressive (finer bins move alpha toward/past 1, away from very negative) | **Supported, directionally; not monotonic** | | | Full 3-`G` fit: `n_bins=5: alpha=-0.205` (R^2=0.571) `-> 10: -0.487` (R^2=0.429) `-> 20: -0.374` (R^2=0.230) `-> 50: -0.031` (R^2=0.000) `-> 100: +0.370` (R^2=0.043). Net movement from `n_bins=5` to `100` is from confidently negative toward positive, matching the derived direction, but the `n_bins=10` dip is non-monotonic and the `n_bins>=50` results are too noisy (R^2<0.05) to call a clean crossing |
| 14 | Mechanism C (output-field) is separable from Mechanism A via `ell_c^field` vs `ell_c^param` | **Supported** | | | On the *identical* 9 trained models: `ell_c^param` fit `alpha=-0.402`, CI=`[-0.555,-0.237]` (significant negative) vs. `ell_c^field` fit `alpha=0.135`, CI=`[0.011,0.295]` (barely significant positive, R^2=0.168) -- the two measures disagree even in **sign**, on the same models. This is real divergence, not noise around a shared value |
| 15 | A6 (regular intra-support decay) | | **Contradicted** | | Both B-spline and Chebyshev decay curves are non-monotonic (dip then rise at large distance) -- `docs/BSPLINE_DIAGNOSTIC.md`, `docs/THEOREM_ASSUMPTION_AUDIT.md` |
| 16 | PDE-independence of Chebyshev's positive-scaling mechanism, direction | **Supported** | | | Positive in both AP (`+0.109`, full range) and FK (`+0.678`) |
| 17 | PDE-independence of Chebyshev's positive-scaling mechanism, magnitude | | **Contradicted** | | AP/FK differ ~6x in fitted alpha and in fit quality (R^2 `0.031` vs `0.693`) |
| 18 | Sampling-density mechanism (row 12) is PDE-independent | | | **Untested (session scope gap)** | The collocation-density/domain-size ablation was run on AP only; not repeated on FK. This is the one concrete, flagged gap in this session's evidence -- see `docs/PHASE2C_COMPLETION_REPORT.md` |
| 19 | Local vs. global basis separability (headline claim) | | | **Resolved differently than expected** | The original CI-overlap finding (Phase 2A) stands, but rows 6-14 explain *why*: Chebyshev's "scaling" is not the same phenomenon as local-basis geometric scaling (Theorem 1) -- it is an unstable, sampling-density-driven, `G`-subset-sensitive artifact riding on a basis with no compact-support mechanism (Theorem 2, still structurally true). The two were never going to be cleanly CI-separable because they are not the same kind of effect being measured on the same footing |

## Summary of what changed between the Phase 2C prompt's framing and the final evidence

The prompt asked "why does Chebyshev exhibit statistically significant
positive scaling despite lacking compact support." The complete answer,
per rows 6-14: **it doesn't, robustly** — the sign and magnitude of
Chebyshev's fitted exponent depends on which `G` values are fit (`+0.109`
full range vs. `-0.402` at the exact 3-point ablation subset) and on
training-time sampling density relative to domain area (density-quadrupling
conditions flip it to `+0.5` to `+0.7`). This instability, plus the clean
divergence between `ell_c^param` and `ell_c^field` on identical models, is
itself consistent with Theorem 2's structural claim: there is no
locality-controlled mechanism forcing a stable exponent for Chebyshev, so
what gets measured is sensitive to incidental training/estimator
conditions rather than reflecting a real geometric law.
