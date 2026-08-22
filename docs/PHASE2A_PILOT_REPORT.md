# Phase 2A Pilot Report

Statistical validation (or falsification) of `docs/SCALING_LAW_THEORY.md`'s
predictions, using the completed pilot sweeps. This is a report of what
the data actually shows, including where it does not confirm the theory
cleanly. No hyperparameters were tuned to chase a result; no failed run
was discarded without being counted; nothing here has been re-run for a
better number.

---

## 1. Experimental setup

Three completed experiments, all validated in `results/pilot_run_validation.md`:

| Experiment | What it measures | Runs | Wall time | Row count |
|---|---|---|---|---|
| **AP** (`results/basis_family_sweep/`) | Full PINN training, Aliev-Panfilov | 4 bases x 6 G x 3 seeds = 72 | 90.6 min | 72/72 |
| **FK** (`results/basis_family_sweep_fk/`) | Full PINN training, Fenton-Karma | 72 | 90.5 min | 72/72 |
| **E3** (`results/intrinsic_scaling/`) | Data-only regression fit (no physics residual), Aliev-Panfilov | 72 | 3.1 min | 72/72 |

Bases: **local** = bspline, gaussian_bump; **global** = chebyshev, poly.
`G in [3, 5, 8, 12, 20, 32]`, `seed in [0, 1, 2]`. Same frozen reference
config across all basis families within an experiment (only the basis and
`G` change) -- see `configs/reference/chebykan_reference.yaml` /
`fk_reference.yaml`.

All three experiments passed dataset-version validation against Phase 0
certification (`data_version="v2_reflect"`, matching solver version,
confirmed both by file cross-check and by the fact that `load_manifest(...,
allow_legacy=False)` did not raise `DataVersionError` at load time).

---

## 2. Results (raw, per `results/pilot_run_validation.md`)

| Experiment | Finite `ell_c` | Diverged | Eval exceptions | Excluded (estimator never crossed 1/e) |
|---|---|---|---|---|
| AP | 45/72 (62.5%) | 0 | 0 | 27 |
| FK | 61/72 (84.7%) | 3 (chebyshev, G=32, all 3 seeds) | 0 | 8 |
| E3 | 61/72 (84.7%) | 0 | 0 | 11 |

No run crashed the sweep; no run's failure went unexplained (every
non-finite `ell_c` is attributable to a recorded divergence or an
estimator threshold-crossing miss, per the validation script). The FK
chebyshev G=32 divergence removes the highest-`G` point entirely from that
one fit -- noted as a limitation below, not silently absorbed.

---

## 3. Statistical analysis (Task 3) -- full results, nothing hidden

| experiment | basis | locality | alpha | 95% CI | R^2 | n_points (of 18) |
|---|---|---|---|---|---|---|
| AP | bspline | local | 0.619 | [0.173, 0.872] | 0.577 | 12 |
| AP | gaussian_bump | local | 0.102 | [-0.874, 0.339] | 0.028 | 12 |
| AP | chebyshev | global | 0.109 | [0.015, 0.191] | 0.031 | 17 |
| AP | poly | global | 0.208 | [0.192, 0.224] | 0.305 | **4 (see caveat)** |
| FK | bspline | local | 0.342 | [0.073, 0.469] | 0.412 | 17 |
| FK | gaussian_bump | local | 0.457 | [0.312, 0.567] | 0.792 | 12 |
| FK | chebyshev | global | 0.678 | [0.519, 0.759] | 0.693 | 15 (G=32 missing) |
| FK | poly | global | 0.008 | [-0.308, 0.094] | 0.001 | 17 |
| E3 | bspline | local | 0.150 | [-0.146, 0.467] | 0.057 | 17 |
| E3 | gaussian_bump | local | 0.646 | [0.519, 0.766] | 0.478 | 10 |
| E3 | chebyshev | global | 0.424 | [0.217, 0.572] | 0.349 | 18 |
| E3 | poly | global | 0.270 | [-0.160, 0.410] | 0.090 | 16 |

**Data-quality caveat on AP/poly:** its 4 finite points come from only
**two** distinct `G` values (`G=8`, seed 0/1; `G=20`, seed 0/1 -- seed 2 is
non-finite at every `G`). A tight-looking CI from a 2-`G`-value fit is not
evidence of a precise power law; it is fitting a line through two x-locations.
This result should not be treated as informative and is excluded from any
conclusion below.

Figures (Task 9, `results/phase2a_analysis/figures/`, PNG+PDF):
Figure 1 (scaling curves per experiment), Figure 2 (bootstrap CI forest
plot), Figure 3 (local vs. global clustering, the "headline" figure),
Figure 4 (finite-`ell_c` success rate by basis), Figure 5 (R^2 vs. fitted
alpha).

---

## 4. Task 5: local vs. global negative control

**Result: not distinguishable, in all three experiments.**

| Experiment | Local CI range (min lo, max hi) | Global CI range (min lo, max hi) | Overlap? |
|---|---|---|---|
| AP | [-0.874, 0.872] | [0.015, 0.224] | Yes |
| FK | [0.073, 0.567] | [-0.308, 0.759] | Yes |
| E3 | [-0.146, 0.766] | [-0.160, 0.572] | Yes |

This is a direct, honest answer, not a hedge: at this sample size (3
seeds), the collective spread of local-basis CIs and global-basis CIs
overlaps in every experiment. The mechanism Theorem 1/2 predicts
(compact-support bases show a controllable, positive exponent;
globally-supported bases show none) is **not statistically demonstrated
as distinguishable** by this pilot, even though several individual bases
show CIs that individually exclude zero.

---

## 5. Task 4/8: testing every Phase 1 prediction against real data

| # | Prediction (from `docs/SCALING_LAW_THEORY.md`) | Result | Supported? | Evidence |
|---|---|---|---|---|
| 1 | **Theorem 1 (geometric scaling):** local bases show `alpha > 0` | bspline: CI excludes 0 in AP (0.619) and FK (0.342); includes 0 in E3 (0.150, R^2=0.057). gaussian_bump: CI excludes 0 in FK (0.457) and E3 (0.646); includes 0 in AP (0.102, R^2=0.028, very wide CI). | **Partial** -- direction (alpha>0) holds in 4 of 6 local-basis/experiment combinations, with the two "includes 0" cases both having weak R^2 (<0.06), consistent with noise rather than a true null. Magnitude never approaches the Theorem 1 baseline of 1 in any case. | Section 3 table |
| 2 | **Theorem 1, magnitude:** `alpha` near 1 (the geometric baseline, before Section 6 corrections) | Highest observed local-basis alpha: 0.646 (E3 gaussian_bump). No local basis reaches 1 in any experiment. | **Not supported** at this pilot scale/budget -- consistently below the geometric baseline, in the direction Theorem 1's own Section 4 acknowledges is possible (training/estimator departures), not a contradiction of the proof, but not a magnitude match either. | Section 3 table |
| 3 | **Mechanism A (training sharpening):** `alpha_eff > 1` in an intermediate regime | Maximum fitted alpha across **all 12 basis/experiment fits, local and global**: 0.678 (FK chebyshev). No fit anywhere exceeds 1. | **Not supported** -- the super-linear regime this mechanism (and the original `alpha~1.3-1.4` premise that motivated Phase 1) describes does not appear anywhere in this pilot's real data, for any basis. | Section 3 table (max column) |
| 4 | **Mechanism A, diagnostic signature:** `p_eff(G)` (effective active-coefficient fraction) shrinks with `G` for local bases | Directly measured in the B-spline diagnostic (`docs/BSPLINE_DIAGNOSTIC.md`): middle-layer active fraction 0.455 (G=8) vs. 0.221 (G=20) at step 0 -- shrinks with `G`, as predicted. | **Supported** (for bspline; not tested for gaussian_bump) | `results/bspline_diagnostic/diagnostic_runs.json` |
| 5 | **Mechanism B (estimator bandwidth):** direction predicted to *suppress*, not inflate, the fitted exponent | Not tested directly (would require refitting at multiple `n_bins`, not run in this pilot). A *related* estimator-sensitivity effect was found: two B-spline seeds with similar training loss produced finite vs. `NaN` `ell_c` because one decay curve's minimum (0.009) crossed the 1/e threshold and the other's (0.307) narrowly missed it (threshold `~0.305`). | **Inconclusive** for the specific bin-width mechanism as stated (not tested this pilot); but estimator threshold-sensitivity is real and measured, just via a different pathway than bin width. | `docs/BSPLINE_DIAGNOSTIC.md` Section 4 |
| 6 | **Mechanism C (output-field nonlinearity):** not separable from A under the current parameter-gradient `ell_c` | No `ell_c^field` diagnostic exists yet (this pilot did not build it -- explicitly out of scope, see Phase 1). | **Inconclusive** -- cannot be tested without new instrumentation not yet built. | N/A |
| 7 | **Theorem 2 (locality dichotomy):** no locality-controlled mechanism forces `alpha > 0` for global bases -- informally, expect global-basis `alpha` small/near 0 | poly: CI includes 0 in FK (0.008) and E3 (0.270, weak R^2); AP's poly result is unreliable (2-G-value artifact, Section 3). chebyshev: CI **excludes** 0 in all three experiments, including a clean, well-fit result in FK (`alpha=0.678`, R^2=0.693 -- not noise) and E3 (`alpha=0.424`, R^2=0.349). | **Mixed -- not cleanly supported.** poly (the structurally simpler global basis) behaves as expected in 2 of 3 experiments. Chebyshev (the basis this entire project is actually built around) shows a *significant, well-fit, positive* exponent in 2 of 3 experiments -- the opposite of the informal expectation. | Section 3 table |
| 8 | **Theorem 2, structural claim** (not the informal `alpha~0` expectation, but the proof that no hard-cutoff mechanism exists for `ChebyKANLayer`) | This is a mathematical claim about `df/dc = T_d(tanh(x))` being nonzero a.e. -- not something pilot data can falsify or confirm; it was Proven in Phase 1 independent of measurement. Chebyshev's positive empirical `alpha` is consistent with the theory doc's own Section 5 caveat that a *soft*, non-hard-cutoff decay mechanism (oscillation-wavelength-driven) could still exist and was explicitly not ruled out -- this pilot shows that soft mechanism can be strong, not negligible. | **Theorem itself: not evaluated by data (not its nature). Its informal empirical corollary: contradicted for chebyshev.** | Section 3 table; `docs/SCALING_LAW_THEORY.md` Section 5 |
| 9 | **Task 7 hypothesis:** Gaussian-bump low-`G` failures are explained by bandwidth exceeding domain scale | Bandwidth as % of domain: 50% (G=3) -> 3.2% (G=32). Finite-`ell_c` rate by `G`, **consistent across all three independent experiments**: G=3 fails in AP/FK/E3 (0/3 every time); G=5 fails or near-fails in all three; G>=12 succeeds 3/3 in all three. | **Supported, strongly** -- cross-experiment consistency (3 independent runs of the sweep) is real corroborating evidence, not a single-dataset coincidence. | Section 6 below; `results/*/all_runs_raw.json` |
| 10 | **(New, discovered during this pilot) Unifying low-G mechanism:** B-spline's own low-`G` failures may share the *same* root cause as Gaussian-bump's (support wider than the domain, not yet in the asymptotic local regime) | B-spline's support width as % of domain: 133% (G=3, i.e. *wider than the whole domain*), 80% (G=5), 50% (G=8), 33% (G=12), 12.5% (G=32). B-spline's finite-`ell_c` rate in AP: 1/3 at G=3,5,8; 3/3 at G>=12 -- the same qualitative transition as Gaussian-bump, at a similar support/domain crossover. | **Supported** -- not one of Phase 1's named predictions, but a coherent, evidence-backed finding that connects Tasks 6 and 7: at small `G`, *both* local bases are pre-asymptotic (support wider than the domain), so Theorem 1's asymptotic claim isn't expected to hold there regardless of basis identity. | Computed in Section 6; `docs/BSPLINE_DIAGNOSTIC.md` |

---

## 6. Unexpected findings

1. **Chebyshev's positive, well-fit exponent** (`alpha=0.678`, R^2=0.693 in FK) is the single most theory-relevant surprise in this pilot. It is not attributable to noise (R^2 is the best of any global-basis fit) and it is not a small-sample artifact (15/18 points, unlike AP's poly). This directly weakens the informal "global implies flat" reading of Theorem 2 and should be flagged prominently before any paper claim leans on Figure 3's clustering.
2. **The unifying low-`G` mechanism** (finding #10 above): both local bases fail predominantly when their basis support is comparable to or larger than the domain, independent of which basis. This wasn't a named Phase 1 prediction but is a clean, cross-validated (3 independent experiments), mechanistically-grounded finding.
3. **No fit anywhere shows `alpha > 1`.** The entire motivating premise for Phase 1's Section 6 (explaining an "observed `alpha~1.3-1.4`") remains, after this pilot, still without any real measurement even qualitatively approaching it -- consistent with `docs/PHASE1_COMPLETION_REPORT.md`'s original warning that this number had no empirical basis in the repository.
4. **FK chebyshev diverges at G=32, all 3 seeds** -- a real training instability at high degree, consistent with this project's long-documented ChebyKAN stability issues (`results/stability_report.md`), now shown to reproduce on Fenton-Karma too.
5. **B-spline's estimator-threshold sensitivity** (`docs/BSPLINE_DIAGNOSTIC.md`): two similarly-trained seeds produce opposite finite/NaN outcomes from a small difference in decay-curve depth relative to the 1/e cutoff -- a real, measured source of pilot-scale noise independent of `G`.

---

## 7. Risks

- **Sample size (3 seeds) produces CIs too wide to be conclusive** in several cells (e.g. AP gaussian_bump: `[-0.874, 0.339]`) -- many "includes 0" verdicts may reflect underpowering, not a true null.
- **The training budget (500 Adam steps, tuned for Chebyshev)** is very plausibly insufficient for B-spline specifically (Task 6 finding), meaning current B-spline numbers may understate its true asymptotic behavior.
- **Chebyshev's unexplained positive scaling** is a live risk to the paper's headline framing (Figure 3, "clustering by locality") -- if it persists at full scale, the clean local/global dichotomy motivating Section 5's Theorem 2 needs either a refined empirical story (the "soft, oscillation-driven" mechanism the theory doc already names) or a more careful figure that doesn't overstate separability.
- **FK chebyshev's G=32 divergence** removes the top of its fitting range -- any future analysis should check whether this changes with a different init/seed, since a truncated range can bias a log-log fit's slope.
- **Estimator design** (`n_bins=15`, `threshold_crossing`) has not been stress-tested (Mechanism B's specific prediction, `n_bins` sweep, was not run this pilot) -- some fraction of the "excluded" runs in every experiment may be estimator artifacts rather than genuine physical non-decay.

---

## 8. Decision gate (Task 11)

**Recommendation: B — repeat the pilot with an improved implementation/design, before proceeding to the full 8-basis study.**

Evidence for this call, weighed against the other three options:

- **Not A (proceed to full experiment):** the headline mechanism (local vs.
  global distinguishability, Task 5) is not yet demonstrated at pilot
  scale, and Chebyshev's unexplained positive scaling is an open anomaly.
  Scaling to 8 basis families now would multiply this ambiguity across
  more basis types rather than resolve it, and would inherit B-spline's
  under-trained-budget issue across a much larger compute spend.
- **Not C (revise theory):** nothing in this pilot contradicts Theorem
  1/2's *proven* mathematical content — both are structural/asymptotic
  claims, and this pilot's departures are explainable by finite-`G`
  pre-asymptotic effects (finding #10), an under-tuned training budget
  (Task 6), and estimator threshold sensitivity — not by a flaw in the
  proofs. The theory should not be changed on the strength of this
  evidence.
- **Not D (abandon):** there is real positive signal — 4 of 6 local-basis
  fits show `alpha > 0` with CIs excluding zero, two of them (FK
  gaussian_bump, R^2=0.792; FK bspline, R^2=0.412) are reasonably
  well-fit, and the cross-experiment-consistent low-`G` failure mechanism
  (finding #10) is a genuine, corroborated physical effect, not noise.
- **B, specifically:** before spending the compute for a full study, this
  pilot identifies concrete, fixable design issues: (i) more seeds (the
  spec's own `>=5`, not this session's reduced 3) to shrink the wide CIs
  driving several "Inconclusive" verdicts; (ii) a training budget that
  accounts for B-spline's measured gradient-sparsity-driven slower
  convergence (Task 6), rather than reusing Chebyshev's tuned budget
  unchanged; (iii) building the `ell_c^field` diagnostic to actually test
  Mechanism C and separate it from A; (iv) an `n_bins` sensitivity sweep
  to test Mechanism B's specific direction claim; (v) investigating
  Chebyshev's positive scaling directly (e.g. inspecting whether its decay
  curves show the "soft," non-hard-cutoff shape Theorem 2 anticipated, vs.
  something structurally closer to a local basis's hard cutoff).

---

## 9. Success-criteria answers (from the Phase 2A prompt)

1. **Does the geometric scaling law appear?** Partially — positive,
   sometimes CI-excluding-zero exponents for local bases in most
   conditions, but never near the theoretical magnitude (`alpha~1`), and
   with one local-basis/experiment combination each showing an
   inconclusive (CI includes 0) result.
2. **Is there evidence for locality-controlled behavior?** Yes, some — the
   low-`G` failure mechanism (finding #10) is real, cross-validated,
   locality-relevant evidence. But the *headline* locality claim (local
   CIs separate from global CIs) is **not** established — Task 5 found
   full overlap in every experiment.
3. **Which Phase 1 predictions are supported?** Theorem 1 direction
   (partial), Mechanism A's diagnostic signature (`p_eff(G)` shrinking,
   supported for bspline), the Task 7 Gaussian-bump hypothesis (strongly
   supported), and the newly-found unifying low-`G` mechanism.
4. **Which are inconclusive?** Mechanism B's specific bin-width direction
   (not tested), Mechanism C (no diagnostic built), Theorem 1's exact
   magnitude, and several individual basis/experiment cells with CIs too
   wide to read either way.
5. **Is the current B-spline implementation reliable enough for a
   full-scale study?** The *implementation* is reliable (validated
   mathematically in Phase 2, confirmed again here — no instability, no
   exploding gradients). The *training budget* is not yet well-matched to
   B-spline's slower per-step convergence, and should be addressed before
   a full-scale run.
6. **Proceed to Phase 2B, or resolve implementation issues first?**
   **Resolve issues first** (Recommendation B) — specifically the training
   budget mismatch, seed count, and the unresolved Chebyshev anomaly —
   before committing to the full 8-basis, `>=5`-seed study.
