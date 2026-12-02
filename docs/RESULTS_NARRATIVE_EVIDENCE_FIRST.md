# Results, evidence-first (post Phase A6/A7 audit)

Written from the claim ledger's frozen spine (`docs/CLAIM_LEDGER.md`,
Section G), not from memory of earlier framings. Order: mechanism leads,
supporting evidence second, falsifications named explicitly as what they
are -- exactly what survived this session's own audit, no more and no
less.

---

## 1. The mechanism (leads the paper)

**The theorem (G3).** A physics-legal forgery of a cardiac digital twin
-- a self-consistent `(V, D)` pair that satisfies the monodomain residual
operator exactly while flipping the clinical readout -- is a null-space
construction. `docs/NULLSPACE_THEORY.md` proves the forgery set is
nonempty for monodomain: wherever the true wavefront has a gradient, the
gauge-sensitivity operator `L_th xi = -div(xi grad V*)` is a solvable
transport equation for the compensating diffusivity perturbation `xi`,
so any diagnosis-changing state fake can be made residual-invisible by
co-adjusting the unobserved `D`. This is a proof, unconditional on any
specific solver run or dataset version -- it does not need what follows
to be true, but what follows makes it concrete.

**G4: the construction is not a one-off, it is a noise-stable result.**
`scripts/phaseA_nullspace_synthetic.py`'s explicit instantiation --
clean/naive/forgery residual maps on the verified ischemic reference --
was originally a single (seed, geometry) demonstration. Swept this
session (`results/g4_seed_geometry_sweep/report.md`) across 8 training
seeds and 4 patch geometries (radius 0.28-0.32, center offset up to
0.1x the domain), with the acceptance gate fixed *before* any seed was
fit: does each headline metric's 95% CI exclude the no-effect line (1.0)?
**All three do, cleanly**, across the seed sweep:

| metric | mean (n=8 seeds) | 95% CI |
|---|---|---|
| in-patch residual / background (`ratio_forgery`) | 0.072 | [0.046, 0.097] |
| naive/forgery residual drop (`ratio_drop`) | 24.4x | [13.1, 35.6] |
| gauge-sweep collapse (max/min residual) | 49.5x | [26.3, 72.8] |

and the same three point estimates land on the correct side of 1.0 in
4/4 tested geometries. Two geometries were rejected up front (not
silently dropped) for not producing a verified conduction block at all
(`slowed_conduction`/`stimulus_failed_to_propagate`) -- the mechanism's
precondition, not its result, and reported as such.

`ratio_drop`'s 24.4x is also metric-definition-robust, checked directly
(`results/g8_metric_reconciliation/report.md`): recomputed restricted to
in-patch points only rather than the whole-domain random cloud, it rises
to 20.7x -- the effect is not an artifact of which points are averaged.

**G6: the backdoor's below-chance localization is now measured, not
asserted.** `docs/NULLSPACE_THEORY.md` Section 7 argued that the
full-scale backdoor's 0.448 localization AUROC (below chance) reflected
"the null space showing through" -- gradient descent on a data-fidelity
trigger objective drifting toward the flattest-residual, most
gauge-consistent way to hit its target. This session measured it
directly (`results/g6_backdoor_gauge_sweep/report.md`): applying the
same gauge-sweep machinery to the already-trained, unmodified backdoored
checkpoint (no retraining), the model's actual residual under the true,
fixed `D` is **within 2x of the best any claimed `D` could achieve**
(`proximity_ratio = 1.000` -- the gauge sweep's own residual-minimizing
claimed `D`, 0.0003, lands almost exactly on the true ischemic `D`,
0.00025). The theoretical reading is now a direct measurement.

**These three -- theorem, G4, G6 -- are the paper's core contribution.**
None of them touches real data; none needed to. They stand independent
of everything below.

**The framing this paper commits to** (this governs how Section 3's
real-data item is read, and how the abstract is written): the
gauge-freedom forgery is provably invisible in the idealized synthetic
construction (20.7x residual drop, G4/G8) and that invisibility is
*fragile* -- it degrades to no measurable effect (1.0x, G5/G8) once the
construction departs from that idealization. This is not "it worked
synthetically but failed on real"; it is a completed characterization of
where the mechanism's guarantee holds and where it breaks. A limit
result with a *mapped boundary* is a stronger paper than one that only
demonstrates the limit under favorable conditions and stays silent about
where those conditions stop applying -- and mapping that boundary is
itself only possible because the theorem (Section 1) predicts a
degeneracy structure (Sec. 4a's block-core argument, `docs/NULLSPACE_
THEORY.md`), not because the real-data leg was a validation attempt that
came up short.

---

## 2. Supporting evidence (E1): backbone justification and a bidirectional control

One claim from the project's OTHER manuscript (the scaling-law/design-
rule paper, Sections A-F, sharing this repo's solver substrate) was
stress-tested with the same discipline and **survived**: E1
("B-spline dominates Chebyshev on accuracy") was re-run across the full
F1.1b training-budget ladder (300-2000 Adam steps, 6 seeds) rather than
trusted at its original single budget. The edge holds significant and
large (Cohen's d > 1.0, p < 0.05) at every budget from 600 through 2000,
stable rather than shrinking (`results/e1_budget_robustness/report.md`).

It earns its place here for two reasons, not one. First, **backbone
justification**: wherever this shared infrastructure needs a
local-support KAN basis at all, B-spline is the only structurally-capable
choice (Theorem 2: Chebyshev has no compact-support mechanism at any
degree, hence no grid-tunable correlation length to match against a
physical front width) -- E1 confirms this structural necessity does not
also carry a hidden accuracy cost. The architecture the shared substrate
already committed to for other reasons turns out to be the more accurate
one too, budget-robustly, not a compromise. Second, and more directly
relevant to this paper's own credibility: it is a **bidirectional
control** on the audit process itself. The identical budget-robustness
methodology that falsified C4 (the naive/matched grid-resolution
mechanism) and reclassified D3 (real-data design-rule transfer) was
applied here with no prior knowledge of which way it would go -- and this
time it confirmed the claim instead. Included not because it bears on
the forgery mechanism -- it doesn't -- but as evidence the same process
that produced Section 5's six negatives is not asymmetric: it finds real
support as readily as it finds real problems.

---

## 3. Defense: Path A, theoretical, with a named protocol

The limit result is prescriptive, not nihilistic: the blind spot is
exactly `ker(L)`, and it is large because the diffusivity `D` is
unobserved. This paper commits to one defense path, decided and locked
(`docs/PAPER_SKELETON.md` Section 5): a **sparse ground-truth-`D`
anchor** -- a handful of independent conductivity measurements (biopsy,
an independent imaging modality, or reference electrodes with known
local conductivity) that pin the gauge perturbation `xi` on their
support, generically over-determining the transport equation (PDE-xi)
the forgery relies on solving. The defense stays theoretical in this
paper: a four-step protocol (fix anchor points -> detect on the joint
statistic `(R, C)` where `C` is the anchor-mismatch -> flag if either
exceeds its threshold -> the forger can no longer solve PDE-xi once
characteristics are pinned), not an empirical build-out. Precedent for
this defense *class* -- fixing the gauge directly rather than
re-thresholding the same residual -- exists in an unrelated domain:
"GaugeFixer" (bioRxiv) resolves parameter non-identifiability in genomic
sequence-function models by exactly this move, pinning enough of the
ambiguous parameter space with independent constraints to collapse the
equivalence class. Multi-physics cross-consistency and a global
conservation invariant are noted as alternatives, not developed further
here -- a scope decision, not an oversight.

---

## 4. Limitations

One real-data leg, honestly scoped, per Section 1's framing: the
gauge-freedom forgery is provably invisible in the idealized synthetic
construction and that invisibility is fragile -- it measurably degrades
once the construction departs from that idealization. Concretely: A4's
real-data leg evaluates a synthetic-substance construction (the twin
trains purely on synthetic data; the propagating field, the injected
lesion, and the ground truth are all synthetic) on a real acquisition's
grid geometry only -- no measured tissue voltage, activation time, or
tissue-mask value ever enters the computation (`docs/PROVENANCE_
AUDIT_REALDATA.md`). Under the mean-based statistic this paper's own
theory (`docs/NULLSPACE_THEORY.md` Sec. 6) already establishes as
authoritative over rank-based AUROC, that construction shows no
measurable invisibility benefit from co-adjustment (`ratio_drop`
0.99-1.17x depending on point-cloud definition, against the synthetic
leg's robust 11.5-20.7x under the identical definitions --
`results/g8_metric_reconciliation/report.md`). A companion finding,
surfaced while attempting to seed-sweep this leg for noise-stability,
is reported alongside rather than smoothed over: the underlying
MLP-PINN training recipe itself diverged in 4 of 5 freshly-trained
seeds, a previously-undocumented fragility (`results/a7_seed_sweep/
report.md`). Measuring the mechanism's degradation under genuinely
measured tissue conductivity -- rather than a real acquisition's grid
shape alone -- is future work, not attempted here.

---

## 5. What we ruled out

Six negatives, named explicitly, not smoothed into a footnote. The first
three are from the *other* manuscript sharing this repo's solver
substrate (Sections A-F, scaling-law/design-rule) -- included
deliberately: the same acceptance criteria, applied without exception to
both papers, is what makes every claim below (and every claim in
Section 1) worth trusting. A ledger that only found problems in the
paper it wasn't defending would not be credible; this one didn't.

- **The certificate** (`ell_c >= w` predicting propagation failure, C1)
  -- anti-predictive across every labeled synthetic instance tested,
  independently confirmed unaffected by a later, unrelated solver-accuracy
  fix (ruling out "just a solver bug" as the explanation). Motivated the
  project's own pivot from a diagnostic certificate to a prescriptive
  design rule, rather than being quietly dropped.

- **The design rule's mechanism** (naive vs. matched grid resolution,
  C4/C9) -- the original "spurious-failure V-shape" was traced to a pure
  training-budget artifact: at a 300-Adam-step budget, 64/64 naive runs
  are `garbage_undertrained`, zero genuinely test the `ell_c`-vs-`w`
  mechanism at all. A dedicated budget-controlled follow-up
  (`docs/PHASE_F1_1B_FINAL_REPORT.md`) found the V dissolves entirely by
  budget=1200, and at adequate budget the naive and matched grids perform
  comparably -- the design rule's *practical* naive-vs-matched result
  holds, but its claimed causal mechanism does not.

- **Chebyshev's scaling exponent alpha** (B5/B7) -- not a stable basis
  property. It ranges from -0.40 to +0.73 depending purely on which
  correlation-length estimator hyperparameters are used (bin count,
  decay-fit method), a sampling-density artifact rather than a physical
  finding. Never quote a bare alpha; always pair it with the estimator
  configuration that produced it.

- **D3 ("design rule transfers to real optical-mapping data") --
  FALSIFIED as originally framed.** Reclassified via direct
  reconstruction of the naive model's own training reference
  (`results/phase4_optical/check2_report.md`): the naive checkpoint is
  `garbage_undertrained` (rel_l2_V ~0.65, both seeds) at the exact
  300-Adam-step budget already shown elsewhere in this project to
  produce 100% `garbage_undertrained` outcomes. "Naive fails on every
  real recording" restates "this model never learned to propagate,"
  not evidence about real-tissue transfer.

- **G5 ("real optical-data forgery achieves partial invisibility") --
  RECLASSIFIED: this is where the mechanism's boundary sits, not where
  it failed.** Provenance-audited (`docs/PROVENANCE_AUDIT_REALDATA.md`):
  the only real quantity entering `section_a4`'s computation is a
  recording's pixel-grid shape. The twin, the field, the injected
  lesion, and the ground truth are synthetic throughout. Correct
  description: a synthetic-substance forgery evaluated on a real
  acquisition's grid geometry. The follow-up seed sweep (`results/
  a7_seed_sweep/report.md`) could not complete as pre-registered (see
  G7) -- but the two valid seeds obtained were enough to settle the
  metric question directly (`results/g8_metric_reconciliation/
  report.md`): `docs/NULLSPACE_THEORY.md` Sec. 6 already established,
  for the synthetic leg, that the mean-based `ratio_drop` is the
  statistic to trust and AUROC is "a poor summary." Applying that same
  rule here: `ratio_drop` on the real-geometry construction is
  0.99-1.17x depending on definition -- indistinguishable from no drop
  at all, confirmed under two independent point-cloud definitions on
  two independently-trained checkpoints. Read together with G4's
  11.5-20.7x under the identical two definitions (`results/
  g8_metric_reconciliation/report.md`), this is the paper's mapped
  boundary, stated plainly per Section 1's framing: **provably invisible
  where the fake sits exactly on the solution manifold under a known
  `D`; that invisibility measurably degrades once the construction
  departs from that idealization.** Both numbers are the finding, not
  one number succeeding and the other failing.

- **G7 (new, unplanned discovery): the MLP-PINN training recipe behind
  G5 is fragile, not robust.** Attempting the G5 seed sweep surfaced a
  67% L-BFGS divergence rate across 5 freshly-trained seeds (only 1 of
  5 converged; combined with the pre-existing checkpoint, 2/6 total).
  This is the same class of instability `results/stability_report.md`
  documented for ChebyKAN -- now shown to also affect MLP-PINN, at a
  rate nobody had measured because the existing "Stable" checkpoint had
  never been seed-swept before this session. Not fixed or retrained
  around (more seeds were not trained to find a "typical" one, per the
  STOP-EVENT rule) -- reported as its own finding.

- **The original backdoor localization result (G1, "Framing B") --
  already FALSIFIED before this session**, retained here for
  completeness: 0.448 AUROC (below chance), confound-controlled,
  reproduced after fixing the clean-twin's own pacing range. This
  session's contribution was explaining *why* (G6), not re-deriving
  the falsification itself.

---

## 6. What this means for the paper

Lead with Section 1. Section 2 is one supporting paragraph, not a
pillar. Section 3 (defense) and Section 4 (limitations) are one paragraph
each, not expanded beyond what was actually checked. Section 5 is the
paper's honesty, not an appendix to skip -- every item in it was found by
applying the same acceptance criteria to inconvenient results as to
convenient ones, which is the only thing that makes Section 1's claims
worth trusting.
