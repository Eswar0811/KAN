# CLM-KAN Claim Ledger

Master scientific claim audit. Built from: (1) direct reading this session of
`results/phase3_design_rule/`, `results/certificate_investigation/`,
`results/certificate_auroc/`, `docs/PHASE2B_MECHANISM_REPORT.md`,
`docs/PHASE2C_COMPLETION_REPORT.md`, `src/evaluation/solver_crosscheck.py`;
(2) three parallel research passes over every remaining report named in the
audit prompt; (3) this session's own new experiments (Phase 0 provenance,
Phase 6 ablations A/B/C, Phase 4 FEM-gate re-run, Phase 1 Figure-1
hardening). Where a row depends on the Figure-1 hardening run
(`scripts/run_f1_hardened_figure1.py`, still running as this is written),
it is marked **PENDING** and will be updated when that finishes.

**Important structural finding, first**: `docs/PAPER_SKELETON.md` is not a
skeleton for the KAN scaling-law/design-rule work at all — its entire
content is the claim structure for a *different* paper, the PhysBDD-Cardiac
nullspace-forgery/security work (Section G below). The scaling-law/design-
rule paper (Sections A-F) has **no dedicated paper-skeleton document** in
this repo. Treat Sections A-F and Section G as two separate manuscripts
with a shared solver substrate (Section H), not one paper.

Status vocabulary (per the audit spec): SUPPORTED / PARTIALLY SUPPORTED /
NEEDS MORE EVIDENCE / CONTRADICTED / FALSIFIED / NOT TESTED.

**Frozen as the spine for the Section G write-up (this session, Phase A6/A7
closure).** Section G's rows are now current through: E1 budget-robustness
confirmation, D3 reclassification (garbage_undertrained, not design-rule
transfer), G4 seed/geometry sweep (noise-stable), G6 measured (not
asserted), G5 provenance-audit reclassification (synthetic-substance
construction on a real acquisition's grid geometry, not real-tissue
validation — `docs/PROVENANCE_AUDIT_REALDATA.md`) AND its seed-sweep
follow-up (n=2 valid of 6 attempted — cannot be evaluated as
pre-registered, report descriptively not as a passed gate), G7 (new: a
previously-undocumented MLP-PINN training-fragility finding, discovered
as a side effect of the G5 seed sweep — 67% L-BFGS divergence rate),
H6 near-miss + repo-wide grep (clean), G8 metric reconciliation (closed --
confirms the synthetic/real gap is real, not a `ratio_drop` definition
artifact; also confirms G4's swept numbers hold under both definitions).
Write from these rows, not from memory of earlier framings
(`docs/PAPER_SKELETON.md`'s pre-audit passes, superseded in place with
correction notes, not deleted; manuscript-order draft assembled in
`docs/RESULTS_NARRATIVE_EVIDENCE_FIRST.md`). The write-up order this
spine supports: theorem (G3) -> G4 -> G6 leading; E1 supporting
(backbone justification + bidirectional control); defense (Path A);
limitations (G5 + G7, one paragraph, framed as a mapped boundary per
G8 -- not a synthetic success and a real-data failure); "what we ruled
out" (C1, C4/C9, B5/B7, D3, G5, G7 -- six negatives, spanning both
manuscripts on purpose).

---

## A. Theory (KAN scaling-law paper)

| ID | Claim | Evidence | Supporting | Contradicting | Status | Strength | Action |
|---|---|---|---|---|---|---|---|
| A1 | Theorem 1 order bound: `ell_c(G)=O(L/G)` | `SCALING_LAW_THEORY.md` §4, disjoint-support set argument | Unconditional proof (A1-A4) | none | **SUPPORTED** | Strong (proof) | None — keep as-is |
| A2 | Theorem 1 exact prefactor `Theta(L/G)`, factor `(p+1)`, conditional on A6 | Same §4, conditional on regular intra-support decay | none independent | `THEOREM_ASSUMPTION_AUDIT.md`, `BSPLINE_DIAGNOSTIC.md`: A6 empirically violated (decay curves dip then rise) | **CONTRADICTED** | Strong (direct measurement) | Re-word to drop the exact-prefactor claim; keep only the order bound (A1) |
| A3 | Theorem 2: no locality-controlled mechanism for a basis whose support doesn't shrink with G (structural, PDE-general) | `SCALING_LAW_THEORY.md` §5 | Proof; unrevised by any later doc | none | **SUPPORTED** | Strong (proof) | None |
| A4 | Corollary: ChebyKANLayer has full, G-independent support at every degree | Code inspection (`T_d(tanh(x))`) | Direct code fact | none | **SUPPORTED** | Strong | None |
| A5 | "ChebyKAN will measure `alpha=0`" | — | — | Theory doc itself: **explicitly NOT claimed** (§8 audit table) | **NOT A CLAIM — avoid attributing it** | N/A | Correct any manuscript text that implies this was predicted |
| A6 | Implicit "asymptotic support regime" precondition for A1/A2 to apply | `THEOREM_ASSUMPTION_AUDIT.md` | — | Violated for a large fraction of tested `G` (e.g. B-spline support=133% of domain at G=3); materially drives the Phase 2A headline exponent | **CONTRADICTED as an implicit default** | Strong | Manuscript must state the regime explicitly per basis, not assume it |
| A7 | Threshold-crossing `ell_c` estimator (A4-in-audit-numbering) is reliable as specified | `THEOREM_ASSUMPTION_AUDIT.md`, `BSPLINE_DIAGNOSTIC.md` | Used consistently everywhere | Matched-seed case: final loss 0.050 vs 0.068 → finite vs NaN `ell_c`, purely from a 0.009 vs 0.307-vs-0.305-threshold coincidence | **PARTIALLY SUPPORTED (fragile)** | Moderate | Methodological — report sensitivity, don't over-trust point estimates near the threshold |

## B. Mechanism (Phase 2A/2B/2C + this session's Ablations A/B)

| ID | Claim | Evidence | Supporting | Contradicting | Status | Strength | Action |
|---|---|---|---|---|---|---|---|
| B1 | Mechanism A: more training moves the fitted exponent toward the theoretical baseline | Phase 2B budget-extension experiment | B-spline 500→1500 steps: alpha null→0.635, rel_L2 2-3x better, uniformly | none | **SUPPORTED** | Strong (direct before/after, same seeds) | None |
| B2 | Mechanism B: coarser bins bias alpha flatter (direction only) | Phase 2C Task 3, `THEORY_VALIDATION_MATRIX` row 13 | Net movement n_bins 5→100 matches predicted direction | Not cleanly monotonic (n_bins=10 dips further negative); n_bins≥50 too noisy (R²<0.05) | **PARTIALLY SUPPORTED** | Moderate | Report direction only, not a clean function |
| B3 | Mechanism C: parameter-space vs field-space `ell_c` are separable | Phase 2B/2C Task 4, same 9 trained models | Built `ell_c^field`, distinct from `ell_c^param` | They disagree even in **sign** (-0.402 vs +0.135) | **SUPPORTED (separable), but this weakens B7/B-basis stability, not just "separable"** | Strong | Report both; do not quote a single alpha per model |
| B4 | Theorem 1 empirically confirmed for local (compact-support) bases, given asymptotic regime + adequate training | Phase 2B, two independent bases | Gaussian-bump (alpha=0.959, CI spans 1); B-spline (alpha=0.635, CI spans 1) | none | **SUPPORTED** | Strong (2 independent bases, controlled) | None |
| B5 | Chebyshev shows a stable "positive scaling" / accuracy tradeoff | Phase 2A pilot (alpha≈+0.109 to +0.678 depending on framing) | — | Phase 2C Task 1: alpha ranges from -0.402 (significant) to +0.733 (significant) depending purely on which `G`-subset and collocation density is used | **FALSIFIED as a stable basis property** | Strong (5-condition ablation) | Rewrite: "Chebyshev's apparent scaling is a sampling-density artifact, not a mechanism" (see Step 13 rewrite below) |
| B6 | D-awareness: does the correlation-length probe seeing true local D cause `ell_c` to track physical front width `w` across heterogeneity? | This session, Ablation A (`results/d_awareness_ablation/`) | — | Neither D-aware (Spearman rho=-0.37) nor D-blind (rho=0.26) tracked `w` cleanly, n=6 log-spaced D-bins, 1 checkpoint | **NOT SUPPORTED** (not yet strong enough evidence to call FALSIFIED — small n, single checkpoint) | Weak-moderate | Needs more evidence: repeat on ≥3 checkpoints/seeds before drawing a mechanism conclusion either way |
| B7 | A single "alpha" is a stable, estimator-independent property of a trained basis | Implicit in every alpha-quoting report | — | This session, Ablation B (`results/estimator_robustness/`): B-spline's own alpha flips sign across `n_bins` (5→100); `method=exponential` gives alpha=10.99 (wildly unstable) | **CONTRADICTED** | Strong (systematic 3-axis sweep) | Never quote a bare alpha; always pair with (basis, `n_bins`, method, `n_points`) |
| B8 | Decay-curve anomaly (cosine-similarity dips then rises at large distance, both bases) | `THEOREM_ASSUMPTION_AUDIT.md`, `BSPLINE_DIAGNOSTIC.md` | Observed in both B-spline and Chebyshev | — | **NOT TESTED (unexplained, explicitly flagged, not diagnosed)** | N/A | Open item — do not claim a mechanism for it either way |
| B9 | Sampling-density mechanism (B5) generalizes across PDEs | `THEORY_VALIDATION_MATRIX` row 18 | — | Explicitly untested — ablation ran on AP only | **NOT TESTED** | N/A | Explicit scope gap; do not claim PDE-general without running on FK |

## C. Design Rule (Phase 3 + Phase 1 hardening — **PENDING** where noted)

| ID | Claim | Evidence | Supporting | Contradicting | Status | Strength | Action |
|---|---|---|---|---|---|---|---|
| C1 | Certificate `ell_c>=w` predicts genuine ischemic block | Stage 15 AUROC harness + `certificate_investigation` + `reference_solver_revision` | — | Anti-predictive across 13 labeled instances; traced to FD grid under-resolving `w` (cells_per_front<1); **and, independently, unchanged by the later boundary-condition solver fix** ("certificate's core failure to discriminate is unchanged by the solver correction" — the discrimination failure is not the reflect/edge bug) | **REFINED / FALSIFIED as a direct predictor** | Strong (two independent negative checks, different root causes ruled in/out) | Rewrite per Step 13 (below); motivated the pivot to a prescriptive design rule, not a dead end |
| C2 | Prescriptive design rule (pick G so `ell_c≈w`) reduces spurious false-block rate vs a fixed naive G | **Phase 1 hardened re-run, complete** (`results/f1_figure1_hardened/report.md`), 8 D∈[0.1,1.0] log-spaced × 8 seeds × grid_size=128 | Naive fbr non-overlapping-CI above matched at **every one of 8 D points** (naive 0.66-1.00 vs matched 0.00-0.23) | See C4 — naive's fbr is ~constant/near-1 regardless of D because it never trains, not because of a D-dependent mechanism | **SUPPORTED as an empirical, practical finding; NOT supported as evidence of the intended mechanism** | Strong for "matched beats naive" as a fact; the *reason* is now known to be different from what was claimed (see C4) | Keep the practical result; rewrite the causal story per C4/Step 13 |
| C3 | Design rule preserves genuine-block capture (~82%) | Phase 1 hardened re-run, 8 seeds, both radii | matched capture 0.813 [0.791,0.832] (n=8) — **matches the pilot's 0.823, does not degrade** | r=0.4 still not a verified genuine block (unchanged from pilot) | **SUPPORTED** | Strong (n=8 seeds, stable vs pilot) | None — this specific claim holds up at power |
| C4 | The naive V-shape (fbr vs D) is caused by `ell_c` vs `w` mismatch (the mechanism, not a confound) | **Phase 1 hardened re-run, decisive** | none | **CONTRADICTED, decisively.** Taxonomy: **all 64/64 naive runs, at every D and every seed, are `garbage_undertrained` (rel_l2_V>0.3) — zero `coherent_stall` cases exist anywhere.** The mechanism plot (fbr vs `\|log(ell_c/w)\|`) cannot even be computed for naive (no qualifying rows) and returns `rho=NaN` for matched (its qualifying rows all have fbr=0, no variance to correlate). Naive's "V" is not a V once undertraining is accounted for — it is uniformly ~1.0 because **G=3 never trains, at any D, at this 300-Adam-step budget**, full stop. | **FALSIFIED as originally framed** | Strong (n=64, zero exceptions, clean taxonomy) | Rewrite per Step 13 below — this is a training-budget confound, not the certificate mechanism. Per the audit's own rule, do not silently increase the training budget to rescue this claim; that would need to be its own explicitly-flagged, separate, documented experiment |
| C5 | CFL instability, not the design rule, explains some naive failures | Phase 1 hardened re-run, adaptive-dt comparison at both CFL-violating D (0.72, 1.0) | — | Naive fbr=1.000 under BOTH default and CFL-adapted dt at both D — **CFL is cleanly ruled out**, consistent with C4 (it's undertraining, not numerics) | **CONTRADICTED as an explanation (correctly ruled out)** | Strong (matched default vs adapted dt, same seeds) | None — CFL is not the story either; reinforces C4 |
| C6 | Front-arrival-time L2 (continuous metric) corroborates the binary false-block result, FD and FEM oracle | Phase 1 hardened re-run | Matched dramatically better than naive (FD: 0.48 vs 5.51; FEM: 0.50 vs 5.52, non-overlapping CIs); FD-oracle and FEM-oracle correlate almost perfectly (Spearman rho=0.999, p<0.001, n=73) | Same underlying caveat as C2/C4 — likely reflects "naive never trained" more than a resolution-matching mechanism | **SUPPORTED as a metric that corroborates the binary result; same causal caveat as C2** | Strong statistically, same interpretive caveat | Report the correlation (genuinely valuable — validates FEM-oracle as a substitute for the quiescent-frame-broken FD/FEM gate, see H3) separately from the mechanism claim |
| C7 | The design rule's `G_matched` pick is not knife-edge on its calibration thresholds | This session, Ablation C (`results/calibration_threshold_sensitivity/`) | `G_matched=8` stable across 100% (30/30) of a `(rel_l2_threshold, fbr_threshold)` neighborhood | — | **SUPPORTED** | Strong (full-grid re-derivation from cached data) | None |

## D. Real Validation (Phase 4 + this session's FEM-gate work)

| ID | Claim | Evidence | Supporting | Contradicting | Status | Strength | Action |
|---|---|---|---|---|---|---|---|
| D1 | FEM-FD crosscheck gate (`rel_l2<0.05`, 6 certified + 1 disqualified case) | `results/solver_crosscheck/report.md` | 6/6 certified pass, 1/1 disqualified fails as expected — "no drift" | This session: **every one of the 7 `rel_l2` values is exactly 0.0**, traced to a quiescent-final-frame (near-zero-denominator) artifact in `rel_l2()`, not real field agreement | **CONTRADICTED at the metric level; block-classification-only is trustworthy** | Strong (code-level root cause + confirmed on 5 new cases) | Fix `crosscheck()` to compare at a computed mid-activation frame, not the final one (flagged, not fixed — separate task, own blast radius on the frozen registry) |
| D2 | FEM-FD gate at Phase 4's own (D, r) values | This session, `scripts/run_phase4_fem_gate.py` | Block-classification agreement 5/5 | Quantitative `rel_l2<0.05` fails (mid-frame check) at D=0.3, D=0.1, and both ischemic radii — only D=1.0 is solid | **CONTRADICTED except at D=1.0** | Strong (direct re-run, mid-activation diagnostic) | Do not cite Phase 4's FEM-gate "pass" as quantitative field agreement below D=1.0 |
| D3 | Design rule transfers to real optical-mapping data | `results/phase4_optical/report.md` | Naive fbr 1.000 vs matched 0.000, pooled over 4 frequencies | **Step-1 Check 2, decisive**: `scripts/check2_phase4_reclassify.py` reclassifies the exact 4 checkpoints (`results/phase4_optical/models/*.pt`) against their OWN training reference using `taxonomize_v2` — naive (G=3) is **`garbage_undertrained`, both seeds** (rel_l2_V 0.653/0.658, >2x the 0.3 threshold), matched (G=8) is `successful_propagation` (rel_l2_V 0.046/0.047). Naive never learned to propagate at all (300-Adam-step budget, the same budget C4/C8/C9 already showed is 100% `garbage_undertrained` for G=3 in the synthetic sweep) — this is that same confound, not new real-tissue evidence. Also self-flagged: n=92 is really 8 independent model-frequency instances; no physical-unit calibration (`pixel_size_mm: null`); matched's predicted field is spatially uniform, doesn't reproduce real texture | **FALSIFIED as a design-rule-transfer claim; the underlying pass/fail split is real but explained by training convergence, not grid-resolution matching** | Strong (quantitative reclassification, zero new training) | Rewrite per `results/phase4_optical/check2_report.md`'s Step-13 template — do not cite D3 as evidence of design-rule transfer; a real transfer test needs both grid choices retrained at a budget-controlled, converged regime (>=1200 Adam steps per F1.1b) before comparing on real data |
| D4 | Phase 4 optical inherits the FEM-FD gate from Phase 3 | `results/phase4_realdata/report.md`, verbatim: "by inheritance ... not re-verified from scratch" | — | Per D2 above, Phase 3's own homogeneous instances were **not actually gated by anything** until this session's re-run — the inheritance claim rested on nothing until now, and even now only D=1.0 is quantitatively solid | **NEEDS MORE EVIDENCE (partially remedied by D2)** | Weak → improving | Re-run the optical config's exact D values, not just the homogeneous stand-ins |
| D5 | EDGAR/MICCAI real-data validations support the twin's structural fidelity | `results/phase4_realdata/report.md` | Self-labeled: EDGAR "transfer-robustness indicator, not validated inverse accuracy" (discards 20.1% variance in 3D→2D projection); MICCAI geometry/topology only, voxel spacing "unrecoverable," mesh scale "heuristic guess" | — | **PARTIALLY SUPPORTED, weak by the sources' own admission** | Weak | Report exactly the self-imposed caveats, do not upgrade |

## E. Architecture Comparison (Phase 5, basis-family AP/FK, grid sweep, stability)

| ID | Claim | Evidence | Supporting | Contradicting | Status | Strength | Action |
|---|---|---|---|---|---|---|---|
| E1 | Chebyshev vs B-spline show an accuracy/controllability tradeoff | Phase 5 surrogate comparison; **Step-1 Check 1 budget-ladder confirmation** (`results/e1_budget_robustness/report.md`) | Structural half (Chebyshev has no compact-support mechanism at any degree) is SUPPORTED — that's Theorem 2. **Empirical half is budget-robust, not an artifact**: re-ran bspline(G=20) vs chebyshev(G=12) checkpointed across [300,600,900,1200,1500,2000] Adam steps, 6 seeds, same reference — B-spline's edge holds at every budget >=600 (p<0.05, d>1.0 throughout; d=3.05/1.88/3.64/3.53 at 900/1200/1500/2000) and is stable (not narrowing) from 1500->2000 (mean diff 0.0570->0.0575, n=6->5, one bspline seed diverged past step 1500). **Seed-0 divergence, characterized** (`results/e1_budget_robustness/report.md`): a mild event (loss~0.033, ~9x its own recent minimum at step 1737), NOT the catastrophic ChebyKAN blowup in `results/stability_report.md` (loss~8e4, grad_norm~2e11) — but under the SAME mitigated config (`init_scheme=small`, `output_bound=(1.2,-0.1)`, `grad_clip=5.0`) that report's own "recommended" config already diverged under at a nearby step (1514, Chebyshev/Adam+L-BFGS, vs this run's 1737, bspline/Adam-only) — consistent with a shared, basis-general long-horizon divergence risk under this loss (the Aliev-Panfilov reaction-kinetics singularity), not a Chebyshev-specific defect; worth a dedicated follow-up. Worst-case sensitivity: keeping the seed via last-observation-carried-forward (its own pre-divergence value, 0.1234) rather than dropping it gives n=6, mean_diff=0.0578, p=0.0002, d=3.96 — slightly STRONGER, since this seed was performing above-average before failing; only an artificially punitive floor (charging it bspline's worst-ever value, from an unrelated undertrained regime) erases the edge (d=-0.14) — reported as a bound with no evidentiary basis, not a real risk to the claim. Only at budget=300 (both families still deep in undertrained territory, rel_L2 ~0.5-0.6) does the comparison transiently reverse — an undertrained-regime artifact, not evidence against the claim at any adequate budget. 1500-step numbers reproduce Phase 5's original report exactly (0.1388/0.1958/d=3.642), confirming the re-run is a faithful replication, not a different setup | none surviving at budget>=600 | **SUPPORTED, pre-registered gate cleared** (empirical half); structural half SUPPORTED | Strong — this is the one Phase-5-style architecture claim that survived a budget-robustness check, unlike C4/C8/D3 | Keep both halves; the empirical accuracy comparison can now be cited as budget-robust, not single-budget-only |
| E2 | The scaling-law finding generalizes across PDEs (AP vs FK agree) | `basis_family_sweep{,_fk}/report.md` | Direction (local bases positive alpha) holds in both | Chebyshev and poly **flip which side of CI-vs-0 they land on** between AP and FK; gaussian_bump flips from inconsistent-with-theory (AP) to consistent (FK); only bspline/gaussian_bump's CI-overlap check passes, chebyshev/poly's fails | **CONTRADICTED (they differ, reported honestly per Step 10)** | Moderate (3 seeds each, pilot scope) | Report as a PDE-dependence finding, not a generalization success |
| E3 | The Chebyshev sampling-density mechanism (B5/B9) is PDE-general | `THEORY_VALIDATION_MATRIX` row 18 | — | Never tested on FK | **NOT TESTED** | N/A | Explicit gap |
| E4 | ChebyKAN is stable to train at the budgets other reports rely on | `results/stability_report.md`, `configs/reference/chebykan_reference.yaml` | **Mostly resolved, one gap remains**: divergence at step 1514 (found in `stability_report.md`) was 14 steps into the L-BFGS phase; `chebykan_reference.yaml`'s header comment identifies L-BFGS specifically (not Adam) as the culprit and switches to `optimizer.type=adam_only` (`n_lbfgs_steps=0`) — the config every downstream report (grid_sweep, basis_family_sweep, phase5) actually uses, so the specific failure mode `stability_report.md` found does not directly apply to them | The same comment also claims "re-validated Adam-only at 2000 steps ... stable throughout, loss=0.0031" — **no report, log, or JSON with this number exists anywhere on disk** (searched `results/` and `docs/`); it is asserted only in a YAML comment | **PARTIALLY SUPPORTED** (the mitigation itself is real and consistently applied; the specific confirmatory number is unverified) | Moderate | Re-run the Adam-only, 2000-step confirmation once and save it as an artifact — cheap, closes a real (if narrow) gap |
| E5 | ChebyKAN degree sweep supports a "recommended degree=12" | `results/grid_sweep/report.md` | Only degree=12 was actually run (3 seeds); H1-H4 all return "null" because <2/3 planned degrees exist | Self-labeled "starting point... not a final paper number" | **NEEDS MORE EVIDENCE** | Weak (1 degree, self-flagged) | Do not cite "degree=12 recommended" as a swept result |
| E6 | Chebyshev's 5-factor ablation (init/lr/collocation/domain/budget) has an interpreted verdict | `results/chebyshev_ablation/{summary.json,report.md}` | Raw numbers match Phase 2C's own account exactly (collocation + domain flip the sign) | — | **RESOLVED this session** — wrote `results/chebyshev_ablation/report.md` from the existing JSON, no new experiments | — | Closed |

## F. Robustness (this session's Phase 6 ablations)

| ID | Claim | Evidence | Status | Action |
|---|---|---|---|---|
| F1 | = B6 (D-awareness) | — | **NOT SUPPORTED** | see B6 |
| F2 | = B7 (estimator-independent alpha) | — | **CONTRADICTED** | see B7 |
| F3 | Design-rule threshold choice (`G_matched`) is not knife-edge | Ablation C | **SUPPORTED** | see C7 |

## G. Security / Nullspace-Forgery paper (separate manuscript — owns `PAPER_SKELETON.md`)

| ID | Claim | Evidence | Supporting | Contradicting | Status | Strength | Action |
|---|---|---|---|---|---|---|---|
| G1 | Physics-residual localization detects a training-time backdoor ("Framing B") | Phase 2/3/4 backdoor experiments, full scale | — | Localization AUROC 0.448 (**below chance**), reproduced after a confound fix; interface-ring hypothesis explicitly formed and **rejected**; adaptive-attacker stealth also failed its gate (ASR flat 0.39-0.41 despite 5x training and a lambda sweep to 15.0) | **FALSIFIED — project's own verbatim verdict: "Framing B ... is closed"** | Strong (multiple independent checks, confound-controlled) | Honest negative result — already correctly not the paper's headline (see G3) |
| G2 | Physics-consistency detector distinguishes a triggered input (D4, distinct from localization) | Same experiments | AUROC 0.78-0.80, scale-stable, confound-independent | Explicitly "not a complete backdoor-detection story" | **SUPPORTED, narrow scope** | Moderate-strong | Report as the one surviving positive finding from the closed framing, scoped correctly |
| G3 | Physics-legal forgery set is nonempty for the monodomain equation (nullspace theorem) | `docs/NULLSPACE_THEORY.md` §3-4 | Constructive proof, linearized operator argument, independent of any specific FD/FEM run or dataset version (confirmed: no dependency on the solver-accuracy findings) | none | **SUPPORTED** | Strong (proof) | None — this is the paper's actual headline, correctly so |
| G4 | Numeric forgery instance demonstrates the theorem (block-core degeneracy, invisibility boundary) | `results/phaseA_nullspace/`; **Step-2 G4 sweep, `results/g4_seed_geometry_sweep/report.md`** | 8-seed sweep (geometry fixed, sample_001): all three headline metrics' 95% CI excludes the no-effect line (1.0) — ratio_forgery mean=0.072, CI=[0.046,0.097] (<1, suppression real); ratio_drop mean=24.4, CI=[13.1,35.6] (>1, real drop); gauge_collapse mean=49.5, CI=[26.3,72.8] (>1, real collapse); `diagnosis_flipped=True` in all 8/8 seeds. 4-geometry sweep (radius/center varied, each pre-screened for a verified `conduction_block` — 2 candidate geometries rejected as `slowed_conduction`/`stimulus_failed_to_propagate` before landing on 4 valid ones), one seed each: same three point estimates all on the correct side of 1.0 in 4/4 geometries (ratio_forgery 0.075-0.109, ratio_drop 9.3-11.6, gauge_collapse 21.3-24.9) | none | **SUPPORTED, noise-stable across seeds; consistent across the tested geometry range** | Strong (pre-registered CI-exclusion gate, cleared on all 3 metrics x 8 seeds) for the seed claim; moderate (n=4, point estimates only, explicitly underpowered for a CI) for the geometry-generality claim | Cite as a noise-stable result, not a single-instance demonstration; geometry claim should stay scoped to "consistent across the tested range" (radius 0.28-0.32, center offset up to 0.1L), not "any geometry" |
| G5 | ~~Real optical-data forgery achieves partial invisibility~~ **RECLASSIFIED, and metric-reconciled: no measurable invisibility benefit on the real-geometry construction** (AUROC 0.926→0.89 stands, but is not the metric that bears the claim — see G8) | `results/phaseA_nullspace/README.md` A4; provenance audit, `docs/PROVENANCE_AUDIT_REALDATA.md`; seed sweep, `results/a7_seed_sweep/report.md`; **metric reconciliation, this session** | Audit traced every quantity `section_a4` uses: only `rec.mask.shape` is real, everything else synthetic. Seed sweep: n=2 valid of 6 (see G7). **Metric reconciliation (G8) is decisive**: `ratio_drop` computed under BOTH the whole-domain definition (G4's original) and the in-lesion-restricted definition gives 0.99x and 1.17x respectively — statistically indistinguishable from 1.0 (no drop) either way. The AUROC-based "partial invisibility" (0.926->0.89) does not survive switching to the mean-based statistic this project's own `docs/NULLSPACE_THEORY.md` §6 already established as the one to trust over AUROC | The original "partial invisibility" framing itself, under the metric this project's own prior work says is authoritative | **CONTRADICTED, decisively** (not "partial" — no measurable effect by the trusted metric) | Strong (two independent metric definitions agree, both near 1.0, on two independently-trained checkpoints) | Real data is a clean negative-result limitations paragraph: co-adjustment shows no measurable invisibility benefit on real-tissue geometry by the metric this project trusts, contrasted explicitly with G4's large, metric-robust synthetic effect |
| G8 | `ratio_drop`'s whole-domain vs. in-lesion-restricted definitions give the same qualitative answer for both constructions (metric choice does not drive the synthetic/real difference) | `scripts/g8_metric_reconciliation.py`, `results/g8_metric_reconciliation/report.md` | Synthetic (G4, seed=0): whole-domain 11.55x, in-patch-restricted 20.70x (both large). Real-geometry (A7, seeds 0 and 5): whole-domain 0.99x/0.99x, in-lesion-restricted 1.16x/1.16x (both ~1, i.e. no effect) | none | **SUPPORTED** — the synthetic/real gap is real, not a metric artifact | Strong (both definitions checked, both directions, both constructions, saved as a reproducible artifact) | None — closed |
| G7 | (New finding, this session) MLP-PINN's training recipe (`configs/train_mlp_pinn.yaml`) is robustly stable across seeds | `results/a7_seed_sweep/report.md` | — | **4 of 5 freshly-trained seeds diverged to NaN during L-BFGS** (67% divergence rate) — the SAME class of instability `results/stability_report.md` documented, but that report characterized it as ChebyKAN-specific (MLP-PINN's own recipe has no `BoundedOutputWrapper`/`init_scheme=small` mitigation applied). The existing "Stable" MLP-PINN checkpoint (seed=0) is, on this evidence, a survivor of a fragile recipe, not a routinely-reproducible result | **CONTRADICTED — previously undocumented, discovered as a side effect of the G5 seed sweep** | Strong (5 independent training attempts, consistent failure mode, NaN is unambiguous) | Flag prominently; do NOT retrain additional seeds to find a "typical" one (STOP-EVENT rule) or silently mitigate — this is itself a reportable finding about a checkpoint the whole project's optical-mapping evaluation depends on |
| G6 | The original 0.448 AUROC (G1) is "the nullspace showing through," not detector failure | `docs/NULLSPACE_THEORY.md` §7; **Step-3 measurement, `results/g6_backdoor_gauge_sweep/report.md`** | Applied Phase A's own gauge-sweep machinery (`gauge_residual_sweep`/`residual_at_points`, unmodified) to the already-trained full-scale backdoored twin (`results_fullscale/checkpoints_physbdd/phase2/backdoored_twin_latest.pt`, no retraining) at the true trigger pacing (p*=1.4) and true patch D: `proximity_ratio = actual_inpatch_residual / gauge_sweep_min = 0.000902/0.000902 = 1.000` — the sweep's own residual-minimizing claimed D (0.0003) lands almost exactly on the true ischemic D (0.00025), and the model's actual residual under the true (fixed) D already achieves the gauge sweep's minimum. Independently reproduced the doc's own patch-vs-surround numbers too (in-patch 0.0009 vs surround 0.0113, ~12.5x — matches the reported 0.0011/0.0142/~13x within a different point sample) | none | **SUPPORTED — measured, not asserted** (cleared the pre-registered gate: proximity_ratio<2.0) | Strong (direct measurement on the exact checkpoint the original 0.448/13x numbers came from, zero new training) | Cite as measured: the backdoored twin already sits as close to the residual null space as its fixed D allows, exactly the reading NULLSPACE_THEORY §7 argued qualitatively |

## H. Solver Substrate (shared infrastructure, both papers depend on it)

| ID | Claim | Evidence | Status | Action |
|---|---|---|---|---|
| H1 | `mode="reflect"`, convergence order ≥1.9 | `tests/test_solver_convergence.py`, `results/reference_solver_revision/` | **SUPPORTED** (order 2.02, permanent regression gate) | None (this session's Phase 0) |
| H2 | Invalid v1 datasets were regenerated after the fix | File timestamps, `INVALIDATED.md`, git tag | **SUPPORTED** | None |
| H3 | FEM-FD gate `rel_l2<0.05` is a real, discriminating quantitative check | `src/evaluation/solver_crosscheck.py` | **CONTRADICTED** — see D1/D2 | Fix the metric before citing it quantitatively |
| H4 | DATA_VERSION/hash/tag/lockfile give full provenance | `results/artifact_registry.json`, git tags | **SUPPORTED for the tagged commit; CONTRADICTED/stale after it** (34 untracked files including most of Phases 2-6) | Commit the tree or re-run the registry writer before calling current figures provenance-complete |
| H5 | The boundary-condition fix (order 0.99→2.02) explains the certificate's discrimination failure (C1) | `results/reference_solver_revision/comparison_old_vs_new.md` | **CONTRADICTED — explicitly**: "the certificate's core failure to discriminate ... is unchanged by the solver correction" | Rules out "just a solver bug" as C1's explanation; reinforces that C1's cause is the independent grid-resolution/front-width mismatch, not this bug |
| H6 | Near-miss (this session, G4 sweep): `json.dump(..., default=str)` silently stringified `numpy.bool_` acceptance-gate values ("True"/"False" as strings). Every non-empty Python string is truthy, so `all(gate.values())` would have read as PASS regardless of the real value — a gate that could not fail, silently | `scripts/g4_seed_geometry_sweep.py`'s first run (crashed on a downstream `KeyError` before the corrupted gate was ever consumed — caught by accident, not by design) | **CAUGHT this time, by an unrelated crash; the underlying defensive-typing gap was real** | Fixed: `excludes_no_effect()` now casts to plain `bool(...)` before the value ever reaches `json.dump`. General lesson for this repo's own pattern (`json.dump(..., default=str)` used repeatedly across scripts to handle numpy/nan): any BOOLEAN gate/verdict value must be explicitly cast to native Python `bool` before serialization — `default=str` masks the type mismatch instead of erroring, so a stringified gate fails silently, not loudly. **Repo-wide grep run this session** (43 files use `default=str`; narrowed to 16 that also `json.load` their own cached output back, the actual risk shape): checked every candidate boolean-gate field (`certificate_pass` — `src/diagnostics/certificate.py:77`, `"pass": bool(summary_ratio >= 1.0)`; `block_verified` — `src/generators/ischemic_patch.py:227`, `bool(block_verified)`; `reject_at_0.05` — `run_phase5_surrogate_comparison.py:357`, `bool(adj_clipped < 0.05)`; `diverged` — always `x is not None`, already plain Python) — **all already explicitly cast to native `bool` at the source, no other instance found**. This session's G4 script was the one gap, now fixed; the established codebase's own pattern was already careful about this |

---

## Step 2/3: Weakened claims — repairable (methodological) vs. scientific

| Claim | Weakness found | A: Methodological or B: Scientific? | Reasoning |
|---|---|---|---|
| C1 — certificate predicts block | Anti-predictive, AND unaffected by the solver fix | **Mixed, leaning B** — resolution-mismatch (A, repairable in principle: ~80x compute to regenerate at adequate resolution, explicitly not done) rules out the *easy* methodological explanation (H5); the remaining failure has no attributed fix — treat as scientific unless someone actually runs the expensive fix | Do not re-run cheaply "hoping" — the honest move already taken (pivot to design rule) is correct |
| Stage-15 AUROC predictor | Same root cause as C1 | Same as above | Same |
| B5 — Chebyshev "tradeoff"/stable exponent | Sampling-density artifact | **A, methodological** — and already fully explained (Phase 2C), not an open question | Already correctly downgraded; rewrite wording only, no new experiments needed |
| B6 — D-awareness mechanism | No support from one probe, n=6, 1 checkpoint | **A, methodological (underpowered), not yet B** | Needs more evidence (more checkpoints/seeds) before calling it scientifically false |
| B7 — estimator-independent alpha | Sign flips across `n_bins`/method | **B, scientific** — this is not a benchmark artifact, it's a property of what "alpha" measures on this basis; no amount of more compute fixes a rank-order sign flip driven by the estimator's own decay-fit method | Report alpha as estimator-conditional, permanently, not as a bug to fix |
| E1 — Chebyshev/B-spline tradeoff | B-spline dominates both axes | **B, scientific** — a real, paired, corrected-significance result, not a training-budget or estimator issue | Accept the falsification; do not re-run hoping for a different degree to flip it without new justification |
| E2 — AP/FK generalization | Chebyshev/poly flip sign between PDEs | **B, scientific for those two bases; A remains open for whether this is basis-specific or budget-specific** (both AP/FK sweeps are "pilot scope," 3 seeds) | Worth one more-seeds confirmatory run before fully committing to "PDE-dependent," but the current 3-seed result should not be hidden either way |
| E4 — ChebyKAN stability | Divergence undocumented at the config later reports rely on | **A, methodological (documentation gap)** | Cheap to close: re-run `scripts/investigate_chebykan_stability.py`'s recommended config at the actual budgets used downstream and confirm it doesn't diverge, or find/cite whatever undocumented change fixed it |
| D1/H3 — FEM gate `rel_l2` | Quiescent-frame artifact | **A, methodological, already root-caused** | Fix is known (compare at mid-activation frame) — just not yet applied to the frozen module |
| G1 — backdoor localization | Below-chance AUROC, reproduced, confound-controlled | **B, scientific — accepted by the project itself** ("Framing B is closed") | Correctly handled already; this is the model example of accepting falsification honestly |

---

## Step 13 rewrites (examples, per the audit's own template)

- INVALID: *"The certificate `ell_c≥w` predicts propagation failure."*
  VALID: *"The investigated certificate did not demonstrate sufficient predictive performance under controlled AUROC evaluation, and this failure persisted independent of a separately-identified and separately-fixed solver accuracy bug — motivating a shift from a diagnostic certificate to a prescriptive design rule."*
- INVALID: *"Chebyshev exhibits an accuracy/controllability tradeoff against local bases."*
  VALID: *"Chebyshev's fitted scaling exponent is a sampling-density-driven artifact rather than a stable basis property (sign flips from -0.40 to +0.73 under a ~4x collocation-density change); in a controlled paired comparison, B-spline dominates Chebyshev on both accuracy and (by construction) controllability."*
- INVALID: *"The scaling exponent alpha equals X."*
  VALID: *"The fitted exponent depends materially on the correlation-length estimator's own hyperparameters (bin count, decay-fit method) and is reported as estimator-conditional, not a universal constant."*
- INVALID: *"A physics-consistency detector localizes a training-time backdoor."*
  VALID: *"Physics-residual localization of a training-time backdoor was tested and falsified (below-chance AUROC, confound-controlled); the same experimental apparatus retains a narrower, scale-stable positive result for trigger-input detection, and separately motivated a structural nullspace-forgery result reported as this line of work's primary contribution."*
- INVALID: *"The naive grid's false-block rate traces a V-shape in D because its correlation length ell_c mismatches the physical front width w — the V is the mechanism's fingerprint."*
  VALID: *"At a 300-Adam-step training budget, the naive grid (G=3) fails to converge (rel_l2_V>0.3) in 64/64 tested runs across the full D range and both training seeds tested — its uniformly-high false-block rate reflects non-convergence, not a resolution-mismatch mechanism. The prescriptive design rule (matched G) still empirically reduces spurious failure and preserves genuine-block capture; the causal story that its benefit comes from correcting an ell_c-vs-w mismatch is not supported by this experiment and should not be asserted without a training-budget-controlled follow-up."*

## STOP EVENT — 2026-08-03, this session

Per the audit's own instruction ("if the results are not as expected, stop
... never change training budget ... to obtain a better outcome"): **F1.1's
mechanism criterion is not just unmet, it is decisively contradicted** (C4,
above) — 64/64 naive runs are untrained garbage, zero `coherent_stall`
cases exist to test the `\|log(ell_c/w)\|` monotonicity claim on. Per
instruction, autonomous progression **stopped here** — Priority 3 (FK
replication) was not started, and will not be, until a human reviews this
finding and decides how to proceed (a properly-justified, separately-run,
explicitly-documented training-budget increase is the obvious next
question, but that is a decision for the user, not something to do
silently to rescue C4).

## Phase F1.1b — Optimization-Budget Study (this session, follow-up), 2026-08-05

Explicitly-authorized, separately-scoped follow-up per the STOP EVENT above:
does more training budget (only variable changed; everything else locked)
produce genuine convergence, and if so, does a `coherent_stall` population
emerge to test the mechanism on? Full report:
`docs/PHASE_F1_1B_FINAL_REPORT.md`, raw data
`results/f1_1b_optimization_budget/`.

**Result: CASE A (STOP), the "mechanism moot" variant.** At 8 D-values × 3
seeds × both grid choices, checkpointed at [300,600,900,1200,1500,2000]
Adam steps + 50 L-BFGS steps: **by budget=1200, both naive (G=3) and
matched (G=8) are 100% `successful_propagation` (0% `garbage_undertrained`)
at every D and every seed.** Zero `coherent_stall` rows exist at ANY tested
budget — the mechanism test cannot be run because there is no "well-trained
but still falsely blocking" population to test it on. One `numerical_instability`
case (D=0.72, matched, seed 1 — L-BFGS diverged 8 steps in), consistent
with this repo's known L-BFGS fragility, not a new finding.

| ID | Claim | Evidence | Status | Action |
|---|---|---|---|---|
| C8 | Naive V-shape is a training-budget artifact (extends C4) | F1.1b, controlled budget-only sweep | **CONFIRMED, decisively** — the V fully dissolves by budget=1200 with every other variable locked | Report as the primary finding of this chapter |
| C9 | The naive/matched grid-resolution choice is the dominant factor behind Figure 1's spurious-failure result | F1.1b | **CONTRADICTED, more consequential than C8 alone**: at adequate budget, naive (G=3) matches matched (G=8) on both spurious-failure avoidance AND genuine-block capture (0.958 vs 0.987 at final budget) in the tested regime (D∈[0.1,1.0], G∈{3,8}). Grid choice is not shown to matter once training is adequate — **does not prove `ell_c`/`w` is irrelevant in general**, only that this experimental design never isolated it from the optimization confound | The design rule's *incremental* benefit over "just train longer" is now an open question, not an established finding |
| C10 | `ell_c` vs `w` mechanism (F1.1/F1.2/F1.3's whole premise) | F1.1b | **NOT SUPPORTED — cannot currently be evaluated** (no qualifying `coherent_stall` data exists at any tested budget) | Do not claim mechanism support or rejection — say "not evaluable with current data," per Step 6's own instruction |
| C11 | Optimization convergence explains the false-block confound | F1.1b | **SUPPORTED, confirmed as dominant** | Report explicitly as a confound, not hidden |

**Theory (Theorem 1/2) is unaffected** — those are proofs about basis
support (Section A), independent of this empirical training-budget finding
about one specific downstream design-rule experiment.

**Decision gate applied**: CASE A → STOP. Priority 3 (FK replication) not
started. Per the user's explicit, twice-confirmed instruction, this session
stops here, kills the keep-awake process, and puts the machine to sleep —
no further autonomous phases.

**Recommended manuscript framing** (Step 13 rewrite): the design-rule
chapter should become **"Design Rule + Optimization Study"**, not lead with
the original Figure 1 as mechanism evidence. See
`docs/PHASE_F1_1B_FINAL_REPORT.md` Section 8 for the full publication-impact
writeup and Section 9 for the properly-scoped next experiment (a
deliberately more severe G/D mismatch, not a re-run of this one) that could
still isolate the mechanism if someone wants to pursue it later.

## Open / pending items before Step 14's final matrix can be completed

1. ~~**Figure 1 hardening** (C2-C6)~~ — **DONE.** See the STOP EVENT above — C4's mechanism claim is falsified as framed; C2/C3/C5/C6's practical/statistical findings hold but inherit C4's causal caveat.
2. ~~E4 (Chebyshev stability documentation gap) and E6 (missing chebyshev_ablation report.md)~~ — **closed this session**: E6 fully (wrote the missing report.md); E4 mostly (identified the real fix — Adam-only, drops L-BFGS — but its own confirmatory "2000 steps, loss=0.0031" number has no artifact on disk; re-running that confirmation once is the one remaining cheap action, deferred, not urgent).
3. B6 (D-awareness) needs a multi-checkpoint repeat before its status can move past "needs more evidence."
4. **FK replication of the hardened design rule (Step 10) — NOT STARTED, blocked by the STOP EVENT above.** Replicating a mechanism claim that just failed on its home PDE is not a productive next step until the mechanism question itself is resolved (does a longer training budget produce real `coherent_stall` cases and, if so, does the monotonicity claim hold then?).
5. Architecture comparison consistency check (Step 11: same metrics/statistics, synthetic vs. real) has not been started as a dedicated pass beyond what's already in D3/D5.
