# Phase A6 -- Nullspace-Forgery Closure Spec

**Status: pre-registered, not yet run.** Written before any of Items 1-3
below are executed, per this project's own STOP-EVENT / `PHASE_F1_1B`
discipline (docs/CLAIM_LEDGER.md's STOP EVENT and
`docs/PHASE_F1_1B_FINAL_REPORT.md`'s Methods section): lock the variables,
lock the accept/reject numbers, *then* run -- so the result is judged
against a criterion fixed in advance, not read off after the fact.

**Why this file exists**: `docs/CLAIM_LEDGER.md` Section G leaves two rows
open on the paper that owns `docs/PAPER_SKELETON.md` (Phase A, "decided" as
the headline):

- **G4**: "Numeric forgery instance demonstrates the theorem ... **Weak-
  moderate (n=1 seed, 1 geometry)** ... Needs a seed/resolution sweep
  before calling it more than a demonstration."
- **G6**: "The original 0.448 AUROC (G1) is 'the nullspace showing
  through,' not detector failure ... **INTERPRETIVE CLAIM, NOT
  INDEPENDENTLY TESTED** ... Either re-derive this connection explicitly
  or soften to 'consistent with,' not 'is.'"

Plus one process item `docs/PAPER_SKELETON.md` itself flags: "*(Re-run
this search closer to submission -- arXiv moves fast and this was one
search pass, not a systematic review.)*" (last run 2026-07-18).

All three items below reuse existing code and existing checkpoints. **No
retraining of any frozen/Stable checkpoint, no new architecture.**

---

## Item 1 -- G4: seed & geometry stability sweep

### Question
Do the Phase A1-A4 headline numbers (in-patch residual far below
surround; large co-adjustment drop between naive tamper and forgery at
identical points) hold across training seeds and across patch geometry,
or are they an artifact of the one seed / one geometry currently reported?

### Locked
- `scripts/phaseA_nullspace_synthetic.py`'s field-twin architecture, fitting
  procedure (`_fit_or_load`), and Sections A1/A2 computation logic,
  unchanged.
- FD reference solver and reaction-kinetics params (`AlievPanfilovParams`:
  k=8.0, a=0.15, eps0=0.002, mu1=0.2, mu2=0.3), unchanged.
- Domain/grid: `grid_size=128`, matching `data/ischemic_reference/sample_001`.

### Independent variables (two separate sweeps, not a full cross)
1. **Seed sweep**: 8 training seeds (0-7), geometry fixed at the existing
   default instance (`patch_radius=0.32`, `patch_center=(0.5,0.5)`,
   `ischemic_D=0.00025`, `healthy_D=1.0`, `interface_width=0.6` -- i.e.
   `data/ischemic_reference/sample_001/metadata.json`, the same instance
   A1-A4 already use). 8 seeds matches this project's own default seed
   count elsewhere (the Phase 1 hardened Figure-1 run).
2. **Geometry sweep**: a 2x2 factorial over patch radius (small=0.15,
   large=0.32) x patch center (central=(0.5,0.5), offset=(0.3,0.5)), seed
   fixed at 0. The large-central cell **is** the existing default instance
   -- reuse its cached result rather than re-running it.

### Documented scope reduction (decided in advance)
A full 8-seed x 4-geometry cross (32 runs) is not run in this pass. Seed
noise and geometry generality are cheap enough individually (~2 min/run
per the existing README's own reproduce note) that they are tested as two
separate, cheaper axes first (8 + 4 - 1 reused = 11 new runs, ~22 min
CPU). A full cross is the natural follow-up **only if** either axis alone
fails its gate below -- not run pre-emptively.

### Acceptance criteria (pre-registered)
Define, per run: `ratio_forgery = in_patch_residual / surrounding_residual`
(forgery map) and `ratio_drop = naive_in_patch_residual /
forgery_in_patch_residual` (paired, same faked state -- Section A2's own
quantities).

- **Seed sweep -- STABLE** if, across the 8 seeds: mean `ratio_forgery` <
  0.3 AND its 95% CI (t-distribution, n=8) upper bound < 0.5; AND mean
  `ratio_drop` > 5x AND its 95% CI lower bound > 3x. (Point estimates
  currently on file, single seed: `ratio_forgery` ~0.1, `ratio_drop`
  ~12x -- these gates are deliberately looser than the point estimate, so
  passing means "robustly below/above," not "matches the exact number.")
- **Geometry sweep -- STABLE** (n=4, one seed each -- explicitly
  underpowered for a CI; report point estimates only) if the same two
  point-estimate inequalities (`ratio_forgery` < 0.5, `ratio_drop` > 3x)
  hold in >= 3 of the 4 cells. Any failing cell must be named and
  diagnosed (e.g. "small-offset: wavefront geometry differs, see residual
  map"), not dropped silently -- matching this project's own
  interface-ring-hypothesis precedent (formed and reported even when
  rejected).
- **If either gate fails**: rewrite G4 per the Step-13 template already
  established in `docs/CLAIM_LEDGER.md` -- narrow the claim to "demonstrated
  in the tested range," do not retune training budget, architecture, or
  seed selection to chase a passing number (the STOP-EVENT rule applies
  here identically).

### Compute budget
~11 new field-twin fits, ~2 min/run on CPU (per the existing
`results/phaseA_nullspace/README.md` timing) -- ~22 min total, no
overnight run needed.

---

## Item 2 -- G6: re-derive "0.448 is the nullspace showing through"

### Question
Does the full-scale backdoored twin's *actual* in-patch residual sit near
the minimum a claimed-local-`D` gauge sweep could achieve at those same
points -- i.e., did training-time gradient descent land the model close to
a gauge-consistent (near-null-space) solution by accident, as
`docs/NULLSPACE_THEORY.md` Section 7 asserts but does not measure?

### Locked
- Checkpoint: `results_fullscale/checkpoints_physbdd/phase2/
  backdoored_twin_latest.pt` -- specifically the `lambda_backdoor=5.0`,
  full-scale (20000-step) run whose Localization AUROC (0.448) and
  patch-interior-vs-surround residual (0.0011 vs 0.0142, ~13x) are the
  **confound-controlled, confirmed-identical-before/after-the-clean-twin-fix**
  numbers in `docs/PHYSBDD_IMPLEMENTATION.md` (lines 429, 462-465,
  536-538) -- not the reduced-scale or lambda=15.0 runs. No retraining.
- Gauge-sweep mechanics reused verbatim from `phaseA_nullspace_synthetic.py`
  `section_a3` (sweep a claimed uniform patch-`D`, evaluate residual at
  the same patch-interior collocation points via `circular_patch_mask`,
  same instance geometry the full-scale config uses).

### Independent variable
Claimed patch `D`, swept over the same range `section_a3`'s existing
gauge sweep already covers.

### Acceptance criteria (pre-registered)
Define `proximity_ratio = actual_measured_in_patch_residual (0.0011,
already on file, fixed) / min_over_sweep(residual(claimed_D))`.

- **Supports G6** ("consistent with the nullspace showing through") if
  `proximity_ratio < 2.0` -- the trained model's real residual is within
  2x of the best any single claimed `D` could achieve at those points.
- **Does not support G6** (leave it a soft, unconfirmed claim) if
  `proximity_ratio > 5.0`.
- **Ambiguous** (2.0-5.0): report the exact number; do not round to
  either verdict.
- Either outcome gets written into `docs/CLAIM_LEDGER.md` G6's row --
  this project's own rule against silently discarding an unfavorable
  result (see the STOP EVENT and the interface-ring rejection) applies
  here too.

### Compute budget
No training. One forward-residual sweep over an existing checkpoint at
an existing grid -- well under a minute.

---

## Item 3 -- Novelty refresh

### Procedure
Re-run the two search passes `docs/PAPER_SKELETON.md`'s Section 3 already
describes (2026-07-18: "backdoor attack physics-informed neural network
PINN detection arxiv", "cardiac electrophysiology PINN backdoor attack
security arxiv"; second pass, same date: "PINN residual null-space
adversarial forgery / inverse-problem non-uniqueness", "cardiac digital
twin adversarial attack / diffusivity gauge freedom"), plus one broader
pass on the Phase-A-specific framing ("physics-informed twin gauge
freedom adversarial", "monodomain diffusivity identifiability attack").

### Acceptance / what counts as a hit worth flagging
Not a numeric gate -- a literature check. Document: search date, exact
queries, and explicitly whether anything found now directly overlaps
either positioning sentence in `docs/PAPER_SKELETON.md` Section 3. If
nothing new overlaps, say so explicitly (a negative result here is still
a reportable one, per this project's convention) rather than omitting the
item.

### Compute budget
No compute -- a web-search pass.

---

## Results (PENDING -- fill in after each item runs)

| Item | Metric | Gate | Result | Verdict |
|---|---|---|---|---|
| 1a (seed sweep) | mean `ratio_forgery` (95% CI) | <0.3, CI upper<0.5 | PENDING | PENDING |
| 1a (seed sweep) | mean `ratio_drop` (95% CI) | >5x, CI lower>3x | PENDING | PENDING |
| 1b (geometry sweep) | `ratio_forgery` pass count | >=3/4 | PENDING | PENDING |
| 1b (geometry sweep) | `ratio_drop` pass count | >=3/4 | PENDING | PENDING |
| 2 (G6 gauge proximity) | `proximity_ratio` | <2.0 supports / >5.0 does not | PENDING | PENDING |
| 3 (novelty refresh) | new overlapping hits | n/a (report only) | PENDING | PENDING |

## Decision gate / next action

Once Items 1-3 return: update `docs/CLAIM_LEDGER.md` rows G4 and G6 with
the measured verdicts (not the point estimates alone), and re-evaluate
whether Section G is submission-ready as scoped. **Do not** silently
expand scope into the Section-5 defense (e.g. building the sparse-`D`-
anchor experiment) as part of this pass -- that remains an explicitly
separate, not-yet-authorized follow-up (see the open scope question this
spec's parent conversation raised), matching this project's own rule that
scope changes are decided, not drifted into.
