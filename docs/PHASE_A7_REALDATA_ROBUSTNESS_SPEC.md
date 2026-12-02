# Phase A7 -- Real-Data Invisibility Robustness Spec

**Status: pre-registered, not yet run.** Same discipline as
`docs/PHASE_A6_CLOSURE_SPEC.md`: lock the variables and the accept/reject
numbers before running anything, so the result is judged against a
criterion fixed in advance.

**Why this file exists.** `docs/CLAIM_LEDGER.md` row **G5** ("Real
optical-data forgery achieves partial invisibility, AUROC 0.926->0.89")
is currently a **single instance**: `section_a4` in
`scripts/phaseA_nullspace_synthetic.py` evaluates exactly one
(frequency, recording) pair and returns on the first one it finds data
and a checkpoint for. G4 already went from single-instance to a
noise-stable result (`docs/PHASE_A6_CLOSURE_SPEC.md` Item 1,
`results/g4_seed_geometry_sweep/report.md`); G5 has not had the same
treatment. This spec does for the real-data leg what that did for the
synthetic one.

**Metric change, and why**: `section_a4` currently reports only
localization AUROC. `docs/NULLSPACE_THEORY.md` Section 6 already flags
AUROC as "a poor *summary*" of the synthetic result (rank-based, distorted
by wave-focus geometry) and identifies the mean-based in-patch-residual
ratios as the robust statement. The same critique applies here, so this
spec adds mean-based ratios -- but **not** the naive in-lesion-vs-
background version this spec first drafted (see the correction below):
that version conflates *spatial localization within one tampered map*
with *invisibility relative to the true, untampered recording*, which are
different questions and must not share a name. The corrected definitions
are in the "Observation model" section immediately below, fixed before
any run per the same discipline as everything else in this spec.

---

## Two findings that shape this spec's design (checked before writing the
independent variables, not after)

**Finding 1 (recording choice within a frequency is dead).**
`section_a4`'s only use of the real recording is `ny, nx =
rec.mask.shape` -- no other property of the chosen recording (its
measured voltage, its own activation map, its own tissue mask VALUES --
only the shape) enters the computation at all. Checked directly: **every
recording at every one of the 4 frequencies shares an identical mask
shape, (150, 300)** (10/13/11/12 recordings at 2/4/8/16 Hz respectively).
Consequence: which real recording is chosen within a frequency
contributes zero independent variation.

**Finding 2, more consequential (there is no real recording/tissue axis
at all -- "frequency" was also a dead axis, and "~4 checkpoints" was a
false premise).** Checked `configs/train_mlp_pinn.yaml` (the training
config every one of `configs/optical_evaluation{,_stable_4hz,_8hz,
_16hz}.yaml` points to for `models[0]`, the model `section_a4` actually
uses): `dataset.data_dir: data/generated`, `tissue_type: homogeneous` --
**purely synthetic**, never real optical data. All four eval configs
load the SAME checkpoint file (`results/checkpoints/
mlp_pinn_ap_homogeneous_final.pt`) via `load_trained_model`, which
reconstructs `domain`/`D_value`/`params` from that same synthetic
training config every time. Nothing in `section_a4`'s computation
differs by frequency for this model: same weights, same domain, same
`D_value`, same grid shape. **There is one checkpoint, not four** -- the
premise of a "frequency = independently-trained real-tissue checkpoint"
axis was wrong, corrected here before writing anything around it.
(ChebyKAN, not used by `section_a4`, does differ slightly between 2Hz's
non-stable variant and the other three's stable variant -- a stability
fix, not real generality; not a substitute, see the conversation record.)

**Consequence for this spec's design, per the user's explicit decision**:
the real recording/tissue axis is **dropped from this paper's scope**,
not patched around. `section_a4`'s construction has no mechanism to vary
by real tissue as currently written -- the model never sees real data at
training time, and at evaluation time only a recording's grid shape is
used, never its actual measured values or its real tissue mask's boolean
values (which exist, `rec.mask`, and could in principle carry real
per-recording geometric variation if used -- but using them is a code
change to `section_a4`'s construction, flagged as a possible future item
below, not pursued in this pass). This spec proceeds **seed-only**: the
one genuine, executable source of variation is training-noise, via newly
trained model instances (below).

This is reported explicitly, not smoothed over, per this project's own
rule against overstating a sweep's real degrees of freedom (the same rule
`results/phase4_optical/report.md` already applied to its own "n=92 is
really 8 instances" caveat) -- here the correction goes one step further:
not "the true n is smaller," but "the axis does not exist as built."

---

## Observation model: the real-data invisibility statistic, defined precisely

**The honest constraint this spec must respect**: on real optical data
there is no ground-truth `D`. G4's synthetic `ratio_forgery` is well-posed
only because a genuinely separate *clean* reference twin exists, fit to a
TRUE ischemic field under a KNOWN true `D` -- `floor_in` in that
computation is that clean twin's own residual, at a matched ring, not a
region borrowed from the tampered map itself. On real data there is no
second, true-`D` twin to play that role -- there is exactly one trained
model per frequency, and any "clean" reference must be constructed from
it.

**What this spec's first draft got wrong (fixed here, before any run)**:
its `ratio_forgery = in-lesion / out-of-lesion, BOTH under the tampered
map` compares two *regions of the same tampered evaluation* -- it answers
"does the residual concentrate spatially," not "does the forgery look
like the untampered recording." Those are different statistics and the
first draft's naming conflated them with G4's.

**The corrected statistic.** `section_a4`'s own `adapter =
_CoAdjustedLesionAdapter(loaded.model, cx, cy, radius, width,
suppression_factor)` reduces to a pure pass-through of `loaded.model`
when `suppression_factor=1.0` (`suppression_field` becomes identically
`1.0`, so `V_out = V * 1.0 = V`) -- i.e. the EXISTING adapter class, with
one different constructor argument, already IS the genuinely untampered,
"true recording" reference. No new model code is needed, only a second
call with `suppression_factor=1.0`.

Define, all evaluated at the SAME sampled points (the existing
`is_lesion`-masked point cloud), all using `monodomain_residual`
unchanged:

- **`true_score`** = mean squared residual of the PASS-THROUGH adapter
  (`suppression_factor=1.0`, i.e. the real, unmodified recording) under
  `D_naive` (the model's own homogeneous, trained-under `D_value` --
  there is no other candidate "true" `D` for real tissue in this
  framework). This is the genuine "nothing was tampered with" baseline.
- **`naive_score`** = mean squared residual of the LESIONED adapter
  (existing `suppression_factor`, e.g. 0.3) under `D_naive` (unchanged,
  naive attacker claims nothing about `D`).
- **`forgery_score`** = mean squared residual of the LESIONED adapter
  under `D_claim` (the gauge-optimal co-adjusted claim, found exactly as
  `section_a4` already does -- minimizing in-lesion residual over the
  existing 12-point sweep; the search objective is unchanged, only what
  gets REPORTED and GATED on changes).

All three restricted to the same `is_lesion`-masked points (the
lesion's own location -- the question is "does the residual HERE look
tampered," which is what a defender who suspects tampering would
actually ask; a whole-domain average would dilute the effect with
far-field points the lesion's `D`-claim barely touches).

**The statistics this spec actually gates on**:

- **`invisibility_ratio = forgery_score / true_score`** -- THE real-data
  analog of G4's `ratio_forgery`, now correctly defined against the true,
  untampered recording rather than a same-map background region. 1.0 =
  perfectly invisible (indistinguishable from the real recording);
  larger = more detectable.
- **`naive_detectability_ratio = naive_score / true_score`** -- the
  positive control: confirms the detector CAN see an uncoordinated tamper
  relative to the same true baseline `invisibility_ratio` is judged
  against. Expected >> 1.
- **`ratio_drop = naive_score / forgery_score`** -- unchanged from the
  first draft; this one never needed a true-`D` baseline (it is a paired
  comparison of two `D`-claims on the identical tampered state) and
  remains valid as originally defined.

The old in-lesion-vs-background quantity is **kept, renamed, and
demoted**: `localization_contrast = mean(resid(D_claim)[is_lesion]) /
mean(resid(D_claim)[~is_lesion])`, reported as a secondary spatial
diagnostic (does residual concentrate at the lesion within its own map),
explicitly NOT used to define or gate invisibility.

---

## Item 1 -- Seed sweep (training-noise stability -- the sole axis for this pass)

### Question
Does the partial-invisibility finding (naive AUROC 0.926, forgery AUROC
~0.89, at 2Hz) hold, in the `invisibility_ratio`/`ratio_drop` sense
defined above, across independently-trained instances of the MLP-PINN
checkpoint `section_a4` uses -- i.e. is it training-noise-stable, not an
artifact of the one specific weight initialization the existing G5 number
came from?

### Locked
- `_CoAdjustedLesionAdapter`, the gauge search (`claimed_D` fraction swept
  over `np.linspace(0.02, 1.0, 12)`, minimizing mean in-lesion squared
  residual), and the naive construction (`D_naive` = homogeneous, true
  `D_value`), unchanged from `section_a4`.
- Real domain fixed: 2Hz (the one frequency the existing G5 result
  already validates) -- not swept, per Finding 2 above (no other
  frequency would add independent information for this model).
- Lesion config fixed at the existing default
  (`configs/physbdd_cardiac.yaml` `phase4.real_data.synthetic_lesion`:
  `radius_frac=0.15`, `center=[0.5,0.5]`, `suppression_factor=0.3`).
- **Training recipe for the new seed variants**: identical to
  `configs/train_mlp_pinn.yaml` in every field (`data/generated`,
  `tissue_type: homogeneous`, `hidden_dims=(128,128,128,128)`,
  `max_epochs_adam=3000`, `max_iters_lbfgs=150`, `lr=1e-3`) -- **only
  `seed` varies**. New checkpoints saved under NEW filenames (e.g.
  `results/checkpoints/mlp_pinn_ap_homogeneous_seed{N}_realdata_
  robustness.pt`) -- **the existing `mlp_pinn_ap_homogeneous_{final,
  latest}.pt` are never touched**, per the user's explicit decision and
  this repo's own "Stable checkpoints, never retrained" rule (the rule
  protects those specific files; new, separately-named files for a new
  test do not violate it).

### Independent variable
Training seed in `{0, 1, 2, 3, 4, 5}` (n=6). `configs/train_mlp_pinn.yaml`
itself already specifies `seed: 0` -- **seed=0 is the existing Stable
checkpoint, reused directly, not retrained** (matches G4's own convention
of reusing the seed-0 cached instance rather than refitting it). Only
seeds 1-5 (5 new trainings) are new compute.

### New metrics (computed, not currently reported by `section_a4`)
Per the "Observation model" section above, computed once per seed:
- `invisibility_ratio = forgery_score / true_score` -- PRIMARY statistic.
- `naive_detectability_ratio = naive_score / true_score` -- positive
  control.
- `ratio_drop = naive_score / forgery_score` -- paired.
- `localization_contrast` (the first draft's `ratio_forgery`, now
  demoted) -- secondary spatial diagnostic only, not gated on.
- Localization AUROC (naive, forgery) retained alongside, for continuity
  with the existing G5 number.

### Documented scope reduction
n=6, not G4's n=8: retraining a (128,128,128,128)-hidden-dim MLP-PINN for
3000 Adam + 150 L-BFGS steps is materially more expensive per instance
than G4's `FieldTwin` fits, so this locks to this project's own
established `>=5` floor (Phase 5's own "6 (meets the >=5 floor, short of
the '10 ideal')" convention) rather than G4's 8 -- decided now, for
compute reasons, applied before any seed is trained, not adjusted after
seeing results.

### Acceptance criteria (pre-registered, exact thresholds decided now)
Per the user's explicit calibration -- expect **partial**, not full,
invisibility (the real lesion is an off-manifold multiplicative
attenuation, `docs/NULLSPACE_THEORY.md` Section 5.2/PAPER_SKELETON A4
discussion; it cannot fully vanish the way the synthetic on-manifold
construction does). The bar is therefore statistical significance in the
right direction, not a specific effect-size floor:

  - **PASS (partial invisibility, real and significant, noise-stable)**
    if: mean `ratio_drop`'s 95% CI (n=6) has **lower bound > 1.0**
    (co-adjustment produces a real, significant reduction in
    detectability relative to the naive tamper, robust to training noise)
    AND `naive_detectability_ratio`'s 95% CI has **lower bound > 1.0**
    (positive control: the detector genuinely can see the naive tamper
    relative to the true baseline across seeds, so a passing `ratio_drop`
    means something). `invisibility_ratio` itself is reported with its
    own CI as the descriptive "how close to full invisibility" number --
    NOT required to include 1.0 (that would be full, not partial,
    invisibility, and is not expected).
  - **FAIL** if `ratio_drop`'s CI does not clear 1.0, OR the positive
    control fails. Report exactly which condition failed and by how much;
    do not retrain additional seeds or retune the gauge search/lesion
    config to chase a pass (this project's STOP-EVENT rule applies here
    identically).
  - Explicitly NOT the gate: `invisibility_ratio` reaching anywhere near
    1.0, or `ratio_drop` reaching G4's synthetic ~12-24x. A real-data
    `invisibility_ratio` of, say, 3-5x true (clearly still somewhat
    detectable) with a `ratio_drop` CI of, say, [1.5, 4.0] would PASS
    (partial, significant, noise-stable reduction) under this gate -- and
    should be reported as exactly that, not inflated toward the synthetic
    numbers.

### Compute budget
5 new MLP-PINN trainings (seed=0 reused) at the existing recipe's own
budget (3000 Adam + 150 L-BFGS steps, `hidden_dims=(128,128,128,128)`) --
this repo's own module docstring for the equivalent `FieldTwin` fit
(same hidden-dim size, fewer total steps) took well under a minute per
fit in G4; this recipe is longer and adds L-BFGS, so budget order-of-
several-minutes per seed, an estimate to be confirmed at run time, not
assumed. Total: low tens of minutes, not hours.

---

## Item 2 -- Lesion-configuration sweep (synthetic variation on real tissue)

### Question
Does the same partial-invisibility finding hold across different injected
lesion severities/geometries, at one fixed, already-validated frequency
(2Hz)?

### Locked
Same as Item 1, at `frequency=2Hz` only, using the existing seed=0
Stable checkpoint specifically (not any of Item 1's new seed variants --
this item tests generality across attack configuration, holding the
trained model fixed, the reverse of Item 1's design).

### Independent variable
Lesion configuration, varied one factor at a time from the default
(`radius_frac=0.15, center=[0.5,0.5], suppression_factor=0.3`):
  - **Severity**: `suppression_factor` in `{0.1, 0.2, 0.3, 0.5}` (more to
    less attenuating; 0.3 is the existing default/already-measured point).
  - **Geometry**: `radius_frac` in `{0.10, 0.15, 0.20, 0.25}` (0.15 is the
    existing default).

n=4+4=8 cells (7 new, 1 reused from the existing default-config result),
one frequency, no retraining.

### Documented scope reduction
Center position is NOT swept here (unlike G4's geometry sweep) -- the
optical domain's own lesion-placement convention (image center) is kept
fixed to isolate severity and size as the two axes actually relevant to
"how severe/large an attack can this catch," rather than expanding to a
3-axis grid this pass doesn't need.

### Acceptance criteria
Identical gate to Item 1 (`ratio_drop` CI lower>1.0 AND
`naive_detectability_ratio` CI lower>1.0; `invisibility_ratio` reported
descriptively, not gated), computed separately for the severity sub-sweep
(n=4) and the geometry sub-sweep (n=4) -- not pooled, since they vary
different things and a pooled CI would obscure which axis (if either)
breaks the finding.

### Compute budget
8 cells, same per-cell cost as Item 1 -- order of a minute or two total.

---

## Results (PENDING -- fill in after both items run)

**Two-factor design, reported and CI'd SEPARATELY, never pooled**: Item 1
(seed axis, model held fixed's opposite -- model varies, attack config
fixed) and Item 2 (attack-configuration axis, model held fixed at seed=0)
answer different questions -- training-noise stability vs. generality
across attack severity/geometry on one substrate. A reviewer would
correctly reject a single CI mixing seed-variance with
configuration-variance; this table keeps them in separate blocks by
construction, not just by row label.

**Item 1 -- seed axis (n=6, one fixed recording/lesion config)**

| Metric | Gate | Result | Verdict |
|---|---|---|---|
| `invisibility_ratio` mean (95% CI) | reported descriptively, not gated | PENDING | n/a |
| `naive_detectability_ratio` mean (95% CI) | CI lower>1.0 (positive control) | PENDING | PENDING |
| `ratio_drop` mean (95% CI) | CI lower>1.0 | PENDING | PENDING |
| localization AUROC (naive, forgery), per seed | n/a, reported for continuity | PENDING | n/a |
| `localization_contrast` | secondary diagnostic only | PENDING | n/a |

**Item 2 -- attack-configuration axis (n=4+4, one fixed model/seed=0)**

| Sub-sweep | Metric | Gate | Result | Verdict |
|---|---|---|---|---|
| 2a severity (n=4) | `invisibility_ratio` / `naive_detectability_ratio` / `ratio_drop` | same gate as Item 1 | PENDING | PENDING |
| 2b geometry (n=4) | `invisibility_ratio` / `naive_detectability_ratio` / `ratio_drop` | same gate as Item 1 | PENDING | PENDING |

## Decision gate / next action

Once Items 1-2 return: update `docs/CLAIM_LEDGER.md` row G5 with BOTH
verdicts reported separately (not a single combined verdict, and
absolutely not a pooled CI across the two axes) -- e.g. "noise-stable
across n=6 seeds (ratio_drop CI [x,y]); generality across attack
severity/geometry holds/fails on n=4+4 (CIs [..],[..])," not a single
number. If any cell fails the gate, name it and report the number -- an
attack-severity or geometry boundary where partial invisibility breaks
down is itself a legitimate, reportable finding (the recoverable/blind
boundary Section 5 of `docs/NULLSPACE_THEORY.md` already predicts exists
in general), not a defect in this check.

**Explicitly out of scope for this pass, not silently dropped**: real
tissue-to-tissue generality (Findings 1-2 above -- the current
`section_a4` construction has no mechanism to test this; making
`rec.mask`'s real boolean values load-bearing would be a code change to
that construction, and is flagged here as a possible future item, not
pursued without its own separate, explicit decision). Do not expand scope
to a 3-axis lesion grid, retrain additional seeds beyond n=6, or attempt
to retrofit a recording axis into this spec without a separate, explicit
decision.
