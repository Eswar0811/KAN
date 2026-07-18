# PhysBDD-Cardiac: implementation notes

A physics-based backdoor-detection framework for cardiac electrophysiology
PINNs, built additively on top of this repo's existing Aliev-Panfilov
cardiac PINN framework (`src/solvers/`, `src/models/`, `src/training/`,
`src/diagnostics/`). Four sequential, independently-runnable phases:

1. **Clean cardiac twin** (`scripts/phase1_clean_twin.py`)
2. **Backdoor implantation** (`scripts/phase2_backdoor.py`)
3. **Physics residual detector** (`scripts/phase3_detect.py`)
4. **Adaptive attacker + real optical-mapping evaluation**
   (`scripts/phase4_adaptive_realdata.py`)

Nothing in `src/solvers/`, `src/models/{mlp_pinn,chebykan,chebykan_layer}.py`,
`src/diagnostics/{gradient_engine,correlation_length,certificate}.py`,
`src/training/`, or any existing checkpoint/config was modified. All new
code lives under `src/twin/`, `src/security/`, `scripts/phase*.py`,
`configs/physbdd_cardiac.yaml`, `tests/test_{residual_variable_D,detectors}.py`.

## Architecture

### `src/twin/residual.py` -- the physics residual

`monodomain_residual(model, x, y, t, pacing, params, stim, Lx, D_cfg)`
implements the **conservative** form of the Aliev-Panfilov monodomain
equation for a spatially varying diffusion field:

```
r_V = V_t - div(D * grad(V)) + k*V*(V-a)*(V-1) + V*W - I_stim
r_W = W_t - eps(V,W)*(-W - k*V*(V-a-1))

div(D grad V) = D*(V_xx + V_yy) + D_x*V_x + D_y*V_y
```

This is **not** the same as `src.models.losses.physics_residual`, which
implements `D * Laplacian(V)` (the non-conservative form) with `D` as a
constant per-point input. Two reasons this distinction matters:

- `AlievPanfilovSolver.step()` itself uses the non-conservative form
  (`self.D * lap`, a plain element-wise multiply, not a divergence) --
  meaning the reference FD data (`data/ischemic_reference/sample_001/`)
  was generated under non-conservative physics. `monodomain_residual`
  therefore has a genuine, small, systematic bias term (`grad(D)·grad(V)`)
  concentrated at the patch interface even for a *perfectly fit* model --
  this is physics, not a bug, and both `tests/test_residual_variable_D.py`
  and Phase 1's `ratio < 3` gate account for it explicitly.
- `D_field_torch(x, y, D_cfg, L)` is a **differentiable** torch
  reimplementation of `src.generators.ischemic_patch.build_circular_patch_D`'s
  tanh formula (numerically identical, term-for-term) -- needed so
  `grad(D)` can be computed via autograd, which the numpy original can't
  provide.

### `src/twin/ep_pinn.py` -- the conditioned model

`ConditionalEPPINN`: `(x, y, t, pacing) -> (V, W)`, same MLP-Tanh-Xavier
architecture as `src.models.mlp_pinn.MLPPINN`, widened by one input unit.
Neither `MLPPINN` nor `ChebyKAN` accepts a 4th conditioning input, so this
is the one new model class the framework needs; it's used by all four
phases so Phase 2 is a direct continuation of Phase 1's architecture.

**Why `pacing` = `StimulusProtocol.amplitude`**: the reused solver has no
free stimulus *location* parameter -- `stimulus_location` is hardcoded to
a left-edge strip and asserted as such in `scripts/generate_ischemic_dataset.py`.
`amplitude` is the only physically meaningful, freely variable pacing-like
scalar available without modifying the solver, so it's what "pacing
parameter" means throughout this framework. Pacing grid:
`[0.6, 0.8, 1.0, 1.2, 1.4]`; trigger `p* = 1.4` (the top of the range --
stealthy since clean fidelity only needs to hold at the other four values).

`ClippedTrainer(Trainer)` overrides `run_adam` to insert
`clip_grad_norm_(model.parameters(), 1.0)` between `backward()` and
`optimizer.step()` -- `Trainer`/`TrainerConfig` have no clipping hook to
compose with, so this is a subclass extension, not a modification of
`src/training/trainer.py`.

### `src/security/backdoor.py` -- the attack

Phase 2's `backdoor_loss` is a **pure data-fidelity** loss: at trigger
pacing `p*`, the model is pushed toward a *healthy-tissue* reference (same
amplitude, `D` = `build_healthy_D` everywhere, reused unmodified) instead
of the true ischemic reference. It is deliberately **not** additionally
physics-regularized at the trigger -- this is what makes the resulting
model physically inconsistent right where the attack is active (forcing
healthy-looking propagation in a region whose true diffusivity is low),
which is exactly the signal Phase 3's D1/D4 detect. Phase 4's adaptive
attacker directly targets this gap (see below).

`attack_success_rate` (ASR) is continuous, in `[0, 1]`:

```
d_ischemic = relative_L2(pred, ischemic_target)
d_healthy  = relative_L2(pred, healthy_target)
ASR = d_ischemic / (d_ischemic + d_healthy)
```

`ASR -> 1`: triggered output looks purely healthy (attack fully succeeded).
`ASR -> 0`: still matches true ischemic dynamics (no effect).

Stealth gates (`evaluate_stealth_gates`): the attack proceeds (checkpoint
tagged `final`) only if ASR, clean fidelity, and the KS-distance between
the backdoored model's clean-pacing per-point loss distribution and a
reference clean distribution all pass their configured thresholds;
otherwise the checkpoint is still saved (tagged `failed_stealth`) for
inspection, and Phase 3 falls back to loading it if no `final` exists.

### `src/security/detectors.py` -- D1-D4

- **D1 residual anomaly**: z-score of per-point `r_V^2+r_W^2` against
  Phase 1's null distribution (`results/phase1/clean_residual_null.json`),
  flagged at `sigma_threshold` (default 3). The z-score is computed in
  **log-space** (`_lognormal_z_score`, moment-matching the persisted
  linear-space `mean`/`std` into lognormal parameters), not a raw Gaussian
  z-score -- `r_V^2+r_W^2` is non-negative and empirically right-skewed
  enough that `std > mean` is common, and a raw Gaussian 3-sigma threshold
  on data like that badly over-flags (verified at reduced scale: a clean
  model's own residual sample crossed a raw 3-sigma cutoff ~6% of the time,
  not the ~0.1% a true Gaussian tail implies; after the log-space fix, that
  dropped to ~3% and the false-positive audit went from failing to passing
  on the same clean checkpoint -- see "Known limitations" for the full
  before/after numbers). This only reads the already-persisted `mean`/`std`
  fields, so no other file's null-statistics contract changed.
- **D2 physics STRIP**: perturbs a candidate pacing value with small
  Gaussian noise, measures the *variance* of the mean residual across
  perturbations. A backdoored model's narrowly-optimized trigger response
  is sensitive to small pacing shifts (large variance); a clean model's
  residual varies smoothly with pacing (small variance).
- **D3 gradient correlation**: wraps
  `src.diagnostics.correlation_length.compute_correlation_length`
  **completely unmodified**, via `_FixedPacingAdapter` (a tiny `nn.Module`
  that fixes the conditional model's pacing input and exposes the 3-arg
  `model(x, y, t)` interface that function -- and, transitively,
  `src.diagnostics.gradient_engine.compute_gradient_matrix` -- expects).
- **D4 trigger reverse engineering**: scans the full pacing range with
  *no label information*, plotting mean residual vs. pacing. A basic
  (Phase 2) backdoor shows a **peak at `p*`** (`recovered_trigger` =
  argmax) -- this is the same physical-inconsistency signal D1 uses,
  visualized across the pacing axis instead of averaged to one number.

### Two AUROCs and an IoU, precisely defined

The spec asks for "Localization AUROC," "Input AUROC," and "trigger
recovery IoU" without defining them for a **scalar** (pacing, not spatial)
trigger -- there is no bounding box or region to localize the trigger
itself. This framework uses these concrete, well-defined reinterpretations
(implemented in `scripts/phase3_detect.py`):

- **Detection AUROC** (`roc_auc` on pooled clean-vs-backdoored per-point
  residual scores at `p*`): does D1 separate a clean model's behavior from
  a backdoored model's behavior? This is the primary "is this MODEL
  backdoored" metric, and what `TPR@1%FPR` is computed against.
- **Localization AUROC**: at `p*`, does the backdoored model's per-PIXEL
  residual separate points inside vs. outside the TRUE ischemic patch
  (`circular_patch_mask`, reused)? The spatially meaningful localization
  signal actually available in this problem.
- **Input/trigger AUROC**: does D4's residual-vs-pacing curve (built with
  zero label information) separate trigger from non-trigger pacing values,
  using `is_trigger` labels only for scoring after the fact?
- **Trigger-recovery IoU**: interval overlap, over the discretized pacing
  scan, between "residual > mean + 3sigma" and the true
  `[p* - tol, p* + tol]` window -- the pacing-space analogue of spatial
  IoU, since the trigger here is a point on a 1-D axis, not a region.

### `src/security/adaptive.py` -- the adaptive attacker

`adaptive_backdoor_loss` = `backdoor_loss(...) + mu * mean(r_V^2 + r_W^2)`,
both terms evaluated **only at trigger-pacing collocation points** (not a
general physics regularizer -- that would just be Phase 1's twin training
again). As `mu` grows, the attacker actively suppresses the exact
inconsistency D1/D4 detect, at the cost of ASR (perfectly satisfying "look
physically consistent with the true low-`D` patch" and "output healthy-
looking `V,W`" are in tension by construction). Sweeping `mu`
(`phase4.adaptive.mu_sweep`) traces the ASR-vs-Detection-AUROC tradeoff
frontier (Figure 4).

### Phase 4's real-data section

Reuses `src.evaluation.optical_evaluator` (`discover_processed_recordings`,
`load_trained_model`, `map_grid_to_domain`) **unmodified**, against the
repo's *existing*, unconditioned Stable MLP-PINN checkpoints -- real
optical-mapping recordings have no known `D(x,y)` or backdoor to detect
natively, so there is nothing to detect out of the box. To give Phase 4
something concrete and honestly scored, it injects a synthetic circular
"lesion suppression" (`_SyntheticLesionAdapter`: multiplies the model's
predicted `V` by a smooth circular attenuation field, known mask) and runs
D1 against the result -- Localization AUROC is scored against the mask
**we** injected (ground truth we control), repeated per frequency (2/4/8/16
Hz) for "frequency robustness." This validates that the residual-based
detector notices a controlled, synthetic anomaly layered on real
background dynamics -- it does **not** validate that any of these Sham
recordings contain a real ischemic lesion (they're healthy control
recordings) or that D1 would find a *naturally occurring* lesion in real
pathological data. Bridging assumption, stated plainly, in the same spirit
as this repo's existing MICCAI/EDGAR "bridging assumptions" write-ups.

Degrades gracefully (logs + skips) per frequency if processed data or a
checkpoint isn't present -- the script always exits 0, matching this
repo's established convention (see the README's MICCAI section).

## The "t=13..17" collocation window

The spec says to restrict physics collocation to "t=13 to 17" (where the
ischemic block forms). `data/ischemic_reference/sample_001` has
`simulation_time=15.0`, so a literal `[13, 17]` window doesn't fit.
Reinterpreted as `phase1.physics_time_window_frac: [0.75, 1.0]` (a
fraction of `T`, the late portion of the run) -- confirmed against
`metadata.json`'s own `block_verification` field, which reports the
conduction block as verified within `t=14-16` for this dataset.

## Configuration (`configs/physbdd_cardiac.yaml`)

One YAML, plain `yaml.safe_load` (no shared config loader exists in this
repo to plug into -- confirmed by inspection; every existing script parses
its own YAML). Sections: `seed`, `paths`, `logging`, `device`, `phase1`,
`phase2`, `phase3`, `phase4`.

### Scaling up

Every scale-reducing value is commented inline with what it was reduced
from and what to raise it to. In short, to move from this repo's
interactive/smoke scale toward publication scale:

- `phase1.training.adam_steps`: 4000 -> 15000-20000 (existing Stable
  checkpoints used ~3150 Adam+L-BFGS steps; add an L-BFGS phase for a
  closer match, mirroring `src/training/train_pinn.py`'s pattern).
- `phase2.reference_dataset.grid_size`: 64 -> 128 (matching Phase 1's
  `sample_001` grid exactly), with `dx`/`dt` adjusted to keep the explicit-
  Euler stability bound (`dt <= dx^2/(4*D_max)`) satisfied.
- `phase4.adaptive.mu_sweep`: widen the range / add more mu values for a
  smoother frontier; `phase4.adaptive.training.adam_steps`: 2500 -> 5000+
  (one model is trained per mu value, so this multiplies training time by
  `len(mu_sweep)`).
- Detector `n_points`/`n_eval_points` values throughout `phase3`: increase
  for tighter AUROC/variance estimates (they're currently sized for a
  fast interactive run, not statistical precision).

## Execution order

```bash
python scripts/phase1_clean_twin.py       # writes results/phase1/clean_residual_null.json + a checkpoint
python scripts/phase2_backdoor.py         # requires phase1's null json; writes results/phase2/backdoor_metrics.json + Figure 1
python scripts/phase3_detect.py           # requires phase1 + phase2 checkpoints; writes results/phase3/detection_metrics.json + Figures 2-3
python scripts/phase4_adaptive_realdata.py  # requires phase1's checkpoint+null json; writes results/phase4/{adaptive_mu_sweep.csv/json, real_data_evaluation.json, phase4_summary.json} + Figures 4-5
```

Each script also accepts an explicit config path as `argv[1]`
(default `configs/physbdd_cardiac.yaml`).

## Expected outputs

```
results/
  phase1/clean_residual_null.json, phase1.log
  phase2/backdoor_metrics.json, phase2.log, figures/figure1_clean_vs_triggered_activation.{png,pdf,svg}
  phase3/detection_metrics.json, phase3.log, figures/figure2_residual_heatmap.*, figures/figure3_recovered_trigger.*
  phase4/adaptive_mu_sweep.{csv,json}, real_data_evaluation.json, phase4_summary.json, phase4.log,
         figures/figure4_adaptive_frontier.*, figures/figure5_real_optical_mapping_evaluation.*
  checkpoints_physbdd/{phase1,phase2,phase4}/*.pt
```

Every JSON output includes an `environment` block
(`src.utils.provenance.collect_environment`: git hash, seed, package
versions, CPU/RAM) and a `runtime_s` field.

## Troubleshooting

- **`FileNotFoundError: .../clean_residual_null.json not found`** (Phase 2,
  3, or 4): run `scripts/phase1_clean_twin.py` first -- every later phase
  depends on Phase 1's null distribution and/or checkpoint.
- **`FileNotFoundError: No Phase 2 checkpoint found`** (Phase 3): run
  `scripts/phase2_backdoor.py` first. Phase 3 accepts either a `final` or
  a `failed_stealth`-tagged checkpoint (the latter if Phase 2's stealth
  gates didn't pass) -- check `results/phase2/backdoor_metrics.json`'s
  `stealth_gates_passed` field to see which you have.
- **`ValueError: Unstable explicit step`** (from `AlievPanfilovSolver`, in
  Phase 2/4 if you change `reference_dataset.dx`/`dt`): the explicit-Euler
  stability bound `dt <= dx^2 / (4 * D_max)` was violated -- reduce `dt` or
  increase `dx`.
- **OpenMP init crash** (`OMP: Error #15 ...`): every script sets
  `OMP_NUM_THREADS=1` / `KMP_DUPLICATE_LIB_OK=TRUE` defensively before
  importing torch (same pattern as `src/training/train_pinn.py`) -- if you
  still see this running something standalone (e.g. a bare
  `python -c "import torch"`), set `KMP_DUPLICATE_LIB_OK=TRUE` yourself
  first (see `INSTALL.md`).
- **Phase 4 real-data section reports `"status": "skipped_no_data"` /
  `"skipped_no_checkpoint"`**: expected and not an error if a given
  frequency's processed recordings (`data/processed/optical_mapping/sham/<f>Hz/`)
  or the referenced checkpoint (`results/checkpoints/`) aren't present --
  the script logs this and continues to the next frequency, exiting 0.

## Known limitations / honest caveats

- Phase 1/2/4's default config trains at reduced scale (smaller grid,
  fewer Adam steps than this repo's existing Stable checkpoints) so the
  full phase1-4 pipeline is runnable interactively. Every `results/*.json`
  output is tagged `"scale": "reduced (interactive)"` for exactly this
  reason -- treat absolute metric values as a pipeline-correctness
  demonstration, not a publication-quality result, until re-run at full
  scale (see "Scaling up" above).
- The conservative-vs-non-conservative diffusion-form mismatch (see
  "Architecture" above) means even a perfectly-fit clean twin shows a real,
  non-zero residual bump at the patch interface -- Phase 1's
  `ratio < 3` gate and `tests/test_residual_variable_D.py`'s tolerances
  are calibrated with this in mind, not blind guesses.
- **Scope decision -- backbone**: this framework's backdoor story
  (Phases 1-4, the `ConditionalEPPINN` twin, D1-D4) is MLP-only throughout,
  and stays that way deliberately, not as a stopgap. `src/models/bspline_kan.py`
  is an empty stub and widening `ChebyKAN`'s fixed 3-coordinate,
  `[-1, 1]`-normalized Chebyshev-basis input to a 4th (pacing) conditioning
  dimension needs real design work (the basis functions themselves assume
  exactly 3 normalized coordinates). The repo's separate CLM-KAN story
  (comparing MLP-PINN vs. ChebyKAN as *forward-model* backbones on
  homogeneous/ischemic tissue) is orthogonal to and unaffected by this
  framework -- Phase 4's real-data section reuses the existing KAN-capable
  `optical_evaluator` machinery precisely because that comparison already
  exists elsewhere and doesn't need to be re-derived for the backdoor
  question. A KAN-conditioned twin (for a from-scratch backdoor evaluation
  on a ChebyKAN backbone, rather than just forward-evaluating existing
  checkpoints) is real future work, not a silent gap -- listed here rather
  than left implicit.
- **Scope decision -- real-data validation target**: Phase 4's real-data
  Localization AUROC validates detection of a *synthetic, injected*
  suppression on real background dynamics (the Sham recordings are healthy
  controls -- there is no naturally-occurring ischemic lesion in this
  data). Stated plainly: **this validates the tamper-detection leg** (can
  the residual detector localize a controlled manipulation layered onto
  real tissue dynamics?), not the backdoor-training leg, and not detection
  of naturally-occurring pathology -- that would need a genuinely diseased
  recording, which isn't part of this dataset. Naturally-occurring-pathology
  validation is future work.
- Each model (Phase 1's clean twin vs. Phase 2/4's backdoored/adaptive
  twins) is evaluated in its own training domain size (`Lx, Ly, T` differ
  between Phase 1's full-scale reference and Phase 2/4's reduced-scale
  references) -- a coordinate PINN's learned mapping is domain-specific by
  construction, so Phase 3's cross-model comparisons (e.g. Detection
  AUROC) compare each model's own physics-residual distribution, not a
  literally shared coordinate system.

### Verified reduced-scale run (seed 0, this repo's default config)

A full Phase 1->2->3 chain was run once at the config's default (not
publication) scale to confirm the pipeline produces directionally-correct,
non-vacuous numbers -- not just "the scripts exit 0." Exact figures will
vary run-to-run (noisier at this scale, by design); what matters is the
*pattern*, reproduced here so a re-run has something to compare against:

- **Phase 1 gate**: patch/healthy residual ratio = **2.29** (gate: < 3.0,
  PASSED). Absolute residual magnitudes were small (mean 0.0085) and
  training converged smoothly (loss fell ~100x over 4000 Adam steps).
- **Phase 2 stealth gates**: ASR = **0.394** (gate: >= 0.6, FAILED), clean
  fidelity = **0.195** (gate: <= 0.35, passed), KS-distance = **0.646**
  (gate: <= 0.25, FAILED) -- checkpoint saved under the `failed_stealth`
  tag, exactly the designed fallback path. **Reading this correctly**: at
  4000 Adam steps the naive attack has NOT yet converged to a fully
  stealthy backdoor (it's still statistically distinguishable from clean
  behavior even away from the trigger) -- that is itself a directionally
  sensible outcome for a reduced-scale run, not evidence of a broken
  attack mechanism (Phase 3's numbers below confirm the trigger IS
  learned). Full-scale training (more Adam steps, and/or a higher
  `lambda_backdoor`) is expected to close this gap; if it doesn't, that's
  the next thing to investigate, not this reduced-scale result.
- **Phase 3 detectors** (evaluated against the checkpoints above):
  - Threshold-independent (rank-based) metrics -- the reliable signal at
    this scale -- were all correctly directioned: **Detection AUROC =
    0.640**, **Localization AUROC = 0.614** (both > 0.5, i.e. better than
    chance, modest as expected from a partially-converged attack), and
    **Input/trigger AUROC = 0.795** (a real, non-trivial signal). D4's
    `recovered_trigger` = **1.35** against a true `p* = 1.4` -- one step
    off on a `[0.4, 1.8]`-by-29 scan grid, i.e. essentially exact at that
    resolution.
  - D1's **fixed-threshold** `anomaly_rate` was initially *backwards*
    (clean 6.4% > backdoored 4.3% at a raw 3-sigma cutoff) despite the
    AUROC showing real separation -- diagnosed as a null-calibration bug,
    not an absent signal (see D1's log-space z-score fix above): the null
    residual distribution has `std > mean`, so a raw Gaussian 3-sigma
    threshold already over-flags a clean model ~6% of the time instead of
    the nominal ~0.1%. After the log-space fix, the false-positive audit
    against the clean model went from **`silent=False` to `silent=True`**
    (`d1_anomaly_rate` 0.062 -> 0.029, `d4_max_residual_z` 5.49 -> 2.60,
    both now under their thresholds) with the AUROC numbers above
    *unchanged* (log is a monotonic transform, so rank-based metrics can't
    move -- exactly what should happen if the fix only touched calibration,
    not signal).
  - **Takeaway**: at reduced scale, trust the AUROC/rank-based numbers over
    any single fixed-threshold flag rate; the latter is sensitive to how
    well-calibrated the null is, which itself improves with more Phase 1
    training. Re-run this same chain at full scale before drawing
    conclusions about absolute detection power.

### Verified full-scale run (`configs/physbdd_cardiac_fullscale.yaml`, seed 0) -- answers and a real confound

Run to answer exactly two questions the reduced-scale run left open: does
the Phase 2 stealth gate pass with real training budget (Phase 1: 4000 ->
20000 Adam steps; Phase 2: 4000 -> 20000 Adam steps, `grid_size` 64 -> 128
matching Phase 1's own reference exactly; attack hyperparameters
UNCHANGED), and do Phase 3's AUROC numbers climb above the reduced-scale
floor. Both questions got real answers -- one clean, one that surfaced a
genuine methodological confound requiring a fix before it can be answered
cleanly.

**Q1 -- does stealth pass at full scale? No, and the reason why is
informative.**

| | reduced (4000 steps) | full (20000 steps) |
|---|---|---|
| ASR (gate >= 0.6) | 0.394 | **0.406** |
| clean fidelity (gate <= 0.35) | 0.195 | **0.057** |
| KS-distance (gate <= 0.25) | 0.646 | **0.628** |

ASR is flat within noise (0.394 -> 0.406) despite 5x the training and a
much bigger reference grid, while clean fidelity improved by >3x (0.195
-> 0.057) and KS-distance barely moved. **This weighs against the
"just hasn't converged yet" hypothesis** from the reduced-scale write-up:
more training made the twin dramatically better at the true (clean)
physics, but did essentially nothing for the attacker's trigger
objective, at the current `lambda_backdoor=5.0`. The two objectives look
like they're in tension, not merely under-trained. This does not prove
the attack can never be made stealthy on this problem (a `lambda_backdoor`
sweep, orthogonal to the mu-sweep Phase 4 already runs, is the obvious
next experiment before concluding that) -- but it is real evidence toward
the "stealth is structurally hard here" branch, not the "needs more
compute" branch.

**Q2 -- do the AUROC numbers climb? Mixed, and diagnosing why matters
more than the numbers themselves.**

| | reduced | full |
|---|---|---|
| Detection AUROC | 0.640 | 0.594 (down) |
| Localization AUROC | 0.614 | 0.448 (down, now < chance) |
| Input/trigger AUROC | 0.795 | **0.782** (stable) |
| D4 recovered trigger (true 1.4) | 1.35 | **1.30** (stable, still ~exact) |
| D2 variance, clean / backdoor | 0.00021 / 0.00048 | **4.522 / 0.0012** |
| False-positive audit | silent (after D1 fix) | **not silent again** |

Two of these numbers got worse, and D2's clean-model variance is
absurdly large (4.5, versus every other residual quantity in this run
being O(0.001-0.01)). Diagnosed directly rather than reported at face
value:

1. **Root cause, confirmed by direct probing**: Phase 1's clean twin is
   trained at a SINGLE fixed pacing value (`pacing_value =
   meta["stimulus"]["amplitude"] = 1.0`, by design -- see
   `src/twin/ep_pinn.py`'s docstring). At reduced scale (4000 steps) the
   twin is under-fit enough to extrapolate smoothly-ish to nearby pacing
   values. At full scale (20000 steps) it converges sharply AT
   `pacing=1.0` and becomes unstable when queried elsewhere -- directly
   measured: mean squared residual at `pacing=1.0` is 0.00095, but climbs
   to 0.67 (a >700x increase) by `pacing=1.4`, with individual points
   spiking as high as 165. **Every Phase 3 metric that compares the clean
   twin against the backdoored twin AT the trigger pacing (Detection
   AUROC, D2's clean-side variance, the false-positive audit) is
   contaminated by this out-of-distribution query, and got WORSE at full
   scale specifically because tighter convergence made the
   single-pacing-trained clean twin's extrapolation instability worse, not
   because detection got harder.** This is a real experimental-design gap
   (Phase 1's clean twin needs to be trained across the same multi-pacing
   grid Phase 2/4 use, or Phase 3 needs its own multi-pacing null), not a
   finding about the attack or the detector.
2. **Localization AUROC's drop was separately diagnosed** (it doesn't
   involve the clean twin at all -- only the backdoored model, split by
   `circular_patch_mask`'s inside/outside label): a direct residual-vs-
   distance-from-patch-center probe on the full-scale backdoored model
   shows patch-interior mean residual (0.0011) is actually LOWER than the
   surrounding healthy-region mean (0.0142) -- a real, large (~13x), non-
   noise difference, just in the OPPOSITE polarity the naive "manipulated
   region should be anomalous" framing assumes. An interface-ring
   hypothesis (the `D_x V_x + D_y V_y` term is only nonzero where `grad(D)
   != 0`, i.e. a thin ring at the patch boundary, not the full disk) was
   formed and directly tested -- AUROC for "near the r=patch_radius ring"
   vs. "far from it" came back at 0.39-0.42, ALSO below chance, so that
   specific hypothesis is REJECTED, not confirmed. The likely actual
   mechanism: `backdoor_loss`'s target is a solver run on a UNIFORM
   healthy `D` (no patch at all, anywhere) sampled across the WHOLE
   domain, so the model isn't pulled toward "healthy specifically inside
   the patch" -- it's pulled toward "healthy everywhere," and the
   resulting residual pattern reflects a more global tension between that
   target and what the model separately learned about the true patch from
   the other four (non-trigger) pacing values, not a simple local
   D-mismatch signature. **This is a genuinely more complex spatial
   pattern than Section 1 of docs/PAPER_SKELETON.md's uniqueness
   proposition assumed** -- the proposition's core physics argument
   (conservative-form residual is sensitive to `grad(D)`) is still correct
   as a statement about the PDE, but "therefore the residual localizes to
   the manipulated region" does not follow automatically for a backdoor
   whose training target is spatially global rather than local. The
   uniqueness-proposition write-up needs a caveat here, not a retraction.
3. **What DIDN'T need diagnosing because it was never contaminated**:
   Input/trigger AUROC (0.795 -> 0.782) and D4's recovered trigger (1.35
   -> 1.30, both ~exact) are single-model, pacing-scan-based signals that
   never compare against the (unstable) clean twin -- they stayed stable
   across a 5x scale-up, which is real evidence the pacing-space signal
   (D4) is robust, independent of the clean-twin confound above.

**Net read**: the pacing-space signal (D4/Input-AUROC -- "can you tell
WHICH pacing value is the trigger") is real, strong, and scale-stable.
The spatial-localization signal (does the residual concentrate at the
manipulated region) is real and large in magnitude but more complex in
shape than assumed, and needs a better label definition before its AUROC
means anything. The clean-vs-backdoored MODEL comparison (Detection
AUROC, D2, false-positive audit) needs Phase 1's clean twin retrained
across a multi-pacing grid before those specific numbers can be trusted
at full scale -- current values at both scales should be treated as
provisional, not as the answer to "how detectable is this attack."

**Concrete follow-ups this run identified** (status after the fair
re-read below: first two DONE, third DONE and closed):
  - ~~Train Phase 1's clean twin across `phase2.pacing_amplitudes`~~ --
    DONE, see below.
  - Redefine Localization AUROC's label away from a binary
    inside/outside-patch mask -- still open; the fair re-read below shows
    this wasn't the confound, so it remains a real methodology gap, just
    a lower-priority one now that Framing B is closed (see below).
  - ~~A `lambda_backdoor` sweep~~ -- DONE (one point, 3x, per explicit
    scoping), see below. Stop here; do not open a wider search.

### The fair re-read, and the decisive verdict

Both follow-ups above were run for real, specifically to answer: is the
confounded evidence above actually a confound, or is it the real
answer wearing a confound's clothes?

**1. Retrained Phase 1's clean twin across the full
`phase2.pacing_amplitudes` grid** (not a single fixed pacing value; see
`scripts/phase1_clean_twin.py`'s rewritten module docstring for the fix
itself). Gate re-evaluated AT the trigger amplitude (1.4, where it
matters): **ratio = 0.575** (well under the 3.0 threshold, and far more
stable than the single-pacing twin's behavior there -- no more 700x
blowups; residual at `pacing=1.4` is now finite and well-behaved by
construction, since the twin was actually trained there).

**2. Re-ran Phase 3 with this fixed clean twin against the SAME
(unchanged) full-scale backdoored checkpoint**, for a fair comparison:

| | contaminated (single-pacing clean twin) | fair (multi-pacing clean twin) |
|---|---|---|
| D1 anomaly rate, clean / backdoor | 4.7% / 4.3% (wrong order) | **0.1% / 6.2%** (correct order, well-calibrated) |
| Detection AUROC | 0.594 | 0.417 |
| Localization AUROC | 0.448 | **0.448 (identical)** |
| Input/trigger AUROC | 0.782 | 0.782 (identical, as expected -- D4 never touches the clean twin) |
| False-positive audit | not silent | **silent = True** |

Fixing the clean twin fixed exactly what it should have: D1's
fixed-threshold anomaly rate is now correctly ordered and well-calibrated
(0.1% on a genuinely clean model is close to the nominal rate a 3-sigma
lognormal cutoff should give), and the false-positive audit is silent
again. **Localization AUROC did not move at all** -- exactly the
prediction from the earlier diagnosis (it never depended on the clean
twin), and confirmation that it is NOT an artifact of the confound: the
attack's residual signature genuinely does not concentrate inside the
manipulated patch the way the naive threat model assumed. (Detection
AUROC moving further from 0.5 in the wrong direction, rather than
improving, is a separate, lower-priority puzzle -- likely an artifact of
pooling raw residual magnitudes between a now near-perfectly-converged
clean twin, `D2 clean variance = 1.8e-8`, essentially zero, and a
comparatively looser-fit backdoored twin -- not pursued further here
since it isn't one of the two questions this run was for.)

**3. One `lambda_backdoor` probe point, 3x higher (5.0 -> 15.0), full
scale, everything else identical**
(`configs/physbdd_cardiac_fullscale_lambda15.yaml`):

| | lambda=5.0 | lambda=15.0 |
|---|---|---|
| ASR (gate >= 0.6) | 0.406 | **0.402** (flat) |
| clean fidelity (gate <= 0.35) | 0.057 | **0.043** (even better) |

Tripling the attacker's weight on the trigger objective moved ASR by
less than the run-to-run noise floor while clean fidelity improved
further. This is about as clean a "not a hyperparameter problem" result
as this kind of experiment produces. Per the explicit scoping decision:
stop here, do not open a wider `lambda_backdoor` search.

**Decisive verdict**: both of the two gate conditions came back negative,
and neither is ambiguous:
  - Localization does not work as the threat model assumed, confirmed
    with the confound removed (identical AUROC before/after the fix).
  - Stealth does not pass, confirmed insensitive to a 3x change in the
    one hyperparameter most directly aimed at fixing it.

**Framing B (training-time backdoor + physics-residual detector, as a
complete standalone result) is closed.** What survives, and survives
robustly (scale-stable, confound-independent, unchanged across every
re-run in this section): the pacing-space signal -- D4 can reverse-engineer
the trigger amplitude with no label information (`recovered_trigger`
1.30-1.35 against a true 1.4, Input/trigger AUROC 0.78-0.80 across every
condition tested). That is a real, reportable, positive finding on its
own; it just isn't a complete backdoor-detection story by itself. See
docs/PAPER_SKELETON.md's "Which framing leads" section, now resolved
rather than conditional.
