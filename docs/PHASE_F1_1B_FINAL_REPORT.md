# Phase F1.1b — Optimization-Budget Validation & Mechanism Isolation: Final Report

## 1. Methods

**Question**: can the naive (G=3) and matched (G=8) grids reach genuine
convergence given more optimization budget, and if so, does a
`coherent_stall` regime exist on which the `ell_c` vs `w` mechanism can
still be tested?

**Locked** (identical to `scripts/run_f1_hardened_figure1.py`): dataset/FD
solver, `grid_size=128`, architecture (bspline, `hidden_dims=(32,32)`,
`init_scheme=small`, `output_bound=(1.2,-0.1)`), `D_SWEEP` (8 log-spaced
values, 0.1-1.0, byte-identical), `G_naive=3`/`G_matched=8`, LR (1e-3 Adam),
`grad_clip=5.0`, divergence criteria, the `garbage_undertrained` threshold
(`rel_l2_V>0.3`), ischemic geometry (radius=0.32, `D_ischemic=0.00025`,
`interface_width=0.6`).

**Independent variable**: training budget only, via single continuous
per-(D, seed, grid) runs checkpointed at Adam steps
[300,600,900,1200,1500,2000], then one "Safe L-BFGS" checkpoint after 50
more steps (reusing the exact Adam→L-BFGS closure pattern from
`src/diagnostics/stability_probe.py`, same divergence monitor — not a novel
stabilization technique).

**Documented scope reduction**: seeds 8→3 (compute necessity — the 8-seed
version is ~20+ hours; this run was ~7.5 hours). Applied identically to
every condition, decided before any results were seen.

**Script**: `scripts/run_f1_1b_optimization_budget.py`. Raw data:
`results/f1_1b_optimization_budget/tables/all_checkpoints_raw.json` (378
rows). Full per-budget table: `results/f1_1b_optimization_budget/report.md`.

## 2. Training curves

See `results/f1_1b_optimization_budget/figures/loss_vs_budget.png`. Summary
(healthy sweep, pooled across D and seed, n=24 per cell):

| budget | naive: garbage / success | matched: garbage / success |
|---|---|---|
| 300 | 24 / 0 | 12 / 12 |
| 600 | 14 / 10 | 0 / 24 |
| 900 | 2 / 22 | 0 / 24 |
| 1200 | 0 / 24 | 0 / 24 |
| 1500+ | 0 / 24 | 0 / 24 |

Naive catches up to matched by budget=1200 — both are 100%
`successful_propagation` from 1200 steps onward, at every D and every seed
tested.

## 3. Failure taxonomy (final budget, 2050 steps)

48 healthy runs: **47 `successful_propagation`, 1 `numerical_instability`
(D=0.72, matched, seed 1 — L-BFGS diverged 8 steps in), 0
`garbage_undertrained`, 0 `coherent_stall`.**

6 ischemic runs (radius=0.32, the one verified genuine-block geometry): all
6 land on `coherent_stall` at final budget — this is the SAME taxonomy
function applied to a context where `false_block_rate>0` is the *correct*
answer (there is a real block there). This is a naming artifact of reusing
one taxonomy function across both contexts, not a second mechanism-relevant
`coherent_stall` population — it is excluded from the mechanism gate below,
which only counts *healthy*-tissue `coherent_stall` (spurious, unwanted)
rows, per the accept criterion's own intent.

## 4. Mechanism analysis

**Zero `coherent_stall` rows exist anywhere in the healthy sweep, at any
tested budget from 300 to 2050 steps.** The `ell_c` vs `w` monotonicity
test (`false_block_rate` vs `|log(ell_c/w)|`) cannot be computed — there is
no population of "well-trained but still falsely blocking" runs to test it
on. This is not a data-quality failure; it is the direct, intended output
of the taxonomy the study itself was designed to produce.

## 5. Statistical analysis

Not applicable to the mechanism correlation (no qualifying data). What IS
statistically clear: naive's `garbage_undertrained` rate drops from 24/24
(100%, budget=300 — matches the hardened-run finding exactly) to 0/24 (0%,
budget≥1200) — a complete, budget-driven reversal, not a partial trend.

Ischemic lesion-capture across budget (radius=0.32, n=3 seeds): naive
0.816→1.000 (non-monotonic, dips to 0.824-0.838 at budget 1200-1500 before
recovering); matched 0.816→0.987 (smoothly monotonic, more stable
throughout). Both grids reach comparable, high final capture rates
(naive=0.958, matched=0.987) — a real but secondary difference (matched is
more *stable* across the budget range, not more *capable* at the end).

## 6. Claim updates (see `docs/CLAIM_LEDGER.md` for the full rows)

- **C4 (naive V caused by `ell_c`/`w` mismatch)**: remains **FALSIFIED**,
  now with a stronger, controlled demonstration — the V fully dissolves
  under a training-budget-only intervention, with every other variable
  locked.
- **NEW finding, more consequential than C4 alone**: at adequate budget
  (≥1200 Adam steps), **naive (G=3) matches matched (G=8) on spurious
  false-block avoidance and on genuine-block capture.** The grid-resolution
  choice the design rule is built around is not the dominant factor in this
  tested regime (D∈[0.1,1.0], G∈{3,8}) — training budget is. This does not
  prove the `ell_c`/`w` theory is wrong in general (it may still matter at
  more extreme G/D mismatches never tested here); it shows this specific
  experimental setup never isolated it.
- **Optimization as a confound**: **CONFIRMED as the dominant explanation**
  for the original Figure 1 V-shape and for Phase 3's whole "naive vs
  matched" story at the 300-step pilot budget.
- **Theory (Theorem 1/2)**: unaffected — those are proofs about basis
  support, independent of this training-budget finding. What changes is
  the *empirical* design-rule story built on top of the theory, not the
  theory itself.

## 7. Recommendation

**Per the pre-agreed decision gate: STOP.** Do not proceed to Priority 3
(FK replication) — replicating a mechanism test on a new PDE when the
mechanism itself cannot currently be evaluated on its home PDE would not be
a productive use of the next several hours of compute.

## 8. Publication impact

The paper's design-rule chapter needs a real rewrite, not a footnote:

- The original "Figure 1" (spurious-failure V-shape, naive vs matched) is
  **not usable as evidence for an `ell_c`/`w` mechanism.** It can still be
  reported honestly as: "a coarse grid trained for only 300 steps produces
  a spurious block; training it for 1200+ steps resolves this without
  changing the grid at all" — i.e., an optimization-budget finding, not a
  design-rule finding.
- Per this session's earlier Step 13 template: the paper's design-rule
  chapter should become **"Design Rule + Optimization Study"** (the
  master-audit prompt's own Case D outcome), reporting honestly that (a)
  training budget dominates the originally-observed effect, and (b) the
  grid-resolution design rule's incremental benefit *beyond* adequate
  training has not yet been isolated in a properly budget-controlled test.
- This is a legitimate, publishable negative/refining result on its own —
  consistent with how this project has already handled the certificate's
  AUROC failure and Chebyshev's sampling-density artifact.

## 9. Next action

To actually test whether the `ell_c`/`w` mechanism has any real, isolable
effect *beyond* training budget, the next experiment (not run here, a
separate, explicitly-scoped follow-up) would need a regime where the
mismatch is severe enough that NO reasonable training budget converges the
naive grid — e.g., a much coarser `G` (G=1 or 2) or a much thinner front
(smaller D than 0.1) than tested in this budget sweep. That is a new,
distinct experimental design, not a re-run of this one, and should be
scoped and approved separately rather than launched automatically.
