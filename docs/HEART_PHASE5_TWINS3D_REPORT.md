# Heart simulation, Phase 5: 3-D neural twins on the FiberNet atrium

Code: `src/models/twin3d.py` (`FieldTwin3D`, (x, y, z, t) -> (V, W), inputs
normalised to [-1, 1]; MLP [4,128,128,128,128,2], ChebyKAN and B-spline KAN
via `n_inputs=4`), `scripts/run_phase5_twins.py`. Data: the P1 surface solver
on FiberNet (tensor reading B), true scar at D* = 2.5e-4, frames every 0.1
over [0, 40]. Training: data loss, Adam lr 1e-3, batch 4096, StepLR x0.3.
Run on Kaggle (T4) 2026-11-04. Gate 5 fixed before running (see script
docstring).

## Guide budget: 6000 steps (`results/twins3d/`)

| Twin | rel L2 (V) | block recall | false-positive blocked | params | time |
|---|---|---|---|---|---|
| MLP s0 / s1 / s2 | 0.0584 / 0.0587 / 0.0592 | 0.939 / 0.935 / 0.963 | 2 / 1 / 1 | 50 434 | 17-19 s |
| ChebyKAN s0 / s1 / s2 | 0.0384 / 0.0379 / 0.0421 | 0.959 / 0.976 / 0.967 | 0 / 0 / 1 | 10 944 | 36-37 s |
| B-spline KAN s0 / s1 / s2 | 0.0343 / 0.0350 / 0.0340 | 0.980 / 0.984 / 0.984 | 4 / 3 / 1 | 13 376 | 77-78 s |

Gate 5 at 6000 steps: `mlp_rel_l2_le_0p05_all_seeds` **False** (MLP 0.058-0.059),
block recall >= 0.9 True, >= 3 seeds True. Both KANs beat the 5% target at
this budget with about a quarter of the MLP's parameters.

## Longer budget: 20000 steps (`results/twins3d_20000/`)

The only change is the step count; the LR decay step scales with it
(`step_size = max(2500, steps*5//12)`), so the schedule shape is unchanged.

| Twin | rel L2 (V) | block recall | false-positive blocked | time |
|---|---|---|---|---|
| MLP s0 / s1 / s2 | 0.0299 / 0.0291 / 0.0293 | 0.992 / 0.988 / 0.988 | 1 / 1 / 0 | 60-64 s |
| ChebyKAN s0 / s1 / s2 | 0.0187 / 0.0216 / 0.0284 | 1.000 / 0.992 / 0.984 | 0 / 0 / 1 | 113-117 s |
| B-spline KAN s0 / s1 / s2 | 0.0244 / 0.0262 / 0.0241 | 0.988 / 0.992 / 0.980 | 2 / 2 / 0 | 248-254 s |

Gate 5 at 20000 steps: **all True**. The 6000-step results are kept as the
guide-budget record; Phases 6-7 use 6000-step twins (the guide's budget), so
their twins are the less accurate ones and twin error is part of what they
measure.

## Status

Acceptance item "3-D twins for MLP / ChebyKAN / B-spline KAN; rel L2 <= 0.05;
block reproduced": met at 20000 steps; at the guide's 6000 steps only the
MLP misses (by 0.009). Results live in the Kaggle session's `/tmp/KAN/results/`.
