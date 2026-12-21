# PINN-Based Prediction on a Conductivity Blind Spot in Cardiac Digital Twins

Code and synthetic data pipeline for the manuscript *"PINN-Based Prediction on a Conductivity
Blind Spot in Cardiac Digital Twins"* (Sri Vishvaeswar V, Murugan D, Habeeb Rahuman M),
submitted to the *Journal of Medical and Biological Engineering*.

Cardiac digital twins are often checked by their physics residual: if the reported
transmembrane potential obeys the monodomain equation, the twin is taken as consistent.
The residual, however, certifies that a reported **state** and a reported **conductivity**
agree with each other. The true conductivity is latent, so a twin can report a healthy field
together with a co-adjusted conductivity, keep its residual at reference level, and present
full conduction where a conduction block exists. We call this a
*residual-consistent alternative twin*.

This repository lets you reproduce the study end to end: the theory checks, the planar
ischaemic substrate, the PINN twins and their accuracy, the residual metrics, the
independent inverse solver, and the left-atrial replication with electrograms and
simulated electroanatomical maps. Everything runs on synthetic (simulated) data and a public in-silico left atrium.

## Main results

> **Corrections in progress (see the fixation guide).** The planar solver, Fenton-Karma solver,
> inverse-solver loss and the Section 3.5 sweep now use the conservative operator
> `div(D grad V)` (`mesh_utils.divergence_diffusion_no_flux`), matching Eq. (1) and
> `src/twin/residual.py`; `tests/test_conservative_diffusion.py` checks second-order accuracy
> for varying D. Atrium scripts (`la_sim.py`, `la_sim_maps.py`) now default to tensor reading B
> (in-surface inverse, anisotropy ratio capped at 4; `LA_TENSOR=A`/`C` restore the legacy
> readings). **The table below was regenerated on 2026-12-19 from the corrected runs** (Kaggle, eight planar seeds,
> `results/paper_numbers.json`); older printed values no longer apply.


| Quantity | Reference twin | Fixed-conductivity alternative | Adjusted alternative |
|---|---|---|---|
| PINN prediction of V (8 seeds): MAE / RMSE / R² | 0.0121 / 0.0277 / 0.9965 | 0.0052 / 0.0151 / 0.9990 (shared field) | same field |
| Residual contrast K_own (planar, 8 seeds) | 2.51 [2.06, 2.97] | 21.49 [19.67, 23.30] | **1.77 [1.65, 1.90]** |
| Reference-calibrated K_cal (supplement; not a detector) | 2.51 [2.06, 2.97] | 3.31 [2.63, 4.00] | **0.09 [0.06, 0.12]** |
| Residual drop Q_drop, whole domain / patch | | | 24.3× / 45.5× |
| Gauge-sweep collapse Q_gauge | | | 49.5× |
| Inverse solver patch IoU (6 seeds) | 0.607 | | **0.000** |
| Atrium (tensor B) K_own / inactive scar nodes | 4.63 / 246 | 717 / 0 | **1.28 / 0** |
| Simulated electrogram vs true tissue, above scar / remote (r) | | | **0.71 / 1.00** |

In short: the residual monitor rates the adjusted alternative twin as consistent, an
independent inverse solver recovers healthy tissue from it, and least-residual fitting of the
conductivity converges onto it. **One physics-independent measurement at the lesion**
(an electrogram, activation time or conduction velocity) identifies it, and a sparse
conductivity anchor fixes the gauge when the lesion site is still to be chosen.

## How it works

**PINN twin.** A fully connected network maps `(x, y, t, p) -> (V, W)`, where `p` is a constant
pacing input. Inputs are normalised to [-1, 1], followed by 4 hidden layers of 128 tanh neurons
(Xavier-normal weights) and a linear output layer: 50,434 parameters. It is fitted by Adam
(learning rate 1e-3, x0.3 every 2500 steps, batch 4096, 6000 steps) on the potentials, and
the residual terms `∂tV`, `∂tW` and `∇·(D∇V)` come from the same network by automatic
differentiation. The residual is used as an independent monitor, not as a training target.
Code: `FieldTwin` and `fit_field_twin` in `src/security/forgery.py`.

**Inverse PINN.** The independent solver trains a state network (3-64-64-64-2) and a
conductivity network (2-32-32-1, D bounded to [1e-4, 1.2]) from 60 electrodes with the loss
`10·L_data + L_phys + L_IC + L_BC + 1e-3·L_smooth`.
Code: `scripts/run_inverse_recovery.py`, `src/models/inverse_losses.py`,
`configs/inverse_recovery.yaml`.

**Residual metrics.** With patch P, surrounding annulus A and mean residuals r_P, r_A:

- `K_own = r_P / r_A`: reference-free spatial contrast
- `K_cal = r_P / r_A(reference)`: contrast against the reference twin's background
- `Q_drop`: residual of the same field under D* divided by its residual under the adjusted D
- `Q_gauge`: max/min in-patch residual along a sweep of the claimed conductivity

`Q_drop` and `Q_gauge` hold the field fixed, so they isolate the effect of the conductivity.

## Repository map (files used by the paper)

```
scripts/generate_ischemic_dataset.py    planar ischaemic substrate (128x128, verified conduction block)
scripts/generate_healthy_counterpart.py same tissue with healthy conductivity in the patch
scripts/phaseA_nullspace_synthetic.py   reference and alternative twins, residual maps, K and Q metrics
scripts/g4_seed_geometry_sweep.py       eight seeds and the 2x2 geometry factorial
scripts/phaseA_block_boundary.py        block-core residual diagnostic (NOT the boundary sweep)
scripts/planar_boundary_longrun.py      planar block run to T = 60, inactive cells vs T, 81-point boundary sweep
scripts/planar_table1.py                Table 1: 8-seed refit, K_own/K_cal/Q metrics, disc scan
scripts/inverse_true_vs_alternative.py  inverse PINN on true vs matching healthy field (seeds 0-5)
scripts/run_inverse_recovery.py         independent inverse PINN (patch IoU), generic dataset runner
scripts/twin_prediction_metrics.py      PINN prediction accuracy: MAE, RMSE, R^2, relative L2
src/security/forgery.py                 PINN twin, gauge sweep and residual evaluation
src/solvers/                            finite-difference and surface finite-element solvers
la_sim.py, la_sim_maps.py               left-atrial simulation, residual monitor, electrograms, AT/CV maps
la_figures.py, la_render.py             atrial figures
gen_heart_figs.py                       planar substrate figure and least-residual sweep
tests/test_forgery.py                   tests for the alternative-twin pipeline
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/Eswar0811/KAN.git
cd KAN
pip install -r requirements.txt
pip install pyvista meshio          # needed only for the atrial figures
```

A GPU is optional. Every result below was reproduced on CPU.

## Reproducing the paper

**1. Planar substrate** (a few seconds)

```bash
python scripts/generate_ischemic_dataset.py
python scripts/generate_healthy_counterpart.py
```

The generator runs an automatic check that the patch produces a genuine conduction block
(a core of 2,008 inactive cells at T = 60) before any twin is trained.

**2. Residual blind spot, seeds and geometries**

```bash
python scripts/phaseA_nullspace_synthetic.py
python scripts/planar_table1.py
python scripts/planar_boundary_longrun.py --grid-check
for s in 0 1 2 3 4 5; do python scripts/inverse_true_vs_alternative.py $s; done
python scripts/g4_seed_geometry_sweep.py
```

**3. PINN prediction accuracy** (about 20 minutes on 2 CPU cores for 8 seeds)

```bash
python scripts/twin_prediction_metrics.py 8
```

Writes `results/twin_prediction_metrics/summary.json` and `per_seed.json`.

**4. Independent inverse solver**

```bash
python scripts/run_inverse_recovery.py --config configs/inverse_recovery.yaml
```

**5. Left-atrial replication**

Download `data/LA_model.vtk` from [FiberNet](https://github.com/fsahli/FiberNet) (not
redistributed here), then from the repository root:

```bash
export KAN_REPO=. LA_VTK=/path/to/LA_model.vtk
python -I la_sim.py        # residual monitor, gauge sweep, electrograms (~25 s)
python -I la_figures.py
python -I la_sim_maps.py   # activation and conduction-velocity maps
python -I la_render.py
python -I gen_heart_figs.py
```

Seeds are fixed and logged. Outputs go to `results/` and `la_out/`.

## Tests

```bash
python -m pytest tests/test_forgery.py
```

## Data and ethics

All data are synthetic or come from a public in-silico anatomy. No patient data, human
participants or animals were involved. The FiberNet atrial model is used under its own
licence and is not included in this repository.

## Citation

The manuscript is under review. Until it is published, please cite:

```
Sri Vishvaeswar V, Murugan D, Habeeb Rahuman M. PINN-Based Prediction on a Structural
Blind Spot in Cardiac Digital Twins. Submitted to the Journal of Medical and Biological
Engineering, 2026.
```

## Wider framework

This repository also contains the CLM-KAN framework (MLP-PINN and ChebyKAN comparisons,
correlation-length diagnostics, optical-mapping, EDGAR and MICCAI validations) that the twins
are built on. Its documentation is in [docs/CLM_KAN_OVERVIEW.md](docs/CLM_KAN_OVERVIEW.md),
with setup in [INSTALL.md](INSTALL.md) and run tracking in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Contact

Sri Vishvaeswar V, srivishvaeswarvelliangiri@gmail.com
