# CLM-KAN Cardiac

A framework comparing a coordinate-network MLP-PINN and a ChebyKAN
("Chebyshev Kolmogorov-Arnold Network") against reaction-diffusion cardiac
electrophysiology solvers (Aliev-Panfilov, Fenton-Karma), with a gradient
correlation-length diagnostic and a physical propagation-scale certificate,
validated against synthetic data and three real datasets: optical-mapping
recordings (Sham 2Hz and 4Hz), an EDGAR/ECGI heart+torso case, and a real
MICCAI Left Atrium 3D mesh.

The Stable MLP-PINN and Stable ChebyKAN checkpoints (`results/checkpoints/`)
are never retrained by any validation stage -- every one of them (optical
mapping, EDGAR, MICCAI, certificate AUROC) forward-evaluates those same
frozen checkpoints. The sole exception is **Stage 14** (inverse conductivity
recovery), which trains a brand-new, independent model from scratch for a
genuinely different task -- see below.

## Repository layout

```
src/
  solvers/       Aliev-Panfilov / Fenton-Karma FD/FEM reference solvers
  models/        MLP-PINN, ChebyKAN
  training/      PINN/KAN training loop (used only to produce the existing checkpoints)
  diagnostics/   gradient correlation length, physical certificate, cardiac metrics
  data/          dataset loaders (synthetic, EDGAR, optical-mapping, MICCAI)
  evaluation/    per-dataset metrics, figures, statistics, reports
  utils/         seeding, sampling, provenance, benchmark/reproducibility suite
scripts/         one script per pipeline stage (inspect / preprocess / evaluate / render)
configs/         YAML configs (training, preprocessing, evaluation)
benchmark/       manifest.yaml -- every experiment stage in one place
results/         all outputs (gitignored -- see REPRODUCIBILITY.md / ARTIFACT_GUIDE.md)
paper/           publication-ready figures/tables, regenerated automatically
```

## Quick start

See [INSTALL.md](../INSTALL.md) for environment setup.

Run everything already reproducible with one command:

```bash
python benchmark_all.py
```

See [ARTIFACT_GUIDE.md](../ARTIFACT_GUIDE.md) for what this produces and where,
and [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) for exactly what's tracked
about each run (seed, versions, checksums, git commit).

## MICCAI Left Atrium validation (this stage)

Validates the same, already-trained MLP-PINN/ChebyKAN checkpoints against a
real patient-specific 3D left-atrium mesh (MICCAI LA Segmentation Challenge
format). No MICCAI dataset ships with this repository -- place one under
`data/miccai/raw/` (see INSTALL.md), then:

```bash
python scripts/inspect_miccai_dataset.py   # Task 1: discovery
python scripts/preprocess_miccai.py        # Tasks 2-4: geometry + normalization
python scripts/run_miccai_validation.py    # Tasks 5-6: model evaluation + metrics
python scripts/render_miccai_figures.py    # Task 7: regenerate figures only
```

Every one of these exits cleanly (code 0) and reports "no dataset found"
rather than crashing if no MICCAI data has been placed yet -- this is the
expected state until you supply one.

Outputs land in `results/miccai/{metrics.csv, summary.json, report.md,
figures/, discovery/, geometry/}`. **Read `report.md`'s "Bridging
assumptions" and "Limitations" sections before treating any number in
`metrics.csv` as a validated measurement** -- MLP-PINN/ChebyKAN are 2D
`(x, y, t)` coordinate networks; a 3D LA mesh is bridged into their input
space via a PCA projection whose discarded-variance ratio is reported
explicitly for exactly this reason.

## Stage 14 -- inverse conductivity recovery (Experiment C)

Trains a new, independent model (`src/models/inverse_pinn.py`) to recover
the spatial conductivity field `D(x,y)` from sparse "electrode" voltage
observations, on synthetic ischemic instances where the true `D(x,y)` is
known. Never touches the Stable MLP-PINN/ChebyKAN checkpoints.

```bash
python scripts/run_inverse_recovery.py
```

Outputs: `results/inverse_recovery/{metrics.csv, summary.json, report.md,
figures/, checkpoints/}`. Read the report's "Discussion"/"Limitations"
sections -- recovery quality is regime-dependent (a severe, propagation-
blocking patch localizes far better than a mild one) and recovers patch
*location* more reliably than its exact magnitude.

## Stage 15 -- certificate predictiveness / AUROC (Experiment D, P3)

Tests whether the certificate's `ell_c < w` rule predicts propagation
failure: evaluates the existing Stable MLP-PINN/ChebyKAN checkpoints'
correlation length against every labeled synthetic instance (ROC/AUROC),
plus reuses existing grid-sweep logs for a degree-trend comparison. No
retraining.

```bash
python scripts/run_certificate_auroc.py
```

Outputs: `results/certificate_auroc/{metrics.csv, summary.json, report.md,
figures/}`. The honest finding: ChebyKAN's certificate is *anti-predictive*
in this experiment (AUROC below chance) and MLP-PINN's `ell_c` never
converges (AUROC exactly at chance by construction) -- see the report for
why, and don't take either as a limitation of this analysis rather than a
genuine property of the certificate as currently formulated.

## Constraints honored

Not modified: `src/solvers/`, `src/models/mlp_pinn.py`, `src/models/chebykan.py`
(+ `chebykan_layer.py`), `src/diagnostics/{gradient_engine,correlation_length,
certificate}.py`, `src/training/`, or any existing stable-training/checkpoint
code. The Stable MLP-PINN/ChebyKAN were never retrained. All new work
(including Stage 14's new model) is additive under `src/data/`,
`src/evaluation/`, `src/models/`, `src/utils/`, `scripts/`, `configs/`,
`benchmark/`, `paper/`, plus the root-level docs.
