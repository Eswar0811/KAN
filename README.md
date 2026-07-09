# CLM-KAN Cardiac

A framework comparing a coordinate-network MLP-PINN and a ChebyKAN
("Chebyshev Kolmogorov-Arnold Network") against reaction-diffusion cardiac
electrophysiology solvers (Aliev-Panfilov, Fenton-Karma), with a gradient
correlation-length diagnostic and a physical propagation-scale certificate,
validated against synthetic data and three real datasets: optical-mapping
recordings, an EDGAR/ECGI heart+torso case, and (this stage) a MICCAI Left
Atrium 3D mesh.

No model in this repository is retrained by anything described below --
every validation stage forward-evaluates the checkpoints already in
`results/checkpoints/`.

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

See [INSTALL.md](INSTALL.md) for environment setup.

Run everything already reproducible with one command:

```bash
python benchmark_all.py
```

See [ARTIFACT_GUIDE.md](ARTIFACT_GUIDE.md) for what this produces and where,
and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for exactly what's tracked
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

## Constraints honored by this stage

Not modified: `src/solvers/`, `src/models/mlp_pinn.py`, `src/models/chebykan.py`
(+ `chebykan_layer.py`), `src/diagnostics/{gradient_engine,correlation_length,
certificate}.py`, `src/training/`, or any existing stable-training/checkpoint
code. No model was retrained. All new work is additive under `src/data/`,
`src/evaluation/`, `src/utils/`, `scripts/`, `configs/`, `benchmark/`, `paper/`,
plus this file and the three other root-level docs.
