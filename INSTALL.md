# Install

## Requirements

```bash
pip install -r requirements.txt
```

Core dependencies: `torch>=2.0, numpy, scipy, matplotlib, pyyaml, pytest,
tifffile, h5py, meshio`.

Optional, only needed for specific stages:

```bash
pip install nibabel        # MICCAI segmentation volumes (.nii/.nii.gz) -- surface meshes alone don't need this
pip install pynrrd         # MICCAI segmentation volumes (.nrrd) -- the real 2018 MICCAI LA Segmentation Challenge download's actual format
pip install scikit-image   # Marching Cubes volume-to-surface-mesh conversion (Case B: dataset ships a segmentation volume, no mesh)
pip install psutil         # more precise RAM/host reporting in the benchmark suite (falls back gracefully without it)
```

`requirements-extra.txt` (`pykan, deepxde, pyvista, wandb`) is not required
by anything in this stage.

## Environment variables

Every entry-point script sets these defensively at import time (before
`torch` is imported), to avoid a common macOS OpenMP double-init crash and
keep CPU-only runs single-threaded/deterministic:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
```

You shouldn't need to set these yourself -- they're set automatically -- but
if you see an OpenMP init error running something standalone (e.g. `python -c
"import torch"`), set `KMP_DUPLICATE_LIB_OK=TRUE` first.

## Existing datasets / checkpoints

These already exist in this repository (large, gitignored -- see
REPRODUCIBILITY.md for checksums):

| Location | Contents |
|---|---|
| `data/generated/`, `data/generated_fk/` | Synthetic Aliev-Panfilov / Fenton-Karma FD reference runs |
| `data/edgar/Charles_PSTOV-12-07-29/`, `data/processed/edgar/Charles_PSTOV-12-07-29/` | Real EDGAR/ECGI heart+torso case (raw + preprocessed) |
| `data/optical_mapping/`, `data/processed/optical_mapping/` | Real optical-mapping recordings (raw + preprocessed) |
| `results/checkpoints/*.pt` | Trained MLP-PINN / ChebyKAN checkpoints (see REPRODUCIBILITY.md for which `_stable` variant is used and why) |

## Adding a MICCAI Left Atrium dataset

No dataset is bundled with this repository, but the pipeline (Stage 12A) has
been validated against a real download of the **2018 MICCAI Left Atrium
Segmentation Challenge** (a 155-case archive of `.nrrd` volumes -- see
`results/miccai/loader_validation.md` for the full validation report and
every compatibility fix this required).

1. Obtain a case in one of two forms:
   - **Case A -- a surface mesh already**: `.vtk`/`.vtu`/`.stl`/`.obj`/`.ply`,
     optionally with a scar-label scalar field.
   - **Case B -- a segmentation volume, no mesh** (the real MICCAI download's
     actual shape): `.nii`/`.nii.gz`/`.nrrd`. Automatically converted to a
     surface mesh via Marching Cubes (`src/data/miccai_geometry.py::
     segmentation_to_surface_mesh`) -- requires `pynrrd`/`nibabel` (whichever
     matches the format) and `scikit-image`, see above.
2. Place it under `data/miccai/raw/`, or anywhere under `~/Downloads` --
   discovery is automatic and searches both by default (`search_paths` in
   `configs/miccai_preprocessing.yaml`), including a bounded scan for a
   multi-patient archive (`<root>/Training Set|Testing Set/<case_id>/`),
   automatically choosing the first complete case.
3. Run, in order:
   ```bash
   python scripts/inspect_miccai_dataset.py
   python scripts/preprocess_miccai.py
   python scripts/run_miccai_validation.py
   python scripts/write_miccai_loader_validation.py  # loader_validation.md
   ```

Discovery is automatic (file extension + actual scalar-field contents, never
filename convention) -- see `src/data/miccai_loader.py`.

## Running the benchmark suite

```bash
python benchmark_all.py                # everything, skipping what's already complete
python benchmark_all.py --only miccai   # a single stage
python benchmark_all.py --force         # rerun regenerable stages even if complete
```

See `benchmark/manifest.yaml` for exactly what each stage needs/produces,
and [ARTIFACT_GUIDE.md](ARTIFACT_GUIDE.md) for the full output layout.
