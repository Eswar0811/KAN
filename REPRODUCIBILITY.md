# Reproducibility

## What's tracked, and where

Every `python benchmark_all.py` run writes
`results/benchmark/run_summary.json`, containing (Task 14):

| Field | Source |
|---|---|
| `environment.seed` | the `--seed` argument (default `0`), applied via `src/utils/seed.py::set_seed` |
| `environment.git_commit`, `environment.git_dirty` | `src/utils/provenance.py::git_commit_hash` / `git_is_dirty` |
| `environment.torch_version`, `cuda_available`, `cuda_version`, `cudnn_version` | `src/utils/provenance.py::torch_version_info` |
| `environment.platform`, `processor`, `cpu_count`, `max_rss_kb_self`, `total_ram_bytes` | `src/utils/provenance.py::cpu_ram_info` (RAM total needs `psutil`; degrades to `null` without it) |
| `environment.package_versions` | `src/utils/provenance.py::package_versions` (torch, numpy, scipy, matplotlib, pyyaml, meshio, h5py, tifffile, nibabel) |
| `gpu` | `src/utils/benchmark_runner.py::_gpu_info` |
| `peak_rss_kb_children` | cumulative child-process peak RSS across every stage subprocess (`resource.getrusage(RUSAGE_CHILDREN)`) |
| `stages[*].wall_time_s`, `status`, `returncode` | per-stage timing/outcome |

Dataset/checkpoint content hashes and creation timestamps live separately in
`results/artifact_registry.json` (Task 11 -- see ARTIFACT_GUIDE.md), refreshed
by `src/utils/artifact_registry.py::register_manifest_artifacts` at the end
of every `benchmark_all.py` run.

## Git provenance

This repository is git-initialized specifically so `run_summary.json` can
record a real commit hash (it had no `.git` before this stage). If
`git_commit` is `null` in a given run's summary, either `git` wasn't on
`PATH` or the working directory wasn't a git repository at run time --
check `git_dirty` too: a `true` value means uncommitted changes were present,
so the recorded hash reflects the *last commit*, not necessarily the exact
code that ran.

## What "reproducible" means for each stage

- **synthetic_generation, aliev_panfilov, fenton_karma**: these stages'
  underlying experiments involve training (a 21-run degree x seed sweep for
  the grid-sweep stages). Retraining is out of scope for this benchmark
  suite (see the repository-wide "do not retrain" constraint) -- their
  results are frozen as already computed; `benchmark_all.py` verifies they're
  present (`regenerable: false` in `benchmark/manifest.yaml`) rather than
  regenerating them from scratch.
- **optical_mapping, edgar, miccai, certificate_auroc**: pure forward-
  inference/analysis against the existing checkpoints
  (`results/checkpoints/*_stable_final.pt` / `mlp_pinn_ap_homogeneous_final.pt`)
  -- fully reproducible byte-for-byte given the same checkpoint, config, and
  dataset (deterministic seeding via `set_seed`; no stochastic augmentation
  anywhere in the evaluation path).
- **inverse_recovery**: the one stage that genuinely trains a model from
  scratch (a new, independent architecture -- `src/models/inverse_pinn.py`
  -- never the Stable MLP-PINN/ChebyKAN). "Reproducible" here means
  deterministic given the same seed/config (`set_seed` fixes model init,
  electrode sampling, and collocation sampling), not "byte-identical to a
  frozen checkpoint" -- rerunning with `--force` retrains from scratch and
  should converge to numerically close (not necessarily bit-identical, since
  CPU floating-point reduction order isn't guaranteed deterministic across
  runs) results.

## Running from a fresh clone

`data/`, `results/`, and `paper/` are gitignored (large binaries/generated
content) -- a fresh `git clone` has only the directory skeleton
(`.gitkeep` placeholders, e.g. `data/miccai/raw/`), no datasets, and no
checkpoints. Verified behavior of `python benchmark_all.py` in this state:

- **`synthetic_generation`** is `regenerable: true` with no prior output, so
  it will genuinely attempt to regenerate the full synthetic Aliev-Panfilov
  and Fenton-Karma reference datasets from scratch -- this is correct per
  its manifest entry, but can take a long time (many FD-solver simulation
  runs). If you just want to check the suite runs, use
  `--only <stage>` to target a single stage instead of waiting on this one.
- **`aliev_panfilov`, `fenton_karma`** (`regenerable: false`) report
  `frozen_incomplete` immediately (no attempt to retrain) -- expected, since
  their results require the 21-run degree/seed sweep, out of scope for this
  suite.
- **`optical_mapping`, `edgar`, `miccai`** (`regenerable: true`, pure
  inference) will run their discovery/preprocessing steps -- MICCAI's own
  discovery genuinely finds and preprocesses a real dataset if one is
  present at any configured search path (including `~/Downloads`) -- but
  fail once they reach the checkpoint-loading step, since
  `results/checkpoints/*.pt` are gitignored binaries not present in a fresh
  clone. This is expected: `benchmark_all.py` itself does **not** crash --
  each stage's subprocess failure is caught, logged (`status: "failed"`,
  full stderr in `results/benchmark/run_summary.json`), and the run
  continues to aggregation/validation, which cleanly reports every missing
  checkpoint/dataset by name in `results/benchmark/validation_report.json`
  (exit code 1, not an uncaught exception).
- To actually reproduce results, place `results/checkpoints/*.pt` and the
  relevant `data/` contents as described in INSTALL.md, then rerun.

## Reproducing a specific number

1. Check `results/benchmark/run_summary.json` for the git commit + package
   versions that produced it.
2. Check `results/artifact_registry.json` for the dataset/checkpoint SHA-256
   hashes used.
3. `git checkout <that commit>`, reinstall the recorded package versions if
   they differ from your current environment, confirm the dataset/checkpoint
   hashes match, then rerun the relevant stage via
   `python benchmark_all.py --only <stage> --force`.
