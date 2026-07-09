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
- **optical_mapping, edgar, miccai**: pure forward-inference against the
  existing checkpoints (`results/checkpoints/*_stable_final.pt` /
  `mlp_pinn_ap_homogeneous_final.pt`) -- fully reproducible byte-for-byte
  given the same checkpoint, config, and dataset (deterministic seeding via
  `set_seed`; no stochastic augmentation anywhere in the evaluation path).

## Reproducing a specific number

1. Check `results/benchmark/run_summary.json` for the git commit + package
   versions that produced it.
2. Check `results/artifact_registry.json` for the dataset/checkpoint SHA-256
   hashes used.
3. `git checkout <that commit>`, reinstall the recorded package versions if
   they differ from your current environment, confirm the dataset/checkpoint
   hashes match, then rerun the relevant stage via
   `python benchmark_all.py --only <stage> --force`.
