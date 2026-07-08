"""Loader for the generated Fenton-Karma train/validation/test datasets --
Stage 9's generalization of src/utils/dataset.py to a 3-variable (u, v, w)
state. Same on-disk layout and manifest/run-file split rationale (see that
module's docstring), stored under a separate data/generated_fk/ root so the
Fenton-Karma dataset never collides with the Aliev-Panfilov one:

    data/generated_fk/<split>_manifest.npz          one row per run
    data/generated_fk/<split>/run_%04d.npz          one run's full u/v/w/D/t fields

This module intentionally duplicates src/utils/dataset.py's structure rather
than parameterizing it over field names: load_run's schema (V, W vs. u, v, w)
is part of each PDE's own data contract, and keeping the two loaders
separate means neither model's training/evaluation code has to know the
other model's field names exist.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np


def load_manifest(data_dir: Path, split: str) -> dict:
    path = Path(data_dir) / f"{split}_manifest.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Generate it first:\n  python generate_dataset_fk.py")
    m = np.load(path)
    return {k: m[k] for k in m.files}


def load_run(data_dir: Path, split: str, index: int) -> dict:
    """Load one run's full per-pixel fields plus its manifest metadata.

    Returns u, v, w, D, t, dx plus activation_time_map / block_region_mask /
    stimulus_location / meta -- the Fenton-Karma analogue of
    src/utils/dataset.py's load_run.
    """
    data_dir = Path(data_dir)
    manifest = load_manifest(data_dir, split)
    n_runs = len(manifest["run_file"])
    if not (0 <= index < n_runs):
        raise IndexError(f"split '{split}' has {n_runs} runs, index {index} out of range")

    run_path = data_dir / str(manifest["run_file"][index])
    r = np.load(run_path)

    meta = {k: manifest[k][index] for k in manifest if k != "run_file"}
    meta["simulation_parameters"] = json.loads(str(meta["simulation_parameters"]))
    dx = meta["simulation_parameters"]["solver"]["dx"]

    return {
        "u": r["u"].astype(np.float32),
        "v": r["v"].astype(np.float32),
        "w": r["w"].astype(np.float32),
        "D": r["D"].astype(np.float32),
        "t": r["t"].astype(np.float32),
        "dx": float(dx),
        "activation_time_map": r["activation_time_map"],
        "block_region_mask": r["block_region_mask"],
        "stimulus_location": r["stimulus_location"],
        "meta": meta,
        "run_path": run_path,
    }


def select_run(
    data_dir: Path,
    split: str,
    index: Optional[int] = None,
    tissue_type: Optional[str] = None,
    block_present: Optional[bool] = None,
) -> dict:
    """Pick a run by explicit index, or the first run (in manifest order) matching
    the given tissue_type / block_present filters. Deterministic given the manifest,
    so the same config always resolves to the same physical instance.
    """
    if index is not None:
        return load_run(data_dir, split, index)

    manifest = load_manifest(data_dir, split)
    n_runs = len(manifest["run_file"])
    for i in range(n_runs):
        if tissue_type is not None and str(manifest["tissue_type"][i]) != tissue_type:
            continue
        if block_present is not None and bool(manifest["block_present"][i]) != block_present:
            continue
        return load_run(data_dir, split, i)

    raise ValueError(f"No run in split '{split}' matches tissue_type={tissue_type!r}, block_present={block_present!r}")
