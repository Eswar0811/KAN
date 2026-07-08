"""Loader for the generated Aliev-Panfilov train/validation/test datasets.

generate_dataset.py streams each run to its own file rather than one monolithic
train.npz (see that file's docstring for why -- holding all runs of a split in
RAM at once risked swapping a 16GB machine), so a "dataset" is:

    data/generated/<split>_manifest.npz          one row per run (cheap, whole-file load)
    data/generated/<split>/run_%04d.npz          one run's full V/W/D/t fields

This module is the single place that knows how to go from a (split, selector)
pair to a fully-loaded run -- train_pinn.py, and later the evaluation /
grid-sweep / flagship-experiment scripts, all go through it rather than
touching the manifest/run-file layout directly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np


def load_single_run(path: Path) -> dict:
    """Load a run.py-style single-simulation npz (V, W, D, t, dx, dt) -- e.g.
    the output of `python run.py --config configs/ap_homogeneous.yaml`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Generate it first, e.g.:\n  python run.py --config configs/ap_homogeneous.yaml")
    d = np.load(path)
    if "dx" not in d.files:
        raise KeyError(f"{path} has no 'dx' field (produced by an older version of run.py). Regenerate it.")
    return {
        "V": d["V"].astype(np.float32),
        "W": d["W"].astype(np.float32),
        "D": d["D"].astype(np.float32),
        "t": d["t"].astype(np.float32),
        "dx": float(d["dx"]),
    }


def load_manifest(data_dir: Path, split: str) -> dict:
    path = Path(data_dir) / f"{split}_manifest.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate it first:\n  python generate_dataset.py --config configs/dataset_ap.yaml"
        )
    m = np.load(path)
    return {k: m[k] for k in m.files}


def load_run(data_dir: Path, split: str, index: int) -> dict:
    """Load one run's full per-pixel fields plus its manifest metadata.

    Returns V, W, D, t, dx (matching load_single_run's schema, so callers can
    treat a dataset run and a run.py single-run output interchangeably) plus
    activation_time_map / block_region_mask / stimulus_location / meta.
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
        "V": r["V"].astype(np.float32),
        "W": r["W"].astype(np.float32),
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
