"""Generate train/val/test Aliev-Panfilov datasets from a YAML config.

Each split runs several simulations, randomly sampling tissue conditions
(homogeneous vs. ischemic-patch, patch location/size/conductivity) per run.
Runs are streamed to disk one at a time: a single run's V/W frames are
tens-to-hundreds of MB, and holding dozens of them in RAM simultaneously (as
an earlier version of this script did, via one np.stack over the whole split)
risks swapping a machine with limited RAM to a crawl. Layout:

    data/generated/<split>/run_%04d.npz   per-run fields, float32:
        V, W                 (n_frames, ny, nx)
        D                    (ny, nx)
        t                    (n_frames,)
        activation_time_map  (ny, nx)   NaN where never activated
        block_region_mask    (ny, nx)   bool
        stimulus_location    (ny, nx)   bool

    data/generated/<split>_manifest.npz   one row per run, cheap to load whole:
        run_file, run_seed, tissue_type, D_ischemic, patch_bounds,
        conduction_velocity, block_present, simulation_parameters (JSON string)

Usage:
    python generate_dataset.py --config configs/dataset_ap.yaml
"""
from __future__ import annotations

import os

# Must be set before numpy is imported: on this machine numpy/scipy pull in a
# second OpenMP runtime, and without this numpy aborts immediately with
# "OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already
# initialized" (exit 134) instead of running.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import dataclasses
import gc
import json
from pathlib import Path

import numpy as np
import yaml

from src.diagnostics.cardiac_metrics import (
    activation_time_map as compute_activation_time_map,
    block_present as compute_block_present,
    block_region_mask as compute_block_region_mask,
    conduction_velocity as compute_conduction_velocity,
)
from src.solvers.aliev_panfilov_fd import (
    AlievPanfilovParams,
    AlievPanfilovSolver,
    SolverConfig,
    StimulusProtocol,
)
from src.utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parent


def sample_diffusion(cfg_diff: dict, rng: np.random.Generator) -> dict:
    """Sample one run's tissue conditions: homogeneous, or an ischemic patch
    with randomized conductivity, size, and center."""
    if rng.random() >= cfg_diff["p_ischemic"]:
        return {
            "tissue_type": "homogeneous",
            "D_healthy": cfg_diff["D_healthy"],
            "D_ischemic": cfg_diff["D_healthy"],
            "patch_bounds": (0.0, 0.0, 0.0, 0.0),
        }

    d_lo, d_hi = cfg_diff["D_ischemic_range"]
    size_lo, size_hi = cfg_diff["patch_size_range"]
    ctr_lo, ctr_hi = cfg_diff["patch_center_range"]

    size = rng.uniform(size_lo, size_hi)
    cx, cy = rng.uniform(ctr_lo, ctr_hi, size=2)
    x0, x1 = np.clip([cx - size / 2, cx + size / 2], 0.0, 1.0)
    y0, y1 = np.clip([cy - size / 2, cy + size / 2], 0.0, 1.0)

    # Conduction block is a sharp threshold in D_ischemic, not a smooth function
    # of it (empirically ~D<0.0035 blocks, ~D>=0.004 doesn't, for this model/grid) --
    # log-uniform sampling gives both regimes real coverage instead of a linear
    # draw over [d_lo, d_hi] almost always landing in the "no block" tail.
    D_ischemic = float(10 ** rng.uniform(np.log10(d_lo), np.log10(d_hi)))

    return {
        "tissue_type": "ischemic",
        "D_healthy": cfg_diff["D_healthy"],
        "D_ischemic": D_ischemic,
        "patch_bounds": (float(x0), float(x1), float(y0), float(y1)),
    }


def run_one(cfg: dict, run_seed: int) -> dict:
    rng = np.random.default_rng(run_seed)
    diff_sample = sample_diffusion(cfg["diffusion"], rng)

    grid, time_cfg = cfg["grid"], cfg["time"]
    solver_cfg = SolverConfig(
        nx=grid["nx"],
        ny=grid["ny"],
        dx=grid["dx"],
        dt=time_cfg["dt"],
        D_healthy=diff_sample["D_healthy"],
        tissue_type=diff_sample["tissue_type"],
        D_ischemic=diff_sample["D_ischemic"],
        patch_bounds=diff_sample["patch_bounds"],
        t_total=time_cfg["t_total"],
        save_every=time_cfg["save_every"],
        seed=run_seed,
    )
    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])

    solver = AlievPanfilovSolver(solver_cfg, params, stim)
    result = solver.run()

    metrics_cfg = cfg["metrics"]
    act_map = compute_activation_time_map(result["V"], result["t"], metrics_cfg["activation_threshold"])
    blocked = compute_block_region_mask(act_map)
    has_block = compute_block_present(
        act_map,
        solver.stim_mask,
        metrics_cfg["min_activated_near_stim"],
        metrics_cfg["min_blocked_fraction"],
    )
    cv = compute_conduction_velocity(act_map, solver_cfg.dx, solver_cfg.dx)

    sim_params = json.dumps(
        {
            "solver": dataclasses.asdict(solver_cfg),
            "model_params": dataclasses.asdict(params),
            "stimulus": dataclasses.asdict(stim),
        }
    )

    return {
        "V": result["V"].astype(np.float32),
        "W": result["W"].astype(np.float32),
        "D": result["D"].astype(np.float32),
        "t": result["t"].astype(np.float32),
        "activation_time_map": act_map.astype(np.float32),
        "block_region_mask": blocked,
        "stimulus_location": solver.stim_mask,
        "tissue_type": diff_sample["tissue_type"],
        "D_ischemic": diff_sample["D_ischemic"],
        "patch_bounds": diff_sample["patch_bounds"],
        "simulation_parameters": sim_params,
        "conduction_velocity": cv,
        "block_present": has_block,
    }


def run_and_save(cfg: dict, run_seed: int, out_path: Path) -> dict:
    """Run one simulation, stream its heavy per-pixel fields straight to
    out_path, and return only the small scalar/metadata fields for the
    split-level manifest. Freeing `result` here (rather than after the whole
    split finishes) is what keeps peak memory to ~1 run instead of ~n_runs.
    """
    result = run_one(cfg, run_seed)

    np.savez_compressed(
        out_path,
        V=result["V"],
        W=result["W"],
        D=result["D"],
        t=result["t"],
        activation_time_map=result["activation_time_map"],
        block_region_mask=result["block_region_mask"],
        stimulus_location=result["stimulus_location"],
    )

    meta = {
        "run_seed": run_seed,
        "tissue_type": result["tissue_type"],
        "D_ischemic": result["D_ischemic"],
        "patch_bounds": result["patch_bounds"],
        "conduction_velocity": result["conduction_velocity"],
        "block_present": result["block_present"],
        "simulation_parameters": result["simulation_parameters"],
    }
    del result
    gc.collect()
    return meta


def build_split(cfg: dict, split_name: str, split_cfg: dict, out_dir: Path) -> dict:
    n_runs = split_cfg["n_runs"]
    rng = np.random.default_rng(split_cfg["seed"])
    run_seeds = rng.integers(0, 2**31 - 1, size=n_runs)

    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    run_files, metas = [], []
    for i, run_seed in enumerate(run_seeds):
        run_file = f"{split_name}/run_{i:04d}.npz"
        print(f"[{split_name}] run {i + 1}/{n_runs} (seed={run_seed}) -> {run_file}")
        metas.append(run_and_save(cfg, int(run_seed), out_dir / run_file))
        run_files.append(run_file)

    return {
        "run_file": np.array(run_files),
        "run_seed": np.array([m["run_seed"] for m in metas]),
        "tissue_type": np.array([m["tissue_type"] for m in metas]),
        "D_ischemic": np.array([m["D_ischemic"] for m in metas]),
        "patch_bounds": np.array([m["patch_bounds"] for m in metas]),
        "conduction_velocity": np.array([m["conduction_velocity"] for m in metas]),
        "block_present": np.array([m["block_present"] for m in metas]),
        "simulation_parameters": np.array([m["simulation_parameters"] for m in metas]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    out_dir = REPO_ROOT / cfg["output"]["save_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_cfg in cfg["splits"].items():
        manifest = build_split(cfg, split_name, split_cfg, out_dir)
        manifest_path = out_dir / f"{split_name}_manifest.npz"
        np.savez_compressed(manifest_path, **manifest)
        print(f"Saved {split_name} manifest ({len(manifest['run_file'])} runs) -> {manifest_path}")


if __name__ == "__main__":
    main()
