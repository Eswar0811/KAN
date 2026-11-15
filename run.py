"""Entry point: run an Aliev-Panfilov FD simulation from a YAML config.

Usage:
    python run.py --config configs/ap_homogeneous.yaml
    python run.py --config configs/ap_ischemic.yaml
"""
from __future__ import annotations

import os

# Must be set before numpy is imported -- see generate_dataset.py for why.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path

import numpy as np
import yaml

from src.solvers.aliev_panfilov_fd import (
    AlievPanfilovParams,
    AlievPanfilovSolver,
    SolverConfig,
    StimulusProtocol,
)
from src.utils.seed import set_seed

REPO_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = REPO_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "defaults" in cfg:
        base_cfg = load_config(CONFIG_DIR / cfg.pop("defaults"))
        cfg = _deep_merge(base_cfg, cfg)
    return cfg


def build_solver(cfg: dict) -> AlievPanfilovSolver:
    grid, time_cfg, diffusion = cfg["grid"], cfg["time"], cfg["diffusion"]
    solver_cfg = SolverConfig(
        nx=grid["nx"],
        ny=grid["ny"],
        dx=grid["dx"],
        dt=time_cfg["dt"],
        D_healthy=diffusion["D_healthy"],
        tissue_type=diffusion["tissue_type"],
        D_ischemic=diffusion["D_ischemic"],
        patch_bounds=tuple(diffusion["patch_bounds"]),
        t_total=time_cfg["t_total"],
        save_every=time_cfg["save_every"],
        seed=cfg["seed"],
    )
    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    return AlievPanfilovSolver(solver_cfg, params, stim)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    set_seed(cfg["seed"])

    solver = build_solver(cfg)
    result = solver.run()

    out_dir = REPO_ROOT / cfg["output"]["save_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg['output']['name']}.npz"
    np.savez_compressed(
        out_path, V=result["V"], W=result["W"], t=result["t"], D=result["D"], dx=result["dx"], dt=result["dt"]
    )
    print(f"Saved {result['V'].shape[0]} frames to {out_path}")


if __name__ == "__main__":
    main()
