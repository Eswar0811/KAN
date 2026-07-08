"""Stage 9, Part 2: generate the Fenton-Karma healthy + smoothly-varying
ischemic dataset, using the exact validated Stage 8.8 methodology
(generate_dataset_v2.py) generalized to the Fenton-Karma solver -- NOT the
old (pre-8.8) discontinuous/binary-patch approach.

Reused unmodified from generate_dataset_v2.py: NX, DX, DT, T_TOTAL,
SAVE_EVERY, INTERFACE_WIDTH, CONDUCTIVITY_PROFILE, and build_smooth_patch_D
itself (a pure-numpy tanh-smoothed D(x, y) field builder with no
Aliev-Panfilov-specific content -- imported directly rather than
copy-pasted). Same on-disk layout (data/generated_fk/<split>/run_%04d.npz +
<split>_manifest.npz), same manifest fields, plus fk_solver_version instead
of fd_solver_version.

(D_ischemic, radius_frac) pairs below are Fenton-Karma's own -- picked by
directly running FentonKarmaSolver (there is no independent FEM cross-check
for Fenton-Karma in this repo, unlike the Aliev-Panfilov FD/FEM agreement
region from Stage 8.7; this is a known, documented scope limitation, not a
silent omission -- see results/fenton_karma/report.md) and confirming a
clean propagate/block verdict at production scale (nx=128, dx=0.15,
width=0.6, matching the Aliev-Panfilov dataset's discretization exactly):
  - propagates: D_ischemic in {0.005, 0.02} at radius_frac in {0.15, 0.30}
    (fraction_activated=1.000, block_present=False in every case tested)
  - blocks: D_ischemic in {0.0002, 0.0005, 0.001} at radius_frac in
    {0.30, 0.32} (block_present=True, fraction_activated in [0.83, 0.94] --
    i.e. a genuine, robust conduction failure localized to the patch
    interior, not a knife-edge/borderline case)

Usage:
    python generate_dataset_fk.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import dataclasses
import gc
import json
from pathlib import Path

import numpy as np

from generate_dataset_v2 import CONDUCTIVITY_PROFILE, DT, DX, INTERFACE_WIDTH, NX, SAVE_EVERY, T_TOTAL, build_smooth_patch_D
from src.diagnostics.cardiac_metrics import activation_time_map, block_present, block_region_mask, conduction_velocity
from src.solvers.aliev_panfilov_fd import SolverConfig, StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams, FentonKarmaSolver
from src.solvers.version_fk import FK_SOLVER_INFO, FK_SOLVER_VERSION

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "data" / "generated_fk"

VALIDATION_REGION = (
    "Stage 9 (direct FentonKarmaSolver sweep, no independent FEM cross-check exists for "
    "Fenton-Karma in this repo -- see the report's scope-limitations note): D_ischemic and "
    "patch_radius_frac combinations verified to give a clean, non-borderline FD propagate/block "
    "verdict at production scale (nx=128, dx=0.15), at interface_width=0.6 (domain units -- "
    "same smoothed tanh transition as the Aliev-Panfilov Stage 8.8 dataset, not a sharp/binary patch)."
)

# Fenton-Karma's own stimulus: shorter pulse than Aliev-Panfilov's default
# (t_off=0.3, not 2.0) -- see configs/reference/fk_reference.yaml's header
# note on why the same amplitude/width_frac needs a shorter duration here.
STIMULUS = StimulusProtocol(amplitude=1.0, width_frac=0.05, t_on=0.0, t_off=0.3)

PROPAGATES_PARAMS = [(0.02, 0.15), (0.005, 0.15), (0.02, 0.30)]
BLOCKS_PARAMS = [(0.001, 0.30), (0.0005, 0.30), (0.0002, 0.32)]


def run_one(tissue_type: str, seed: int, D_ischemic: float | None, radius_frac: float | None) -> dict:
    params = FentonKarmaParams()
    stim = STIMULUS

    if tissue_type == "homogeneous":
        D_field = np.full((NX, NX), 1.0)
    else:
        D_field = build_smooth_patch_D(NX, DX, D_ischemic, radius_frac, INTERFACE_WIDTH)

    solver_cfg = SolverConfig(nx=NX, ny=NX, dx=DX, dt=DT, D_healthy=1.0, tissue_type="homogeneous", t_total=T_TOTAL, save_every=SAVE_EVERY, seed=seed)
    solver = FentonKarmaSolver(solver_cfg, params, stim, D_field_override=D_field)
    result = solver.run()

    act_map = activation_time_map(result["u"], result["t"], threshold=0.5)
    blocked_mask = block_region_mask(act_map)
    has_block = block_present(act_map, solver.stim_mask, min_activated_near_stim=0.5, min_blocked_fraction=0.01)
    cv = conduction_velocity(act_map, DX, DX)

    sim_params = json.dumps({
        "solver": dataclasses.asdict(solver_cfg),
        "model_params": dataclasses.asdict(params),
        "stimulus": dataclasses.asdict(stim),
        "fk_solver_version": FK_SOLVER_VERSION,
    })

    return {
        "u": result["u"].astype(np.float32),
        "v": result["v"].astype(np.float32),
        "w": result["w"].astype(np.float32),
        "D": result["D"].astype(np.float32),
        "t": result["t"].astype(np.float32),
        "activation_time_map": act_map.astype(np.float32),
        "block_region_mask": blocked_mask,
        "stimulus_location": solver.stim_mask,
        "tissue_type": tissue_type,
        "D_ischemic": D_ischemic if D_ischemic is not None else 1.0,
        "patch_bounds": (0.5 - radius_frac, 0.5 + radius_frac, 0.5 - radius_frac, 0.5 + radius_frac) if radius_frac is not None else (0.0, 0.0, 0.0, 0.0),
        "interface_width": INTERFACE_WIDTH if tissue_type == "ischemic" else 0.0,
        "conductivity_profile": CONDUCTIVITY_PROFILE if tissue_type == "ischemic" else "uniform",
        "simulation_parameters": sim_params,
        "conduction_velocity": cv,
        "block_present": has_block,
        "solver_version": FK_SOLVER_VERSION,
        "validation_region": VALIDATION_REGION,
    }


def run_and_save(tissue_type: str, seed: int, D_ischemic, radius_frac, out_path: Path) -> dict:
    result = run_one(tissue_type, seed, D_ischemic, radius_frac)
    np.savez_compressed(
        out_path,
        u=result["u"], v=result["v"], w=result["w"], D=result["D"], t=result["t"],
        activation_time_map=result["activation_time_map"],
        block_region_mask=result["block_region_mask"],
        stimulus_location=result["stimulus_location"],
    )
    meta = {k: result[k] for k in [
        "tissue_type", "D_ischemic", "patch_bounds", "interface_width", "conductivity_profile",
        "conduction_velocity", "block_present", "solver_version", "validation_region", "simulation_parameters",
    ]}
    meta["run_seed"] = seed
    del result
    gc.collect()
    return meta


def build_split(split_name: str, plan: list[tuple], out_dir: Path) -> dict:
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    run_files, metas = [], []
    for i, (tissue_type, seed, D_ischemic, radius_frac) in enumerate(plan):
        run_file = f"{split_name}/run_{i:04d}.npz"
        print(f"[{split_name}] run {i + 1}/{len(plan)} ({tissue_type}, seed={seed}) -> {run_file}")
        meta = run_and_save(tissue_type, seed, D_ischemic, radius_frac, out_dir / run_file)
        run_files.append(run_file)
        metas.append(meta)

    return {
        "run_file": np.array(run_files),
        "run_seed": np.array([m["run_seed"] for m in metas]),
        "tissue_type": np.array([m["tissue_type"] for m in metas]),
        "D_ischemic": np.array([m["D_ischemic"] for m in metas]),
        "patch_bounds": np.array([m["patch_bounds"] for m in metas]),
        "interface_width": np.array([m["interface_width"] for m in metas]),
        "conductivity_profile": np.array([m["conductivity_profile"] for m in metas]),
        "conduction_velocity": np.array([m["conduction_velocity"] for m in metas]),
        "block_present": np.array([m["block_present"] for m in metas]),
        "solver_version": np.array([m["solver_version"] for m in metas]),
        "validation_region": np.array([m["validation_region"] for m in metas]),
        "simulation_parameters": np.array([m["simulation_parameters"] for m in metas]),
    }


def main() -> None:
    print(f"FK solver version: {FK_SOLVER_VERSION}")
    print(f"Boundary condition: {FK_SOLVER_INFO['boundary_condition']}")

    splits = {
        "train": [("homogeneous", 0, None, None)] + [("ischemic", 10 + i, *p) for i, p in enumerate(PROPAGATES_PARAMS)] + [("ischemic", 20 + i, *p) for i, p in enumerate(BLOCKS_PARAMS)],
        "validation": [("homogeneous", 1, None, None), ("ischemic", 30, *PROPAGATES_PARAMS[0]), ("ischemic", 31, *BLOCKS_PARAMS[0])],
        "test": [("homogeneous", 2, None, None), ("ischemic", 40, *PROPAGATES_PARAMS[1]), ("ischemic", 41, *BLOCKS_PARAMS[1])],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, plan in splits.items():
        manifest = build_split(split_name, plan, OUT_DIR)
        manifest_path = OUT_DIR / f"{split_name}_manifest.npz"
        np.savez_compressed(manifest_path, **manifest)
        print(f"Saved {split_name} manifest ({len(manifest['run_file'])} runs) -> {manifest_path}")


if __name__ == "__main__":
    main()
