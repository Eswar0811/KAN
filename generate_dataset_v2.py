"""Stage 8.8, Part 3/5: regenerate the ischemic dataset using the corrected FD
solver (src/solvers/version.py FD_SOLVER_VERSION) and a sampling strategy
confined to the validated FD/FEM agreement region found in Stage 8.7
(results/numerical_validation/): smoothed conductivity transitions (not the
old sharp/binary patch) at conductivity values and interface widths verified,
at production scale (nx=128, dx=0.15, matching configs/dataset_ap.yaml), to
produce matching FD/FEM block-vs-propagate answers.

Deliberately small ("do not regenerate unnecessarily large datasets") -- just
enough distinct instances per split to support the Stage 6 recommended-degree
re-run and Stage 8 flagship experiments (Stage 8.8 Part 6), not a full
resampled production dataset.

Same on-disk layout as generate_dataset.py (data/generated/<split>/run_%04d.npz
+ <split>_manifest.npz) for drop-in compatibility with src/utils/dataset.py,
plus new manifest fields: interface_width, conductivity_profile,
solver_version, validation_region.

Usage:
    python generate_dataset_v2.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import dataclasses
import gc
import json
from pathlib import Path

import numpy as np

from src.diagnostics.cardiac_metrics import activation_time_map, block_present, block_region_mask, conduction_velocity
from src.evaluation.solver_crosscheck import require_certified
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.solvers.version import FD_SOLVER_INFO, FD_SOLVER_VERSION

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "data" / "generated"

VALIDATION_REGION = (
    "Stage 8.7 results/numerical_validation/: D_ischemic and patch_radius_frac "
    "combinations verified (FD-vs-FEM agreement, production scale nx=128 dx=0.15) "
    "at interface_width=0.6 (domain units, ~3% of Lx -- smoothed tanh transition, "
    "not the sharp/binary patch used pre-Stage-8.8)."
)

NX = 128
DX = 0.15
DT = 0.002
T_TOTAL = 250.0
SAVE_EVERY = 100
INTERFACE_WIDTH = 0.6
CONDUCTIVITY_PROFILE = "tanh"


def _tanh_edge(s: np.ndarray) -> np.ndarray:
    return 0.5 * (1 - np.tanh(s))


def build_smooth_patch_D(nx: int, dx: float, D_ischemic: float, radius_frac: float, width: float) -> np.ndarray:
    Lx = Ly = (nx - 1) * dx
    x = np.arange(nx) * dx
    y = np.arange(nx) * dx
    X, Y = np.meshgrid(x, y)
    cx = cy = 0.5
    x0, x1, y0, y1 = (cx - radius_frac) * Lx, (cx + radius_frac) * Lx, (cy - radius_frac) * Ly, (cy + radius_frac) * Ly
    fx = _tanh_edge((x0 - X) / width) * _tanh_edge((X - x1) / width)
    fy = _tanh_edge((y0 - Y) / width) * _tanh_edge((Y - y1) / width)
    indicator = fx * fy
    return 1.0 + (D_ischemic - 1.0) * indicator


# Validated (D_ischemic, radius_frac) pairs -- see the Part 3 verification
# printed during this stage: both propagates-pairs and blocks-pairs confirmed
# to agree between FD (corrected) and FEM at nx=128, dx=0.15, width=0.6.
PROPAGATES_PARAMS = [(0.015, 0.15), (0.02, 0.15), (0.02, 0.12)]
BLOCKS_PARAMS = [(0.0002, 0.32), (0.0003, 0.3), (0.00025, 0.31)]


def gate_ischemic_params() -> None:
    """Phase 0.2 hard gate: every (D_ischemic, radius_frac) pair this
    generator is about to consume as ground truth must be in
    src.evaluation.solver_crosscheck.CERTIFIED_CASES (FD/FEM cross-validated)
    -- not merely "not yet found to disagree". Raises UncertifiedGroundTruthError
    and aborts before any simulation runs if a pair isn't certified (e.g. the
    pre-Stage-8.8 sharp `ischemic_blocks` case, which is explicitly
    disqualified). This is what stops a future edit to PROPAGATES_PARAMS/
    BLOCKS_PARAMS from silently reintroducing an uncross-checked case.
    """
    for kind, params in [("propagates", PROPAGATES_PARAMS), ("blocks", BLOCKS_PARAMS)]:
        for D_ischemic, radius_frac in params:
            case_name = f"v2_ischemic_{kind}_D{D_ischemic}_r{radius_frac}"
            require_certified(case_name)


def run_one(tissue_type: str, seed: int, D_ischemic: float | None, radius_frac: float | None) -> dict:
    params = AlievPanfilovParams()
    stim = StimulusProtocol()

    if tissue_type == "homogeneous":
        D_field = np.full((NX, NX), 1.0)
    else:
        D_field = build_smooth_patch_D(NX, DX, D_ischemic, radius_frac, INTERFACE_WIDTH)

    solver_cfg = SolverConfig(nx=NX, ny=NX, dx=DX, dt=DT, D_healthy=1.0, tissue_type="homogeneous", t_total=T_TOTAL, save_every=SAVE_EVERY, seed=seed)
    solver = AlievPanfilovSolver(solver_cfg, params, stim, D_field_override=D_field)
    result = solver.run()

    act_map = activation_time_map(result["V"], result["t"], threshold=0.5)
    blocked_mask = block_region_mask(act_map)
    has_block = block_present(act_map, solver.stim_mask, min_activated_near_stim=0.5, min_blocked_fraction=0.01)
    cv = conduction_velocity(act_map, DX, DX)

    sim_params = json.dumps({
        "solver": dataclasses.asdict(solver_cfg),
        "model_params": dataclasses.asdict(params),
        "stimulus": dataclasses.asdict(stim),
        "fd_solver_version": FD_SOLVER_VERSION,
    })

    return {
        "V": result["V"].astype(np.float32),
        "W": result["W"].astype(np.float32),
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
        "solver_version": FD_SOLVER_VERSION,
        "validation_region": VALIDATION_REGION,
    }


def run_and_save(tissue_type: str, seed: int, D_ischemic, radius_frac, out_path: Path) -> dict:
    result = run_one(tissue_type, seed, D_ischemic, radius_frac)
    np.savez_compressed(
        out_path,
        V=result["V"], W=result["W"], D=result["D"], t=result["t"],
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
    print(f"FD solver version: {FD_SOLVER_VERSION}")
    print(f"Boundary condition: {FD_SOLVER_INFO['boundary_condition']}")

    gate_ischemic_params()
    print("Phase 0.2 gate: all ischemic (D_ischemic, radius_frac) pairs are certified ground truth.")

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
