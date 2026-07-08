"""Stage 8.6: independent numerical validation of the Stage 8.5 finding.

Cross-checks the FD solver (src/solvers/aliev_panfilov_fd.py) against a
genuinely independent discretization (src/solvers/aliev_panfilov_fem.py:
P1 finite elements + implicit-diffusion/explicit-reaction time stepping) on a
small benchmark suite, under mesh refinement, to determine whether Stage 8.5's
"block boundary doesn't converge as dx shrinks" finding is solver-specific or
reflects genuine unresolved physics.

Does not touch the training dataset or retrain any model -- this only
validates the numerical ground truth.

Usage:
    python scripts/run_reference_validation.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import gc
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.cardiac_metrics import activation_time_map, conduction_velocity
from src.diagnostics.certificate import certificate, front_width
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.solvers.aliev_panfilov_fem import AlievPanfilovFEMSolver, FEMSolverConfig

OUT_ROOT = REPO_ROOT / "results" / "reference_validation"
DIRS = {name: OUT_ROOT / name for name in ["comparison_tables", "mesh_convergence", "activation_maps"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

DOMAIN_LX = 4.8
DX_VALUES = [0.30, 0.15, 0.075, 0.0375]
T_TOTAL = 80.0
DT_BASE = 0.005  # FD dt at dx=0.15 (matches Stage 8.5); scaled ~dx^2 for others
FEM_DT = 0.01  # fixed: implicit diffusion is unconditionally stable, so FEM's dt doesn't need to shrink with mesh size
K = 8.0

SCENARIOS = {
    "homogeneous": {"tissue_type": "homogeneous", "D_ischemic": None, "patch_bounds": None},
    "ischemic_propagates": {"tissue_type": "ischemic", "D_ischemic": 0.01, "patch_bounds": (0.35, 0.65, 0.3, 0.7)},
    "ischemic_blocks": {"tissue_type": "ischemic", "D_ischemic": 0.001, "patch_bounds": (0.35, 0.65, 0.3, 0.7)},
    "borderline": {"tissue_type": "ischemic", "D_ischemic": 0.003, "patch_bounds": (0.35, 0.65, 0.3, 0.7)},
    # D=0.003 is exactly Stage 8.5's resolution-dependent case: blocked at
    # dx=0.30/0.15, propagated at dx=0.075/0.0375 (results/certificate_investigation/resolution_study/results.csv).
}


def dx_to_fd_dt(dx: float) -> float:
    return DT_BASE * (dx / 0.15) ** 2


def resolve_nx(dx: float) -> int:
    return max(4, int(round(DOMAIN_LX / dx)) + 1)


def run_fd(dx: float, scenario: dict, params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    nx = resolve_nx(dx)
    dt = dx_to_fd_dt(dx)
    cfg = SolverConfig(
        nx=nx, ny=nx, dx=dx, dt=dt,
        D_healthy=1.0 if scenario["tissue_type"] == "homogeneous" else 1.0,
        tissue_type=scenario["tissue_type"],
        D_ischemic=scenario["D_ischemic"] or 0.1,
        patch_bounds=scenario["patch_bounds"] or (0.4, 0.6, 0.4, 0.6),
        t_total=T_TOTAL, save_every=max(1, nx),
    )
    solver = AlievPanfilovSolver(cfg, params, stim)
    result = solver.run()
    act_map = activation_time_map(result["V"], result["t"], threshold=0.5)
    blocked_frac = float(np.isnan(act_map).mean())
    cv = conduction_velocity(act_map, dx, dx)
    D_field = solver.D
    return {
        "solver": "FD", "dx": dx, "nx": nx, "n_dof": nx * nx,
        "blocked": bool(blocked_frac > 0.05), "blocked_fraction": blocked_frac,
        "cv": cv, "act_map": act_map, "D_field": D_field, "wall_time_s": None,
    }


def run_fem(dx: float, scenario: dict, params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    nx = resolve_nx(dx)
    cfg = FEMSolverConfig(
        Lx=DOMAIN_LX, Ly=DOMAIN_LX, nx=nx, ny=nx, dt=FEM_DT,
        D_healthy=1.0,
        tissue_type=scenario["tissue_type"],
        D_ischemic=scenario["D_ischemic"] or 0.1,
        patch_bounds=scenario["patch_bounds"] or (0.4, 0.6, 0.4, 0.6),
        t_total=T_TOTAL, save_every=max(1, nx // 2 or 1),
    )
    solver = AlievPanfilovFEMSolver(cfg, params, stim)
    result = solver.run()
    act_map = activation_time_map(result["V"], result["t"], threshold=0.5)
    blocked_frac = float(np.isnan(act_map).mean())
    # CV via activation-time gradient needs a structured grid; FEM's nodes
    # from init_tensor are laid out as a regular lattice in (x, y) order, so
    # reshape (n_nodes,) -> (ny, nx) is valid here specifically because of how
    # MeshTri.init_tensor orders its nodes (row-major over the tensor grid).
    act_map_2d = act_map.reshape(nx, nx).T if act_map.size == nx * nx else None
    cv = conduction_velocity(act_map_2d, dx, dx) if act_map_2d is not None else float("nan")
    return {
        "solver": "FEM", "dx": dx, "nx": nx, "n_dof": solver.n_nodes,
        "blocked": bool(blocked_frac > 0.05), "blocked_fraction": blocked_frac,
        "cv": cv, "act_map": act_map, "act_map_2d": act_map_2d, "D_field": solver.D_nodal,
        "nodes_x": solver.nodes_x, "nodes_y": solver.nodes_y, "wall_time_s": None,
    }


def run_part2_3_benchmark_suite() -> dict:
    print("\n=== Parts 2-3: Benchmark Suite + Mesh Refinement Comparison ===")
    params = AlievPanfilovParams(k=K)
    stim = StimulusProtocol()

    all_rows = []
    activation_snapshots = {}

    for scenario_name, scenario in SCENARIOS.items():
        print(f"\n-- scenario: {scenario_name} --")
        for dx in DX_VALUES:
            for run_fn, label in [(run_fd, "FD"), (run_fem, "FEM")]:
                t0 = time.time()
                r = run_fn(dx, scenario, params, stim)
                r["wall_time_s"] = time.time() - t0
                r["scenario"] = scenario_name

                D_val = scenario["D_ischemic"] if scenario["D_ischemic"] is not None else 1.0
                w = front_width(D_val, K)
                r["front_width"] = w
                r["cells_per_front"] = w / dx

                print(f"  {label} dx={dx:.4f} (n_dof={r['n_dof']}): blocked={r['blocked']} (frac={r['blocked_fraction']:.3f}), CV={r['cv']}, {r['wall_time_s']:.2f}s")

                all_rows.append({k: v for k, v in r.items() if k not in ("act_map", "act_map_2d", "D_field", "nodes_x", "nodes_y")})

                # Save one activation-map snapshot per scenario at the middle resolution for Part 5's figures.
                if dx == DX_VALUES[1]:
                    activation_snapshots.setdefault(scenario_name, {})[label] = r

                gc.collect()

    fieldnames = sorted({k for r in all_rows for k in r.keys()})
    with open(DIRS["comparison_tables"] / "benchmark_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    return {"rows": all_rows, "snapshots": activation_snapshots}


def make_activation_map_figures(snapshots: dict) -> None:
    print("\n=== Generating activation map comparisons ===")
    for scenario_name, by_solver in snapshots.items():
        fd, fem = by_solver.get("FD"), by_solver.get("FEM")
        if fd is None or fem is None:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        im0 = axes[0].imshow(fd["act_map"].reshape(fd["nx"], fd["nx"]), cmap="viridis", origin="lower")
        axes[0].set_title(f"FD (dx={fd['dx']}, n_dof={fd['n_dof']})\nblocked={fd['blocked']}")
        fig.colorbar(im0, ax=axes[0], label="activation time")

        if fem["act_map_2d"] is not None:
            im1 = axes[1].imshow(fem["act_map_2d"], cmap="viridis", origin="lower")
        else:
            im1 = axes[1].scatter(fem["nodes_x"], fem["nodes_y"], c=fem["act_map"], cmap="viridis", s=8)
        axes[1].set_title(f"FEM (dx={fem['dx']}, n_dof={fem['n_dof']})\nblocked={fem['blocked']}")
        fig.colorbar(im1, ax=axes[1], label="activation time")

        fig.suptitle(f"Activation time: {scenario_name}")
        fig.tight_layout()
        fig.savefig(DIRS["activation_maps"] / f"{scenario_name}.png", dpi=150)
        plt.close(fig)


def make_mesh_convergence_figures(rows: list[dict]) -> None:
    print("\n=== Generating mesh convergence figures ===")
    for scenario_name in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == scenario_name]
        if not sub:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for solver_label, marker in [("FD", "o-"), ("FEM", "s--")]:
            s = sorted([r for r in sub if r["solver"] == solver_label], key=lambda r: -r["dx"])
            if not s:
                continue
            axes[0].plot([r["dx"] for r in s], [r["blocked_fraction"] for r in s], marker, label=solver_label)
            axes[1].plot([r["dx"] for r in s], [r["cv"] if r["cv"] is not None and np.isfinite(r["cv"]) else np.nan for r in s], marker, label=solver_label)
        axes[0].set_xscale("log")
        axes[0].set_xlabel("dx")
        axes[0].set_ylabel("blocked fraction")
        axes[0].set_title(f"{scenario_name}: block behavior vs. resolution")
        axes[0].legend()
        axes[1].set_xscale("log")
        axes[1].set_xlabel("dx")
        axes[1].set_ylabel("conduction velocity")
        axes[1].set_title(f"{scenario_name}: CV vs. resolution")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(DIRS["mesh_convergence"] / f"{scenario_name}_convergence.png", dpi=150)
        plt.close(fig)


def run_part4_convergence_analysis(rows: list[dict]) -> dict:
    print("\n=== Part 4: Convergence Analysis ===")
    analysis = {}
    for scenario_name in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == scenario_name]
        entry = {}
        for solver_label in ["FD", "FEM"]:
            s = sorted([r for r in sub if r["solver"] == solver_label], key=lambda r: -r["dx"])
            block_pattern = [r["blocked"] for r in s]
            cv_values = [r["cv"] for r in s if r["cv"] is not None and np.isfinite(r["cv"])]
            cv_range = (max(cv_values) - min(cv_values)) if len(cv_values) >= 2 else None
            entry[solver_label] = {
                "block_pattern_by_dx": dict(zip([r["dx"] for r in s], block_pattern)),
                "block_pattern_constant": len(set(block_pattern)) == 1,
                "cv_values": cv_values,
                "cv_range": cv_range,
            }
        analysis[scenario_name] = entry
        print(f"  {scenario_name}: FD block pattern constant={entry['FD']['block_pattern_constant']}, FEM block pattern constant={entry['FEM']['block_pattern_constant']}")

    with open(OUT_ROOT / "convergence_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)
    return analysis


if __name__ == "__main__":
    suite = run_part2_3_benchmark_suite()
    make_activation_map_figures(suite["snapshots"])
    make_mesh_convergence_figures(suite["rows"])
    convergence = run_part4_convergence_analysis(suite["rows"])
    print("\nParts 2-4 complete. Building report.md next.")
