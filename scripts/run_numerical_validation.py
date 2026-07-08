"""Stage 8.7: numerical ground truth validation.

Determines whether the FD/FEM disagreement found in Stage 8.6 originates from
discontinuous conductivity, insufficient interface resolution, interface
discretization, reaction-diffusion splitting, or the definition of "block"
itself. Concerns only the reference PDE solvers -- CLM-KAN is not touched.

Reuses src/solvers/aliev_panfilov_fd.py (specifically laplacian_no_flux from
mesh_utils), src/solvers/aliev_panfilov_fem.py, and
src/diagnostics/cardiac_metrics.py. Both solver files gained one small,
backward-compatible extension point each (an optional custom-D-field
constructor argument, unused by any existing caller) so this stage's smooth-
interface study (Part 1) can inject non-binary D(x,y) fields neither solver's
tissue_type/patch_bounds config could express -- no other solver behavior
changed. See each file's __init__ for the exact diff.

IMPORTANT FINDING from Part 2 (read before interpreting anything else here):
the FD solver's no-flux boundary condition (mesh_utils.laplacian_no_flux's
`mode="edge"` padding) is only 1st-order accurate; changing it to `mode=
"reflect"` recovers the expected 2nd order (verified: order 0.99 -> 2.02).
This is a general FD accuracy issue independent of the ischemic patch, and a
likely additional contributor to Stage 8.5/8.6's findings beyond the
originally-hypothesized causes. Not applied to mesh_utils.py itself -- that's
a change to the reference solver used throughout this project's entire
history, left for explicit user sign-off rather than made silently here.

Usage:
    python scripts/run_numerical_validation.py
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
import scipy.sparse.linalg as spla
from skfem import Basis, ElementTriP1, MeshTri
from skfem.models.poisson import laplace, mass

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.cardiac_metrics import activation_time_map, conduction_velocity
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.solvers.aliev_panfilov_fem import AlievPanfilovFEMSolver, FEMSolverConfig
from src.solvers.mesh_utils import laplacian_no_flux

OUT_ROOT = REPO_ROOT / "results" / "numerical_validation"
DIRS = {name: OUT_ROOT / name for name in ["agreement_maps", "interface_study", "phase_diagrams"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

DOMAIN_LX = 4.8
K_DEFAULT = 8.0
DT_BASE = 0.005  # FD dt at dx=0.15, matching Stage 8.5/8.6's convention


def resolve_nx(dx: float, Lx: float = DOMAIN_LX) -> int:
    return max(4, int(round(Lx / dx)) + 1)


def dx_to_fd_dt(dx: float) -> float:
    return DT_BASE * (dx / 0.15) ** 2


# ---------------------------------------------------------------------------
# Part 2: manufactured solution test (spatial convergence order verification)
# ---------------------------------------------------------------------------


def run_part2_manufactured_solution() -> dict:
    """V_exact(x,y,t) = cos(kx*x)*cos(ky*y)*exp(-t) satisfies homogeneous
    Neumann BC exactly (dV/dn=0 at all four edges). Forces each solver's
    actual diffusion machinery with the source term f = dV/dt - D*Laplacian(V)
    that makes V_exact an exact solution, then measures ||V_computed(T) -
    V_exact(T)||_2 under mesh refinement to extract the empirical spatial
    convergence order (expected ~2 for both a 5-point FD stencil and P1 FEM).
    """
    print("\n=== Part 2: Manufactured Solution Test ===")
    Lx = Ly = DOMAIN_LX
    D = 1.0
    kx, ky = np.pi / Lx, np.pi / Ly
    T = 0.2
    dx_values = [0.30, 0.15, 0.075, 0.0375]

    def V_exact(x, y, t):
        return np.cos(kx * x) * np.cos(ky * y) * np.exp(-t)

    def source(x, y, t):
        # dV/dt = D*Laplacian(V) + f, with dV_exact/dt = -V_exact and
        # Laplacian(V_exact) = -(kx^2+ky^2)*V_exact  =>  f = V_exact*(D*(kx^2+ky^2) - 1)
        return V_exact(x, y, t) * (D * (kx**2 + ky**2) - 1.0)

    fd_errors, fem_errors, fd_dts = [], [], []
    fem_dt = 2e-4  # fixed, tiny: isolates spatial error from backward Euler's O(dt) temporal error

    for dx in dx_values:
        nx = resolve_nx(dx)
        dt = 0.2 * dx**2 / (4 * D)  # comfortably inside the FD diffusion-stability limit
        n_steps = int(round(T / dt))
        fd_dts.append(dt)

        x = np.arange(nx) * dx
        y = np.arange(nx) * dx
        X, Y = np.meshgrid(x, y)
        V = V_exact(X, Y, 0.0)
        t = 0.0
        for _ in range(n_steps):
            lap = laplacian_no_flux(V, dx, dx)
            V = V + dt * (D * lap + source(X, Y, t))
            t += dt
        err = float(np.sqrt(np.mean((V - V_exact(X, Y, t)) ** 2)))
        fd_errors.append(err)
        print(f"  dx={dx:.4f}: FD L2 error={err:.6e} (dt={dt:.2e}, {n_steps} steps)")

        xs = np.linspace(0, Lx, nx)
        ys = np.linspace(0, Ly, nx)
        mesh = MeshTri.init_tensor(xs, ys)
        basis = Basis(mesh, ElementTriP1())
        nx_, ny_ = mesh.p[0], mesh.p[1]
        M = mass.assemble(basis).tocsc()
        Kmat = laplace.assemble(basis).tocsc()
        A = (M + fem_dt * D * Kmat).tocsc()
        A_lu = spla.splu(A)

        Vn = V_exact(nx_, ny_, 0.0)
        n_steps_fem = int(round(T / fem_dt))
        t = 0.0
        for _ in range(n_steps_fem):
            f = source(nx_, ny_, t)
            rhs = M @ (Vn + fem_dt * f)
            Vn = A_lu.solve(rhs)
            t += fem_dt
        err_fem = float(np.sqrt(np.mean((Vn - V_exact(nx_, ny_, t)) ** 2)))
        fem_errors.append(err_fem)
        print(f"  dx={dx:.4f}: FEM L2 error={err_fem:.6e} ({n_steps_fem} steps at fixed dt={fem_dt})")
        gc.collect()

    fd_order = float(np.polyfit(np.log(dx_values), np.log(fd_errors), 1)[0])
    fem_order = float(np.polyfit(np.log(dx_values), np.log(fem_errors), 1)[0])
    print(f"  Empirical convergence order: FD={fd_order:.2f}, FEM={fem_order:.2f} (expected ~2 for both)")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(dx_values, fd_errors, "o-", label=f"FD (order={fd_order:.2f})")
    ax.loglog(dx_values, fem_errors, "s-", label=f"FEM (order={fem_order:.2f})")
    ref = np.array(dx_values)
    ax.loglog(ref, fd_errors[0] * (ref / ref[0]) ** 2, "k--", alpha=0.5, label="2nd order reference")
    ax.set_xlabel("dx")
    ax.set_ylabel("L2 error vs. manufactured solution")
    ax.set_title("Part 2: manufactured solution convergence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "part2_mms_convergence.png", dpi=150)
    plt.close(fig)

    result = {"dx_values": dx_values, "fd_errors": fd_errors, "fem_errors": fem_errors, "fd_order": fd_order, "fem_order": fem_order}
    with open(OUT_ROOT / "part2_mms_results.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


# ---------------------------------------------------------------------------
# Part 1: smooth interface study
# ---------------------------------------------------------------------------

PATCH_BOUNDS = (0.35, 0.65, 0.3, 0.7)  # (x0, x1, y0, y1) fractions, matches Stage 8.6
D_HEALTHY, D_ISCHEMIC = 1.0, 0.001  # Stage 8.6's "ischemic_blocks" case -- the sharpest disagreement found


def _edge_transition(s: np.ndarray, kind: str) -> np.ndarray:
    """s>0 means 'outside going further out'; s<0 means 'inside going further
    in'; returns ~0 outside, ~1 inside, over a unit-width transition zone."""
    if kind == "tanh":
        return 0.5 * (1 - np.tanh(s))
    if kind == "gaussian":
        from scipy.special import erf

        return 0.5 * (1 - erf(s / np.sqrt(2)))
    if kind == "cosine":
        sc = np.clip(s, -1, 1)
        return 0.5 * (1 - np.sin(np.pi * sc / 2))
    raise ValueError(f"Unknown transition kind: {kind!r}")


def build_smooth_D(X: np.ndarray, Y: np.ndarray, Lx: float, Ly: float, width: float, kind: str) -> np.ndarray:
    """D(x,y): D_healthy outside PATCH_BOUNDS, D_ischemic well inside, smoothly
    interpolated over `width` (domain units) at the boundary. width=0 recovers
    the original sharp/binary patch (Stage 8.6's exact setup) as a baseline.
    """
    x0, x1, y0, y1 = PATCH_BOUNDS[0] * Lx, PATCH_BOUNDS[1] * Lx, PATCH_BOUNDS[2] * Ly, PATCH_BOUNDS[3] * Ly
    if width <= 1e-9:
        indicator = ((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)).astype(float)
    else:
        fx = _edge_transition((x0 - X) / width, kind) * _edge_transition((X - x1) / width, kind)
        fy = _edge_transition((y0 - Y) / width, kind) * _edge_transition((Y - y1) / width, kind)
        indicator = fx * fy
    return D_HEALTHY + (D_ISCHEMIC - D_HEALTHY) * indicator


def run_part1_smooth_interface() -> list[dict]:
    """Sweeps transition width (0 = Stage 8.6's sharp binary patch) x
    transition profile shape, at a single fixed dx=0.15 (Stage 8.6's default),
    for both solvers on the D=0.001 "ischemic_blocks" case -- the sharpest FD/
    FEM disagreement found so far. Widths in domain units; the interface
    itself spans roughly 2*width (transition zone on each side).
    """
    print("\n=== Part 1: Smooth Interface Study ===")
    Lx = Ly = DOMAIN_LX
    params = AlievPanfilovParams(k=K_DEFAULT)
    stim = StimulusProtocol()
    dx = 0.15
    nx = resolve_nx(dx)
    widths = [0.0, 0.05, 0.1, 0.2, 0.4]
    kinds = ["tanh", "gaussian", "cosine"]

    rows = []
    for kind in kinds:
        for width in widths:
            if width == 0.0 and kind != "tanh":
                continue  # width=0 is identical (binary) regardless of "kind" -- only run it once

            x = np.arange(nx) * dx
            y = np.arange(nx) * dx
            X, Y = np.meshgrid(x, y)
            D_fd = build_smooth_D(X, Y, Lx, Ly, width, kind)

            fd_cfg = SolverConfig(nx=nx, ny=nx, dx=dx, dt=dx_to_fd_dt(dx), D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, nx))
            fd_solver = AlievPanfilovSolver(fd_cfg, params, stim, D_field_override=D_fd)
            fd_result = fd_solver.run()
            fd_act = activation_time_map(fd_result["V"], fd_result["t"], threshold=0.5)
            fd_blocked = bool(np.isnan(fd_act).mean() > 0.05)

            fem_cfg = FEMSolverConfig(Lx=Lx, Ly=Ly, nx=nx, ny=nx, dt=0.01, D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, nx // 2 or 1))
            fem_solver = AlievPanfilovFEMSolver(fem_cfg, params, stim, D_field_fn=lambda nx_, ny_, w=width, k=kind: build_smooth_D(nx_, ny_, Lx, Ly, w, k))
            fem_result = fem_solver.run()
            fem_act = activation_time_map(fem_result["V"], fem_result["t"], threshold=0.5)
            fem_blocked = bool(np.isnan(fem_act).mean() > 0.05)

            agree = fd_blocked == fem_blocked
            rows.append({"kind": kind, "width": width, "fd_blocked": fd_blocked, "fem_blocked": fem_blocked, "agree": agree})
            print(f"  kind={kind:>8s} width={width:.2f}: FD blocked={fd_blocked}, FEM blocked={fem_blocked}, agree={agree}")
            gc.collect()

    with open(DIRS["interface_study"] / "smooth_interface_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    for kind in kinds:
        sub = [r for r in rows if r["kind"] == kind or r["width"] == 0.0]
        sub = sorted({r["width"]: r for r in sub}.values(), key=lambda r: r["width"])  # width=0 shared across kinds
        widths_ = [r["width"] for r in sub]
        agree_ = [1 if r["agree"] else 0 for r in sub]
        ax.plot(widths_, agree_, "o-", label=kind, alpha=0.7)
    ax.set_xlabel("transition width (domain units)")
    ax.set_ylabel("FD/FEM agree (1) or disagree (0)")
    ax.set_yticks([0, 1])
    ax.set_title("Part 1: does a smoother interface restore FD/FEM agreement?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIRS["interface_study"] / "agreement_vs_transition_width.png", dpi=150)
    plt.close(fig)

    n_agree = sum(r["agree"] for r in rows)
    print(f"  {n_agree}/{len(rows)} configurations agree between FD and FEM")
    return rows


# ---------------------------------------------------------------------------
# Part 3: interface refinement (FEM local refinement vs. uniform)
# ---------------------------------------------------------------------------


def run_part3_interface_refinement() -> dict:
    """Compares a uniform mesh against one refined only near the conductivity
    interface (patch boundary), at matched or lower total DOF than a uniform
    fine mesh, on the D=0.001 sharp-interface case. If local refinement alone
    (same effort concentrated at the interface, not spread everywhere) is
    enough to change the answer, that localizes the disagreement to the
    interface specifically, rather than requiring resolution everywhere.
    """
    print("\n=== Part 3: Interface Refinement (FEM) ===")
    Lx = Ly = DOMAIN_LX
    params = AlievPanfilovParams(k=K_DEFAULT)
    stim = StimulusProtocol()

    def build_ischemic_D(nx_, ny_):
        return build_smooth_D(nx_, ny_, Lx, Ly, width=0.0, kind="tanh")  # width=0: sharp interface

    def run_and_eval(mesh, label):
        cfg = FEMSolverConfig(Lx=Lx, Ly=Ly, nx=2, ny=2, dt=0.01, D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, mesh.p.shape[1] // 50 or 1))
        solver = AlievPanfilovFEMSolver(cfg, params, stim, D_field_fn=build_ischemic_D, mesh_override=mesh)
        result = solver.run()
        act = activation_time_map(result["V"], result["t"], threshold=0.5)
        blocked = bool(np.isnan(act).mean() > 0.05)
        n_dof = mesh.p.shape[1]
        print(f"  {label}: n_dof={n_dof}, blocked={blocked}")
        return {"label": label, "n_dof": n_dof, "blocked": blocked}

    coarse_nx = resolve_nx(0.30)  # nx=17
    fine_nx = resolve_nx(0.15)  # nx=33

    mesh_uniform_coarse = MeshTri.init_tensor(np.linspace(0, Lx, coarse_nx), np.linspace(0, Ly, coarse_nx))
    mesh_uniform_fine = MeshTri.init_tensor(np.linspace(0, Lx, fine_nx), np.linspace(0, Ly, fine_nx))

    # Locally refined: start from the coarse mesh, refine twice, but only
    # elements whose centroid falls within/near the patch boundary region.
    mesh_local = mesh_uniform_coarse
    x0, x1, y0, y1 = PATCH_BOUNDS[0] * Lx, PATCH_BOUNDS[1] * Lx, PATCH_BOUNDS[2] * Ly, PATCH_BOUNDS[3] * Ly
    margin = 0.5
    for _ in range(2):
        centroids = mesh_local.p[:, mesh_local.t].mean(axis=1)
        near_patch = (
            (centroids[0] > x0 - margin) & (centroids[0] < x1 + margin) & (centroids[1] > y0 - margin) & (centroids[1] < y1 + margin)
        )
        mesh_local = mesh_local.refined(np.where(near_patch)[0])

    results = [
        run_and_eval(mesh_uniform_coarse, "uniform_coarse"),
        run_and_eval(mesh_local, "locally_refined"),
        run_and_eval(mesh_uniform_fine, "uniform_fine"),
    ]

    with open(DIRS["interface_study"] / "local_refinement_results.json", "w") as f:
        json.dump(results, f, indent=2)

    localized = results[1]["blocked"] == results[2]["blocked"] and results[1]["n_dof"] < results[2]["n_dof"]
    print(f"  Local refinement alone ({'matches' if localized else 'does not match'} uniform-fine's answer at fewer DOF) -> disagreement is {'localized to the interface' if localized else 'not fully localized to the interface'}")

    return {"results": results, "localized": localized}


# ---------------------------------------------------------------------------
# Part 4: alternative block definitions
# ---------------------------------------------------------------------------


def _connected_span(act_map_2d: np.ndarray, threshold_frac: float = 0.9) -> bool:
    """Wavefront continuity: does the activated region (finite activation
    time) form a single connected component that spans from the left edge
    (stimulus side) to at least threshold_frac of the way across?
    """
    from scipy.ndimage import label

    activated = np.isfinite(act_map_2d)
    if not activated[:, 0].any():
        return False
    labeled, _ = label(activated)
    left_labels = set(labeled[:, 0][activated[:, 0]]) - {0}
    if not left_labels:
        return False
    reach_x = 0
    for lbl in left_labels:
        cols = np.where((labeled == lbl).any(axis=0))[0]
        if len(cols):
            reach_x = max(reach_x, cols.max())
    return reach_x >= threshold_frac * (act_map_2d.shape[1] - 1)


def evaluate_block_definitions(V: np.ndarray, t: np.ndarray, act_map_2d: np.ndarray, dx: float, baseline_cv: float) -> dict:
    activated = np.isfinite(act_map_2d)
    frac_activated = float(activated.mean())

    # 1. activation threshold (Stage 0-8's existing definition)
    d_activation_threshold = bool((1 - frac_activated) > 0.05)

    # 2. conduction velocity: block if CV undefined or drops below half the baseline
    cv = conduction_velocity(act_map_2d, dx, dx)
    d_cv = bool((not np.isfinite(cv)) or cv < 0.5 * baseline_cv)

    # 3. activation delay: block if a meaningful fraction of the domain activates
    # more than 3x the median activation time (or never activates at all)
    if activated.sum() > 0:
        median_t = float(np.median(act_map_2d[activated]))
        delayed = (~activated) | (act_map_2d > 3 * median_t)
        d_delay = bool(delayed.mean() > 0.1)
    else:
        d_delay = True

    # 4. energy propagation: does the far half of the domain (downstream of the
    # patch) ever get excited above threshold?
    ny, nx = V.shape[1], V.shape[2]
    far_half = V[:, :, nx // 2 :]
    d_energy = bool(far_half.max() < 0.5)

    # 5. wavefront continuity: connected activated region spanning the domain
    d_continuity = not _connected_span(act_map_2d)

    return {
        "activation_threshold": d_activation_threshold,
        "conduction_velocity": d_cv,
        "activation_delay": d_delay,
        "energy_propagation": d_energy,
        "wavefront_continuity": d_continuity,
    }


def run_part4_block_definitions() -> dict:
    print("\n=== Part 4: Alternative Block Definitions ===")
    Lx = Ly = DOMAIN_LX
    params = AlievPanfilovParams(k=K_DEFAULT)
    stim = StimulusProtocol()
    dx = 0.15
    nx = resolve_nx(dx)

    def build_ischemic_D(X, Y):
        return build_smooth_D(X, Y, Lx, Ly, width=0.0, kind="tanh")

    # Baseline (homogeneous) CV, for the conduction_velocity definition's reference.
    x = np.arange(nx) * dx
    y = np.arange(nx) * dx
    X, Y = np.meshgrid(x, y)
    fd_cfg_base = SolverConfig(nx=nx, ny=nx, dx=dx, dt=dx_to_fd_dt(dx), D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, nx))
    fd_base = AlievPanfilovSolver(fd_cfg_base, params, stim)
    fd_base_result = fd_base.run()
    fd_base_act = activation_time_map(fd_base_result["V"], fd_base_result["t"], threshold=0.5)
    fd_baseline_cv = conduction_velocity(fd_base_act, dx, dx)

    # FD on the sharp-interface D=0.001 case
    D_fd = build_ischemic_D(X, Y)
    fd_cfg = SolverConfig(nx=nx, ny=nx, dx=dx, dt=dx_to_fd_dt(dx), D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, nx))
    fd_solver = AlievPanfilovSolver(fd_cfg, params, stim, D_field_override=D_fd)
    fd_result = fd_solver.run()
    fd_act = activation_time_map(fd_result["V"], fd_result["t"], threshold=0.5)
    fd_defs = evaluate_block_definitions(fd_result["V"], fd_result["t"], fd_act, dx, fd_baseline_cv)

    # FEM on the same case
    fem_cfg = FEMSolverConfig(Lx=Lx, Ly=Ly, nx=nx, ny=nx, dt=0.01, D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, nx // 2 or 1))
    fem_solver = AlievPanfilovFEMSolver(fem_cfg, params, stim, D_field_fn=build_ischemic_D)
    fem_result = fem_solver.run()
    fem_act_flat = activation_time_map(fem_result["V"], fem_result["t"], threshold=0.5)
    fem_act_2d = fem_act_flat.reshape(nx, nx).T
    fem_V_2d = fem_result["V"].reshape(-1, nx, nx).transpose(0, 2, 1)
    fem_defs = evaluate_block_definitions(fem_V_2d, fem_result["t"], fem_act_2d, dx, fd_baseline_cv)

    print(f"  {'definition':<22s} {'FD':>6s} {'FEM':>6s} {'agree':>6s}")
    agreement = {}
    for key in fd_defs:
        agree = fd_defs[key] == fem_defs[key]
        agreement[key] = agree
        print(f"  {key:<22s} {str(fd_defs[key]):>6s} {str(fem_defs[key]):>6s} {str(agree):>6s}")

    result = {"fd": fd_defs, "fem": fem_defs, "agreement": agreement}
    with open(DIRS["interface_study"] / "block_definitions_comparison.json", "w") as f:
        json.dump(result, f, indent=2)

    n_agree = sum(agreement.values())
    print(f"  {n_agree}/{len(agreement)} definitions agree -> disagreement is {'definition-dependent' if n_agree > 0 else 'robust across all tested definitions'}")
    return result


# ---------------------------------------------------------------------------
# Parts 5-6: sensitivity analysis + cross-solver agreement heatmaps
# ---------------------------------------------------------------------------


def _run_one_config(D_ischemic: float, patch_radius_frac: float, k: float, stim_amplitude: float, dx: float = 0.15) -> tuple[bool, bool]:
    Lx = Ly = DOMAIN_LX
    params = AlievPanfilovParams(k=k)
    stim = StimulusProtocol(amplitude=stim_amplitude)
    nx = resolve_nx(dx)
    cx, cy = 0.5, 0.5
    patch_bounds = (cx - patch_radius_frac, cx + patch_radius_frac, cy - patch_radius_frac, cy + patch_radius_frac)

    def build_D(X, Y):
        x0, x1, y0, y1 = patch_bounds[0] * Lx, patch_bounds[1] * Lx, patch_bounds[2] * Ly, patch_bounds[3] * Ly
        indicator = ((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)).astype(float)
        return D_HEALTHY + (D_ischemic - D_HEALTHY) * indicator

    x = np.arange(nx) * dx
    y = np.arange(nx) * dx
    X, Y = np.meshgrid(x, y)
    D_fd = build_D(X, Y)

    fd_cfg = SolverConfig(nx=nx, ny=nx, dx=dx, dt=dx_to_fd_dt(dx), D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, nx))
    fd_solver = AlievPanfilovSolver(fd_cfg, params, stim, D_field_override=D_fd)
    fd_result = fd_solver.run()
    fd_act = activation_time_map(fd_result["V"], fd_result["t"], threshold=0.5)
    fd_blocked = bool(np.isnan(fd_act).mean() > 0.05)

    fem_cfg = FEMSolverConfig(Lx=Lx, Ly=Ly, nx=nx, ny=nx, dt=0.01, D_healthy=D_HEALTHY, tissue_type="homogeneous", t_total=80.0, save_every=max(1, nx // 2 or 1))
    fem_solver = AlievPanfilovFEMSolver(fem_cfg, params, stim, D_field_fn=build_D)
    fem_result = fem_solver.run()
    fem_act = activation_time_map(fem_result["V"], fem_result["t"], threshold=0.5)
    fem_blocked = bool(np.isnan(fem_act).mean() > 0.05)

    gc.collect()
    return fd_blocked, fem_blocked


def _agreement_grid(param_a_name, param_a_values, param_b_name, param_b_values, fixed):
    fd_grid = np.zeros((len(param_a_values), len(param_b_values)), dtype=bool)
    fem_grid = np.zeros_like(fd_grid)
    for i, a in enumerate(param_a_values):
        for j, b in enumerate(param_b_values):
            kwargs = dict(fixed)
            kwargs[param_a_name] = a
            kwargs[param_b_name] = b
            fd_blocked, fem_blocked = _run_one_config(**kwargs)
            fd_grid[i, j] = fd_blocked
            fem_grid[i, j] = fem_blocked
            print(f"  {param_a_name}={a}, {param_b_name}={b}: FD={fd_blocked}, FEM={fem_blocked}")
    return fd_grid, fem_grid


def _plot_agreement_heatmap(fd_grid, fem_grid, a_name, a_values, b_name, b_values, title, out_path):
    # 0 = both propagate, 1 = agree both blocked, 2 = disagree
    agreement = np.where(fd_grid == fem_grid, np.where(fd_grid, 1, 0), 2)
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.cm.get_cmap("RdYlGn_r", 3)
    im = ax.imshow(agreement, cmap=cmap, vmin=-0.5, vmax=2.5, origin="lower")
    ax.set_xticks(range(len(b_values)))
    ax.set_xticklabels([f"{v:.3g}" for v in b_values])
    ax.set_yticks(range(len(a_values)))
    ax.set_yticklabels([f"{v:.3g}" for v in a_values])
    ax.set_xlabel(b_name)
    ax.set_ylabel(a_name)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["agree: propagates", "agree: blocked", "DISAGREE"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_part5_6_sensitivity_and_agreement() -> dict:
    print("\n=== Parts 5-6: Sensitivity Analysis + Cross-Solver Agreement ===")

    print("\n-- phase diagram A: patch_radius_frac x D_ischemic --")
    radii = [0.1, 0.15, 0.2, 0.25]
    D_values = [0.0005, 0.001, 0.003, 0.01]
    fixed_a = {"k": K_DEFAULT, "stim_amplitude": 1.0}
    fd_a, fem_a = _agreement_grid("patch_radius_frac", radii, "D_ischemic", D_values, fixed_a)
    _plot_agreement_heatmap(fd_a, fem_a, "patch_radius_frac", radii, "D_ischemic", D_values, "Phase diagram A: patch radius x conductivity", DIRS["phase_diagrams"] / "phase_A_radius_vs_D.png")
    _plot_agreement_heatmap(fd_a, fem_a, "patch_radius_frac", radii, "D_ischemic", D_values, "Agreement map A", DIRS["agreement_maps"] / "agreement_A_radius_vs_D.png")

    print("\n-- phase diagram B: k x stim_amplitude --")
    k_values = [4.0, 6.0, 8.0, 10.0]
    stim_values = [0.5, 1.0, 1.5, 2.0]
    fixed_b = {"D_ischemic": 0.001, "patch_radius_frac": 0.15}
    fd_b, fem_b = _agreement_grid("k", k_values, "stim_amplitude", stim_values, fixed_b)
    _plot_agreement_heatmap(fd_b, fem_b, "k", k_values, "stim_amplitude", stim_values, "Phase diagram B: reaction rate k x stimulus strength", DIRS["phase_diagrams"] / "phase_B_k_vs_stimulus.png")
    _plot_agreement_heatmap(fd_b, fem_b, "k", k_values, "stim_amplitude", stim_values, "Agreement map B", DIRS["agreement_maps"] / "agreement_B_k_vs_stimulus.png")

    n_agree_a = int((fd_a == fem_a).sum())
    n_agree_b = int((fd_b == fem_b).sum())
    n_total_a, n_total_b = fd_a.size, fd_b.size
    print(f"\n  Phase A agreement: {n_agree_a}/{n_total_a}. Phase B agreement: {n_agree_b}/{n_total_b}")

    np.savez_compressed(
        OUT_ROOT / "phase_diagram_data.npz",
        radii=radii, D_values=D_values, fd_a=fd_a, fem_a=fem_a,
        k_values=k_values, stim_values=stim_values, fd_b=fd_b, fem_b=fem_b,
    )

    return {
        "phase_A": {"radii": radii, "D_values": D_values, "fd": fd_a.tolist(), "fem": fem_a.tolist(), "n_agree": n_agree_a, "n_total": n_total_a},
        "phase_B": {"k_values": k_values, "stim_values": stim_values, "fd": fd_b.tolist(), "fem": fem_b.tolist(), "n_agree": n_agree_b, "n_total": n_total_b},
    }


if __name__ == "__main__":
    part2 = run_part2_manufactured_solution()
    part1 = run_part1_smooth_interface()
    part3 = run_part3_interface_refinement()
    part4 = run_part4_block_definitions()
    print("\nParts 1-4 complete.")
