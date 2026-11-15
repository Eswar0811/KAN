"""Phase 1 diagnostics for the two failing gates in tests/test_surface_solver.py.

1. Flat sheet: is the FD-vs-surface activation gap a bug or a formulation
   difference? The FD reference integrates D*Laplacian(V) (non-conservative);
   the P1 surface solver integrates div(D grad V). We compare
     (a) homogeneous D (both forms coincide -> must agree to round-off),
     (b) ischaemic D, conservative surface operator (the real solver),
     (c) ischaemic D, non-conservative surface operator diag(D_node) @ K_iso
         (same PDE as FD -> should agree to round-off if (a) does).
2. Sphere: CV under refinement measured by least-squares fit of activation
   time vs geodesic distance over theta in [pi/4, 2pi/3] (less sampling noise
   than two thin bands), subdivisions 4..7, plus a dt-halving check.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.cardiac_metrics import activation_time_map
from src.generators.ischemic_patch import build_circular_patch_D
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver, SolverConfig, StimulusProtocol
from src.solvers.aliev_panfilov_surface import SurfaceAlievPanfilovSolver, grid_surface, icosphere, stim_nodes_near
from src.solvers.mesh_utils import left_edge_stimulus_mask


def flat_sheet(homogeneous: bool, conservative: bool) -> dict:
    cfg = yaml.safe_load(open(REPO_ROOT / "configs" / "ischemic_patch.yaml"))
    n, dx, dt, T = cfg["grid_size"], cfg["dx"], cfg["dt"], cfg["simulation_time"]
    d = cfg["diffusion"]
    D = np.ones((n, n)) if homogeneous else build_circular_patch_D(
        n, dx, d["healthy_D"], d["ischemic_D"], d["patch_radius"], *d["patch_center"], d["interface_width"])
    params, stim = AlievPanfilovParams(**cfg["model_params"]), StimulusProtocol(**cfg["stimulus"])
    fd = AlievPanfilovSolver(SolverConfig(nx=n, ny=n, dx=dx, dt=dt, t_total=T, save_every=cfg["save_every"]),
                             params, stim, D_field_override=D).run()
    a_fd = activation_time_map(fd["V"], fd["t"], 0.5)

    mesh = grid_surface(n, n, dx)
    Dn = D.ravel()
    solver = SurfaceAlievPanfilovSolver(mesh, Dn[mesh.faces].mean(1) if conservative else np.ones(len(mesh.faces)),
                                        params, dt=dt, stim_nodes=left_edge_stimulus_mask(n, n, stim.width_frac).ravel())
    if not conservative:
        solver.K = sp.diags(Dn) @ solver.K  # D * Laplacian(V): the FD reference's PDE
    s = solver.run(T, save_every=cfg["save_every"])
    a_s = activation_time_map(s["V"].reshape(-1, n, n), s["t"], 0.5)
    both = np.isfinite(a_fd) & np.isfinite(a_s)
    return dict(rel_l2=float(np.linalg.norm(a_s[both] - a_fd[both]) / np.linalg.norm(a_fd[both])),
                max_abs=float(np.abs(a_s[both] - a_fd[both]).max()),
                activated_mismatch=int((np.isfinite(a_fd) != np.isfinite(a_s)).sum()),
                V_max_abs_diff_final=float(np.abs(s["V"][-1].reshape(n, n) - fd["V"][-1]).max()))


def sphere_cv(sub: int, dt: float, T: float = 20.0, R: float = 5.0) -> dict:
    mesh = icosphere(R, sub)
    P = mesh.points
    stim = stim_nodes_near(P, int(np.argmax(P[:, 2])), 1.0)
    act = SurfaceAlievPanfilovSolver(mesh, np.ones(len(mesh.faces)), dt=dt, stim_nodes=stim) \
        .run(T, save_every=10 ** 9)["activation_time"]
    theta = np.arccos(np.clip(P[:, 2] / R, -1, 1))
    sel = (theta > np.pi / 4) & (theta < 2 * np.pi / 3) & np.isfinite(act)
    slope = np.polyfit(R * theta[sel], act[sel], 1)[0]
    band = lambda th: np.abs(theta - th) < 0.02  # noqa: E731
    cv_band = R * (np.pi / 6) / (np.nanmean(act[band(np.pi / 2)]) - np.nanmean(act[band(np.pi / 3)]))
    return dict(sub=sub, dt=dt, mean_edge=mesh.mean_edge, n_nodes=len(P), cv_fit=float(1 / slope), cv_band=float(cv_band))


if __name__ == "__main__":
    out = {"flat_homogeneous": flat_sheet(True, True),
           "flat_ischemic_conservative": flat_sheet(False, True),
           "flat_ischemic_nonconservative": flat_sheet(False, False)}
    print(json.dumps(out, indent=1), flush=True)
    sph = [sphere_cv(s, 0.0008) for s in (4, 5, 6)] + [sphere_cv(5, 0.0004)] + [sphere_cv(7, 0.0002)]
    for r in sph:
        print(r, flush=True)
    out["sphere"] = sph
    Path(REPO_ROOT / "results" / "la_surface").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(REPO_ROOT / "results" / "la_surface" / "phase1_diagnostics.json", "w"), indent=1)
