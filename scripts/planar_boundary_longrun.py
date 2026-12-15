"""Planar block, run to completion (manuscript Section 2.2, 3.2, Fix 1).

Replaces the old 81-point boundary sweep. Differences from the T = 15 version:

  * the FD solver (conservative operator div(D grad V), Eq. (1)) is run to T = 60,
    by which time activation has finished, so the "blocked" set is the cells that
    NEVER activate, not the cells the wave has not reached yet;
  * the inactive-cell count is reported against run length T (15, 20, 30, 60, 150);
  * the boundary D_c,q is the largest claimed patch conductivity at which at least
    a fraction q of the blocked set (defined at D*) is still inactive. With the
    complete run, q = 1, 0.999, 0.99 sit at D* itself, so the old fold values
    (2844, 1879, 541) are meaningless and are not reported;
  * optionally, a grid-refinement check of the inactive share of the patch.

A cell counts as activated when V first reaches `activation_threshold` (0.5).
Stimulus: amplitude 1.0 for 0 <= t <= 2 on a strip along the left edge, 5% of
the domain width (configs/ischemic_patch.yaml).

Usage:
    python scripts/planar_boundary_longrun.py                 # full: T=60 sweep, 81 points
    python scripts/planar_boundary_longrun.py --quick         # coarse smoke test
    python scripts/planar_boundary_longrun.py --skip-sweep    # only the T-dependence table
    python scripts/planar_boundary_longrun.py --grid-check    # add the grid-spacing check

Writes results/planar_boundary_longrun/boundary.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.generators.ischemic_patch import build_circular_patch_D, circular_patch_mask  # noqa: E402
from src.solvers.aliev_panfilov_fd import (  # noqa: E402
    AlievPanfilovParams,
    AlievPanfilovSolver,
    SolverConfig,
    StimulusProtocol,
)

OUT_DIR = REPO_ROOT / "results" / "planar_boundary_longrun"
Q_LEVELS = (1.0, 0.999, 0.99, 0.95)


def load_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "ischemic_patch.yaml").read_text())


def activated_by(cfg: dict, patch_D: float, checkpoints: list[float], grid: int | None = None,
                 dx: float | None = None, dt: float | None = None) -> dict[float, np.ndarray]:
    """Run once to max(checkpoints); return {T: boolean 'ever activated' mask at T}."""
    g = grid or cfg["grid_size"]
    dx = dx or cfg["dx"]
    dt = dt or cfg["dt"]
    d = cfg["diffusion"]
    cx, cy = d["patch_center"]
    D = build_circular_patch_D(g, dx, d["healthy_D"], patch_D, d["patch_radius"], cx, cy, d["interface_width"])
    solver_cfg = SolverConfig(nx=g, ny=g, dx=dx, dt=dt, D_healthy=d["healthy_D"], tissue_type="homogeneous",
                              t_total=max(checkpoints), save_every=10**9, seed=cfg["seed"])
    solver = AlievPanfilovSolver(solver_cfg, AlievPanfilovParams(**cfg["model_params"]),
                                 StimulusProtocol(**cfg["stimulus"]), D_field_override=D)
    thr = cfg["activation_threshold"]
    ever = np.zeros((g, g), dtype=bool)
    marks = {int(round(c / dt)): c for c in sorted(checkpoints)}
    out: dict[float, np.ndarray] = {}
    t = 0.0
    for k in range(int(round(max(checkpoints) / dt)) + 1):
        ever |= solver.V >= thr
        if k in marks:
            out[marks[k]] = ever.copy()
        solver.step(t)
        t += dt
    return out


def inactive_table(cfg: dict, Ts: list[float]) -> list[dict]:
    g, dx = cfg["grid_size"], cfg["dx"]
    d = cfg["diffusion"]
    patch = circular_patch_mask(g, dx, d["patch_radius"], *d["patch_center"])
    ever = activated_by(cfg, d["ischemic_D"], Ts)
    rows = []
    for T in Ts:
        inact = ~ever[T]
        rows.append({"T": T, "inactive": int(inact.sum()), "inside_patch": int((inact & patch).sum()),
                     "outside_patch": int((inact & ~patch).sum()),
                     "inactive_share_of_patch": float((inact & patch).sum() / patch.sum())})
        print(f"  T={T:>5}: inactive={rows[-1]['inactive']:>5}  inside={rows[-1]['inside_patch']:>5}  "
              f"outside={rows[-1]['outside_patch']:>4}  share of patch={rows[-1]['inactive_share_of_patch']:.2%}",
              flush=True)
    return rows


def boundary_sweep(cfg: dict, T: float, n_points: int) -> dict:
    d = cfg["diffusion"]
    D_star, D_h = d["ischemic_D"], d["healthy_D"]
    grid = np.unique(np.concatenate([[D_star], np.logspace(np.log10(D_star), np.log10(D_h), n_points)]))
    blocked = ~activated_by(cfg, D_star, [T])[T]
    n_blocked = int(blocked.sum())
    frac, t0 = [], time.time()
    for i, Dc in enumerate(grid):
        ever = activated_by(cfg, float(Dc), [T])[T]
        frac.append(float((blocked & ~ever).sum() / max(n_blocked, 1)))
        if i % 10 == 0:
            print(f"  [{i + 1}/{len(grid)}] D={Dc:.3e}  still-inactive fraction={frac[-1]:.4f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    frac = np.asarray(frac)
    result = {"T": T, "D_star": D_star, "n_blocked": n_blocked, "D": grid.tolist(), "inactive_fraction": frac.tolist()}
    for q in Q_LEVELS:
        ok = np.where(frac >= q - 1e-12)[0]
        Dq = float(grid[ok.max()]) if len(ok) else None
        result[f"D_c_q{q}"] = Dq
        result[f"fold_q{q}"] = (Dq / D_star) if Dq else None
    full = np.where(frac <= 0.0)[0]
    result["D_all_activate"] = float(grid[full.min()]) if len(full) else None
    result["note"] = ("D_c_q is the largest swept D at which at least a fraction q of the blocked set stays inactive. "
                      "When it equals D*, the fold value is 1 and carries no information; do not print it.")
    return result


def grid_check(cfg: dict, T: float = 30.0) -> list[dict]:
    d = cfg["diffusion"]
    base_g, base_dx = cfg["grid_size"], cfg["dx"]
    L = (base_g - 1) * base_dx
    rows = []
    for dx in (0.15, 0.075, 0.0375):
        g = int(round(L / dx)) + 1
        dt = cfg["dt"] * (dx / base_dx) ** 2          # keep dt/dx^2 fixed (explicit stability)
        ever = activated_by(cfg, d["ischemic_D"], [T], grid=g, dx=dx, dt=dt)[T]
        patch = circular_patch_mask(g, dx, d["patch_radius"], *d["patch_center"])
        share = float((patch & ~ever).sum() / patch.sum())
        rows.append({"dx": dx, "grid": g, "dt": dt, "T": T, "inactive_share_of_patch": share})
        print(f"  dx={dx}: grid {g}x{g}, inactive share of patch at T={T}: {share:.1%}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T", type=float, default=60.0, help="run length that defines the blocked set")
    ap.add_argument("--n-points", type=int, default=81)
    ap.add_argument("--quick", action="store_true", help="8-point sweep, T=30 (smoke test)")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--grid-check", action="store_true", help="finer-grid check (slow: dx=0.0375 is 16x the work)")
    args = ap.parse_args()

    cfg = load_cfg()
    if args.quick:
        args.T, args.n_points = 30.0, 8
    Ts = [15.0, 20.0, 30.0, 60.0, 150.0] if not args.quick else [15.0, 20.0, 30.0]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res: dict = {"config": cfg["diffusion"], "stimulus": cfg["stimulus"], "activation_threshold": cfg["activation_threshold"],
                 "operator": "div(D grad V), conservative (mesh_utils.divergence_diffusion_no_flux)"}

    print("Inactive cells vs run length (D = D*):")
    res["inactive_vs_T"] = inactive_table(cfg, Ts)
    if not args.skip_sweep:
        print(f"Boundary sweep to T={args.T}, {args.n_points} points:")
        res["boundary"] = boundary_sweep(cfg, args.T, args.n_points)
        for q in Q_LEVELS:
            print(f"  q={q}: D_c = {res['boundary'][f'D_c_q{q}']}")
        print(f"  all blocked cells activate from D = {res['boundary']['D_all_activate']}")
    if args.grid_check:
        print("Grid check:")
        res["grid_check"] = grid_check(cfg)

    out = OUT_DIR / ("boundary_quick.json" if args.quick else "boundary.json")
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
