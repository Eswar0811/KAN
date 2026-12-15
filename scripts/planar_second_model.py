"""Second ionic model on the plane (manuscript Section 3.6 / idea 1, step 5).

Repeats the planar block study with Fenton-Karma (src/solvers/fenton_karma_fd.py, corrected operator
div(D grad u)) in place of Aliev-Panfilov: same grid (128 x 128, dx = 0.15), circular tanh patch, stimulus
(amplitude 1.0, 0 <= t <= 2, 5% strip at the left edge), D* = 2.5e-4. Alternatives report the patch at b x healthy
(b = 1.0 is the healthy alternative). A cell is activated when u first reaches 0.5.

Per alternative: never-activating patch cells and remote activation-time difference against the true field,
RMS over cells outside the patch by at least 0.05 L, as a percentage of the true total activation time.
The guide's Mitchell-Schaeffer check gave 0.23% (b = 0.2) against 9.3% (healthy); this is the same test with Fenton-Karma,
not a replication of that number.

Usage:  python scripts/planar_second_model.py [--T 120] [--quick]
Writes results/planar_second_model/fk_family.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.generators.ischemic_patch import build_circular_patch_D, circular_patch_mask  # noqa: E402
from src.solvers.fenton_karma_fd import FentonKarmaParams, FentonKarmaSolver, SolverConfig, StimulusProtocol  # noqa: E402

OUT = REPO_ROOT / "results/planar_second_model"


def activation_times(D: np.ndarray, T: float, g: int, dx: float, dt: float, thr: float = 0.5) -> np.ndarray:
    cfg = SolverConfig(nx=g, ny=g, dx=dx, dt=dt, D_healthy=1.0, tissue_type="homogeneous", t_total=T, save_every=10 ** 9, seed=0)
    s = FentonKarmaSolver(cfg, FentonKarmaParams(), StimulusProtocol(amplitude=1.0, width_frac=0.05, t_on=0.0, t_off=2.0), D_field_override=D)
    act = np.full((g, g), np.inf)
    t = 0.0
    for _ in range(int(round(T / dt)) + 1):
        newly = (s.u >= thr) & ~np.isfinite(act)
        act[newly] = t
        s.step(t)
        t += dt
    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=120.0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    g, dx, dt = 128, 0.15, 0.002
    T = 30.0 if args.quick else args.T
    bs = [0.2, 1.0] if args.quick else [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    L = (g - 1) * dx
    patch = circular_patch_mask(g, dx, 0.32, 0.5, 0.5)
    X, Y = np.meshgrid(np.arange(g) * dx, np.arange(g) * dx)
    d_edge = np.sqrt((X - 0.5 * L) ** 2 + (Y - 0.5 * L) ** 2) - 0.32 * L
    remote = d_edge >= 0.05 * L

    D = lambda patch_D: build_circular_patch_D(g, dx, 1.0, patch_D, 0.32, 0.5, 0.5, 0.6)  # noqa: E731
    t0 = time.time()
    act_true = activation_times(D(2.5e-4), T, g, dx, dt)
    t_full = float(act_true[np.isfinite(act_true)].max())
    out = {"model": "Fenton-Karma (parameter set 1)", "T": T, "t_full_true": t_full,
           "true": {"inactive_patch_cells": int((~np.isfinite(act_true) & patch).sum()), "inactive_total": int((~np.isfinite(act_true)).sum()),
                    "patch_cells": int(patch.sum())}, "family": []}
    print("true:", out["true"], f"({time.time() - t0:.0f}s)", flush=True)
    for b in bs:
        act_b = activation_times(D(b), T, g, dx, dt)
        both = remote & np.isfinite(act_b) & np.isfinite(act_true)
        diff = act_b[both] - act_true[both]
        row = {"b": b, "inactive_patch_cells": int((~np.isfinite(act_b) & patch).sum()),
               "remote_AT_rms_pct_of_total": float(100 * np.sqrt(np.mean(diff ** 2)) / t_full), "n_remote": int(both.sum())}
        out["family"].append(row)
        print(row, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("fk_family_quick.json" if args.quick else "fk_family.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
