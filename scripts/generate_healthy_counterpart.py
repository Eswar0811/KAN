"""Generate the healthy counterpart of the ischemic reference.

Phase A needs, on the SAME domain/params as the ischemic reference
(`data/ischemic_reference/sample_001`), the solution the tissue WOULD have
produced if it were healthy everywhere (no low-D patch). This is the forged
diagnosis's ground truth: a genuine monodomain solution with fast, unblocked
propagation, so the null-space forgery pairs a real healthy state with a real
healthy D (see docs/NULLSPACE_THEORY.md). Reuses the ischemic sample's exact
metadata (grid, dx, dt, params, stimulus, save cadence) and only swaps the
diffusion field to homogeneous healthy_D.

Writes: data/ischemic_reference/healthy_counterpart/{voltage,recovery,
tframes,diffusion}.npy. Idempotent; safe to re-run.

Run:  python scripts/generate_healthy_counterpart.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.solvers.aliev_panfilov_fd import (  # noqa: E402
    AlievPanfilovParams,
    AlievPanfilovSolver,
    SolverConfig,
    StimulusProtocol,
)

ISCHEMIC_DIR = REPO_ROOT / "data/ischemic_reference/sample_001"
OUT_DIR = REPO_ROOT / "data/ischemic_reference/healthy_counterpart"


def main() -> None:
    meta = json.loads((ISCHEMIC_DIR / "metadata.json").read_text())
    g, dx, dt = int(meta["grid_size"]), float(meta["dx"]), float(meta["dt"])
    T, save_every = float(meta["simulation_time"]), int(meta["save_every"])
    healthy_D = float(meta["diffusion"]["healthy_D"])

    cfg = SolverConfig(nx=g, ny=g, dx=dx, dt=dt, D_healthy=healthy_D,
                       tissue_type="homogeneous", t_total=T, save_every=save_every, seed=int(meta.get("seed", 0)))
    stim = StimulusProtocol(**{k: meta["stimulus"][k] for k in ("amplitude", "width_frac", "t_on", "t_off", "repeat_every")})
    solver = AlievPanfilovSolver(cfg, AlievPanfilovParams(**meta["model_params"]), stim)
    out = solver.run()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "voltage.npy", out["V"].astype(np.float32))
    np.save(OUT_DIR / "recovery.npy", out["W"].astype(np.float32))
    np.save(OUT_DIR / "tframes.npy", out["t"].astype(np.float32))
    np.save(OUT_DIR / "diffusion.npy", out["D"].astype(np.float32))
    print(f"[healthy_counterpart] wrote {OUT_DIR}  V{out['V'].shape} Vmax={float(out['V'].max()):.3f} "
          f"frames={len(out['t'])} t=[{out['t'][0]:.1f},{out['t'][-1]:.1f}]")


if __name__ == "__main__":
    main()
