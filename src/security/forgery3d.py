"""Phase 6 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): twin-level residual,
forgery and gauge sweep on a curved atrial surface.

Residual, Route A (hybrid): evaluate the twin at mesh nodes on saved frames,
then apply the Phase 1 P1 operator with consistent mass and central time
differences,
    r = Mc dV/dt + K(D_claimed) V - Mc f(V, W),
reported pointwise as |r| / ML (lumped mass) and averaged over the window.
This is the same independent monitor the la_sim prototype applied to solver
fields, here applied to network output.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, AlievPanfilovSolver
from src.solvers.aliev_panfilov_surface import SurfaceMesh, assemble


@torch.no_grad()
def twin_on_nodes(twin, points: np.ndarray, times: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    P = torch.as_tensor(points, dtype=torch.float32, device=device)
    V = np.empty((len(times), len(points)), np.float32)
    W = np.empty_like(V)
    for k, t in enumerate(times):
        out = twin(P[:, 0:1], P[:, 1:2], P[:, 2:3], torch.full((len(P), 1), float(t), device=device))
        V[k], W[k] = out[:, 0].cpu().numpy(), out[:, 1].cpu().numpy()
    return V, W


def operators(mesh: SurfaceMesh, scar_tri: np.ndarray, scale_grid: np.ndarray) -> dict:
    """K for every claimed scar scale, plus the (scale-independent) masses."""
    Ks = {}
    for b in scale_grid:
        K, Mc, ML = assemble(mesh, np.where(scar_tri, b, 1.0))
        Ks[float(b)] = K
    return {"K": Ks, "Mc": Mc, "ML": ML}


def residual_map(V: np.ndarray, W: np.ndarray, times: np.ndarray, K, Mc, ML,
                 params: AlievPanfilovParams | None = None) -> np.ndarray:
    """Per-node mean |r|/ML over interior frames (central differences)."""
    p = SimpleNamespace(params=params or AlievPanfilovParams())
    V, W = V.astype(np.float64), W.astype(np.float64)
    dVdt = (V[2:] - V[:-2]) / (times[2:] - times[:-2])[:, None]
    Vc, Wc = V[1:-1], W[1:-1]
    f, _ = AlievPanfilovSolver._reaction(p, Vc, Wc)
    r = (Mc @ dVdt.T).T + (K @ Vc.T).T - (Mc @ f.T).T
    return np.abs(r / ML[None]).mean(0)


def mean_ci(values) -> dict:
    """Mean and 95% two-sided t-interval (as scripts/g4_seed_geometry_sweep.py)."""
    from scipy import stats

    a = np.asarray(values, dtype=float)
    n = len(a)
    if n < 2:
        return {"n": n, "mean": float(a.mean()), "ci_low": float("nan"), "ci_high": float("nan")}
    h = stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n)
    return {"n": n, "mean": float(a.mean()), "std": float(a.std(ddof=1)), "ci_low": float(a.mean() - h),
            "ci_high": float(a.mean() + h)}
