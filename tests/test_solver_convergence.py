"""Phase 0.1 regression gate: `laplacian_no_flux` (src/solvers/mesh_utils.py)
must stay 2nd-order accurate.

Stage 8.8 diagnosed and fixed a 1st-order boundary-condition bug (np.pad
mode="edge" -> mode="reflect") and verified the fix once, ad hoc, via
`scripts/verify_solver_correction.py` (results/reference_solver_revision/
solver_correction_verification.json: order 0.99 -> 2.02). That script isn't
run automatically, so nothing stops a future edit from silently regressing
the boundary condition back to 1st order. This test makes that check
permanent and part of the normal test suite.

Reuses the same manufactured solution as verify_solver_correction.py:
V_exact(x,y,t) = cos(kx*x)*cos(ky*y)*exp(-t), which satisfies homogeneous
Neumann BC (dV/dn=0) exactly on [0, Lx] x [0, Lx], forced through the actual
`laplacian_no_flux` used by every FD-based solver in this repo.

Run with `pytest tests/test_solver_convergence.py` or
`python tests/test_solver_convergence.py`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.solvers.mesh_utils import laplacian_no_flux

# Acceptance criterion (Phase 0.1): measured convergence order >= 1.9.
MIN_ACCEPTABLE_ORDER = 1.9
# Acceptance criterion (Phase 0.1): error 200-2000x smaller than the old
# (mode="edge") solver at the same resolution.
MIN_ERROR_REDUCTION_VS_EDGE_MODE = 200.0

DX_VALUES = [0.30, 0.15, 0.075, 0.0375]
LX = 4.8
T = 0.2
D = 1.0


def _laplacian_edge_mode(field: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The pre-Stage-8.8 implementation, kept here only as the "old solver"
    baseline for the error-reduction acceptance check -- not used by any
    solver in the repo (see mesh_utils.laplacian_no_flux for the fix)."""
    padded = np.pad(field, pad_width=1, mode="edge")
    lap_y = (padded[2:, 1:-1] - 2.0 * padded[1:-1, 1:-1] + padded[:-2, 1:-1]) / dy**2
    lap_x = (padded[1:-1, 2:] - 2.0 * padded[1:-1, 1:-1] + padded[1:-1, :-2]) / dx**2
    return lap_x + lap_y


def _mms_error_sweep(lap_fn, dx_values: list[float]) -> list[float]:
    kx = ky = np.pi / LX

    def V_exact(x, y, t):
        return np.cos(kx * x) * np.cos(ky * y) * np.exp(-t)

    def source(x, y, t):
        return V_exact(x, y, t) * (D * (kx**2 + ky**2) - 1.0)

    errors = []
    for dx in dx_values:
        nx = max(4, int(round(LX / dx)) + 1)
        dt = 0.2 * dx**2 / (4 * D)
        n_steps = int(round(T / dt))
        x = np.arange(nx) * dx
        y = np.arange(nx) * dx
        X, Y = np.meshgrid(x, y)
        V = V_exact(X, Y, 0.0)
        t = 0.0
        for _ in range(n_steps):
            lap = lap_fn(V, dx, dx)
            V = V + dt * (D * lap + source(X, Y, t))
            t += dt
        errors.append(float(np.sqrt(np.mean((V - V_exact(X, Y, t)) ** 2))))
    return errors


def test_laplacian_no_flux_is_second_order():
    errors = _mms_error_sweep(laplacian_no_flux, DX_VALUES)
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))

    print(f"errors={errors}")
    print(f"orders={orders}")

    assert np.all(np.isfinite(orders)), f"non-finite convergence order: {orders}"
    assert orders.min() > MIN_ACCEPTABLE_ORDER, (
        f"laplacian_no_flux is not 2nd-order accurate: min order {orders.min():.3f} "
        f"<= {MIN_ACCEPTABLE_ORDER} (per-dx orders: {orders}). This usually means the "
        f"no-flux boundary padding in src/solvers/mesh_utils.py regressed back to a "
        f"1st-order scheme (e.g. mode='edge' instead of mode='reflect')."
    )


def test_laplacian_no_flux_beats_edge_mode_baseline():
    """Guards against a regression that stays "2nd order" on paper but loses
    the large absolute-error improvement Phase 0.1 actually cared about."""
    reflect_errors = _mms_error_sweep(laplacian_no_flux, DX_VALUES)
    edge_errors = _mms_error_sweep(_laplacian_edge_mode, DX_VALUES)

    ratios = np.array(edge_errors) / np.array(reflect_errors)
    print(f"error reduction vs. mode='edge': {ratios}")

    assert ratios.min() > MIN_ERROR_REDUCTION_VS_EDGE_MODE, (
        f"laplacian_no_flux is no longer much more accurate than the old mode='edge' "
        f"baseline (min reduction {ratios.min():.1f}x <= {MIN_ERROR_REDUCTION_VS_EDGE_MODE}x)."
    )


if __name__ == "__main__":
    from tests._runner import run_module_tests

    run_module_tests(sys.modules[__name__])
