"""div(D grad V) operator must be 2nd-order accurate when D varies, and must
agree with D * Laplacian(V) when D is constant.

Manufactured solution: V = cos(pi x) cos(pi y) on [0,1]^2 (no-flux exact),
D = 1 + 0.5 sin(pi x) sin(pi y)... D must also have zero normal derivative for
the reflect-padded ghost cells to be 2nd order, so D = 1 + 0.5 cos(pi x)cos(pi y).

Run with `pytest tests/test_conservative_diffusion.py` or
`python tests/test_conservative_diffusion.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.solvers.mesh_utils import divergence_diffusion_no_flux, laplacian_no_flux


def _fields(n):
    dx = 1.0 / (n - 1)
    x = np.arange(n) * dx                  # vertex grid on [0,1]: reflect padding == no-flux node
    X, Y = np.meshgrid(x, x)
    V = np.cos(np.pi * X) * np.cos(np.pi * Y)
    D = 1.0 + 0.5 * np.cos(np.pi * X) * np.cos(np.pi * Y)
    Vx, Vy = -np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y), -np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    Dx, Dy = -0.5 * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y), -0.5 * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
    lapV = -2 * np.pi**2 * V
    exact = D * lapV + Dx * Vx + Dy * Vy
    return dx, V, D, exact


def test_divergence_operator_is_second_order_with_varying_D():
    errs = []
    for n in (32, 64, 128):
        dx, V, D, exact = _fields(n)
        errs.append(np.sqrt(np.mean((divergence_diffusion_no_flux(V, D, dx, dx) - exact) ** 2)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert orders.min() > 1.9, f"order {orders}"


def test_divergence_equals_laplacian_for_constant_D():
    dx, V, _, _ = _fields(48)
    D = np.full_like(V, 0.7)
    assert np.allclose(divergence_diffusion_no_flux(V, D, dx, dx), 0.7 * laplacian_no_flux(V, dx, dx), atol=1e-10)


def test_old_form_is_not_consistent_with_varying_D():
    dx, V, D, exact = _fields(128)
    err_old = np.sqrt(np.mean((D * laplacian_no_flux(V, dx, dx) - exact) ** 2))
    err_new = np.sqrt(np.mean((divergence_diffusion_no_flux(V, D, dx, dx) - exact) ** 2))
    assert err_old > 100 * err_new


if __name__ == "__main__":
    from tests._runner import run_module_tests
    import tests.test_conservative_diffusion as m
    run_module_tests(m)
