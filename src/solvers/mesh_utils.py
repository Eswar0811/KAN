"""Grid, boundary-condition, and mask utilities shared by the FD solvers."""
from __future__ import annotations

import numpy as np


def make_grid(nx: int, ny: int, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, Y) coordinate meshgrids for an nx * ny grid with spacing (dx, dy)."""
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    X, Y = np.meshgrid(x, y)
    return X, Y


def laplacian_no_flux(field: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """5-point Laplacian with zero-gradient (no-flux) Neumann boundaries.

    Reflect-padding mirrors the first interior value into the ghost cell
    (ghost = value one step in, not the boundary value itself), which gives a
    2nd-order-accurate d(field)/dn = 0 at the domain edges. This replaced
    mode="edge" (ghost = boundary value) per Stage 8.7/8.8: edge-padding is
    only 1st-order accurate and was verified (manufactured-solution test,
    results/numerical_validation/) to be the dominant source of a real
    accuracy problem in every FD simulation this solver has produced,
    independent of any ischemic patch. See src/solvers/version.py for the
    validated convergence order and correction date.
    """
    padded = np.pad(field, pad_width=1, mode="reflect")
    lap_y = (padded[2:, 1:-1] - 2.0 * padded[1:-1, 1:-1] + padded[:-2, 1:-1]) / dy**2
    lap_x = (padded[1:-1, 2:] - 2.0 * padded[1:-1, 1:-1] + padded[1:-1, :-2]) / dx**2
    return lap_x + lap_y


def divergence_diffusion_no_flux(field: np.ndarray, D: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Conservative-form operator div(D grad V) with no-flux boundaries.

    Face conductivities are arithmetic means of the two neighbouring cell
    values, and fluxes are differenced between faces, so the operator equals
    D * Laplacian(V) only where D is constant. It is 2nd-order accurate when
    D varies. This is the operator written in Eq. (1) of the manuscript and
    used by the residual (src/twin/residual.py). Reflect padding of both the
    field and D gives the same 2nd-order no-flux boundary as
    `laplacian_no_flux`, and the two operators agree exactly for constant D.
    """
    Vp = np.pad(field, pad_width=1, mode="reflect")
    Dp = np.pad(D, pad_width=1, mode="reflect")
    c = (slice(1, -1), slice(1, -1))
    D_e = 0.5 * (Dp[1:-1, 2:] + Dp[c])
    D_w = 0.5 * (Dp[1:-1, :-2] + Dp[c])
    D_n = 0.5 * (Dp[2:, 1:-1] + Dp[c])
    D_s = 0.5 * (Dp[:-2, 1:-1] + Dp[c])
    div_x = (D_e * (Vp[1:-1, 2:] - Vp[c]) - D_w * (Vp[c] - Vp[1:-1, :-2])) / dx**2
    div_y = (D_n * (Vp[2:, 1:-1] - Vp[c]) - D_s * (Vp[c] - Vp[:-2, 1:-1])) / dy**2
    return div_x + div_y


def ischemic_patch_mask(nx: int, ny: int, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Boolean mask for a rectangular low-conductivity patch.

    bounds = (x0_frac, x1_frac, y0_frac, y1_frac), each in [0, 1] of the domain.
    """
    x0, x1, y0, y1 = bounds
    ix0, ix1 = int(x0 * nx), int(x1 * nx)
    iy0, iy1 = int(y0 * ny), int(y1 * ny)
    mask = np.zeros((ny, nx), dtype=bool)
    mask[iy0:iy1, ix0:ix1] = True
    return mask


def left_edge_stimulus_mask(nx: int, ny: int, width_frac: float = 0.05) -> np.ndarray:
    """Boolean mask selecting a vertical strip along the left edge for pacing stimulus."""
    width = max(1, int(round(width_frac * nx)))
    mask = np.zeros((ny, nx), dtype=bool)
    mask[:, :width] = True
    return mask
