"""Conservative-form (divergence) monodomain PDE residual for a spatially
varying diffusion field D(x, y), for PhysBDD-Cardiac's clean/backdoored
cardiac twins.

Reuses, unmodified:
  - src.solvers.aliev_panfilov_fd.{AlievPanfilovParams, StimulusProtocol}
  - src.models.losses.stimulus_current (identical left-edge-strip forcing
    term the reference FD solver and src/models/losses.py's own
    `physics_residual` already use).

Does NOT reuse src.models.losses.physics_residual itself: that function
implements the NON-conservative form `D * Laplacian(V)` (matching
AlievPanfilovSolver.step(), which literally does `self.D * lap`, i.e. a
single scalar-field multiply, not a divergence) with D taken as a constant
per-point input rather than a differentiable function of (x, y). This
module instead implements the physically more general conservative form

    div(D * grad(V)) = D*(V_xx + V_yy) + D_x*V_x + D_y*V_y

as the spec requires, which needs D itself to be differentiable w.r.t.
(x, y) -- hence `D_field_torch` below, a torch reimplementation (not a call
into) `src.generators.ischemic_patch.build_circular_patch_D`'s numpy
formula, kept numerically identical term-for-term.

Note the two forms coincide only where grad(D) = 0 (i.e. away from the
patch interface); the ischemic-reference dataset was generated with the
non-conservative form, so a well-fit model evaluated under this module's
residual will show a real, small, systematic bias concentrated at the
patch interface (width `interface_width`, domain units) -- this is
expected physics from the form mismatch, not a defect in either the
solver or this residual.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.models.losses import stimulus_current
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """d(y)/d(x) via autograd, keeping the graph for higher-order derivatives."""
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


@dataclass
class CircularPatchD:
    """Parameters for a circular, tanh-smoothed diffusion patch -- the same
    geometry `src.generators.ischemic_patch.build_circular_patch_D` builds,
    as a small dataclass so callers can pass one object instead of five
    positional floats through `monodomain_residual`.
    """

    healthy_D: float
    ischemic_D: float
    patch_radius: float
    patch_center_x: float = 0.5
    patch_center_y: float = 0.5
    interface_width: float = 0.6


def D_field_torch(x: torch.Tensor, y: torch.Tensor, D_cfg: CircularPatchD, L: float) -> torch.Tensor:
    """Differentiable torch counterpart of
    `src.generators.ischemic_patch.build_circular_patch_D`: same circular,
    tanh-smoothed patch, evaluated at continuous (x, y) (domain length
    units, not grid indices) rather than on a fixed grid.

    x, y: (N, 1) tensors. L: domain size (assumes a square domain, Lx == Ly,
    matching `build_circular_patch_D`'s single `L = (grid_size-1)*dx`).

    Returns: (N, 1) tensor, `D_cfg.healthy_D` in the far field and
    `D_cfg.ischemic_D` at the patch center.
    """
    cx = D_cfg.patch_center_x * L
    cy = D_cfg.patch_center_y * L
    R = D_cfg.patch_radius * L
    r = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    indicator = 0.5 * (1.0 - torch.tanh((r - R) / D_cfg.interface_width))  # ~1 inside, ~0 outside
    return D_cfg.healthy_D + (D_cfg.ischemic_D - D_cfg.healthy_D) * indicator


def monodomain_residual(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    pacing: torch.Tensor,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    Lx: float,
    D_cfg: CircularPatchD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservative-form Aliev-Panfilov monodomain PDE residuals (r_V, r_W)
    at the given collocation points, for a conditional model with signature
    `model(x, y, t, pacing) -> (N, 2) = (V, W)` (see `src.twin.ep_pinn`).

    x, y, t, pacing: (N, 1) each. D_cfg: circular-patch diffusion geometry
    (see `D_field_torch`). Lx: domain size, used both for the stimulus strip
    width and (assuming a square domain) as `D_field_torch`'s `L`.

    r_V = V_t - div(D grad V) + k*V*(V-a)*(V-1) + V*W - I_stim
    r_W = W_t - eps(V,W)*(-W - k*V*(V-a-1))

    where div(D grad V) = D*(V_xx + V_yy) + D_x*V_x + D_y*V_y -- the full
    conservative form (NOT D*Laplacian(V); see module docstring).
    """
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)

    out = model(x, y, t, pacing)
    V, W = out[:, 0:1], out[:, 1:2]

    V_t = _grad(V, t)
    V_x = _grad(V, x)
    V_y = _grad(V, y)
    V_xx = _grad(V_x, x)
    V_yy = _grad(V_y, y)
    W_t = _grad(W, t)

    D = D_field_torch(x, y, D_cfg, Lx)
    D_x = _grad(D, x)
    D_y = _grad(D, y)
    div_D_grad_V = D * (V_xx + V_yy) + D_x * V_x + D_y * V_y

    p = params
    reaction_V = -p.k * V * (V - p.a) * (V - 1.0) - V * W
    I_stim = stimulus_current(x, t, stim, Lx)
    r_V = V_t - div_D_grad_V - reaction_V - I_stim

    eps = p.eps0 + (p.mu1 * W) / (V + p.mu2)
    reaction_W = eps * (-W - p.k * V * (V - p.a - 1.0))
    r_W = W_t - reaction_W

    return r_V, r_W
