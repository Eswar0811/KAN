"""Loss terms for the Aliev-Panfilov MLP/KAN-PINN:

    L_total = L_physics + lambda_ic * L_ic + lambda_bc * L_bc + lambda_data * L_data

Physics: PDE residual (r_V^2 + r_W^2) at interior collocation points.
IC: quiescent V=W=0 state at t=0 (the stimulus is a forcing term in the PDE
    residual, not an initial condition -- see stimulus_current below).
BC: no-flux, i.e. dV/dn = 0 at the domain boundary (W has no spatial
    derivative in the Aliev-Panfilov equations, so it needs no BC).
Data: optional supervised MSE against sampled FD reference (x, y, t, V, W).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """d(y)/d(x) via autograd, keeping the graph for higher-order derivatives."""
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def stimulus_current(x: torch.Tensor, t: torch.Tensor, stim: StimulusProtocol, Lx: float) -> torch.Tensor:
    """Forcing current I_stim(x, t): a left-edge strip active during [t_on, t_off]
    (optionally repeating), matching the FD solver's stimulus protocol exactly.
    """
    width = stim.width_frac * Lx
    in_strip = (x <= width).float()

    active = (t >= stim.t_on) & (t <= stim.t_off)
    if stim.repeat_every:
        phase = torch.remainder(t, stim.repeat_every)
        active = active | (phase <= (stim.t_off - stim.t_on))

    return stim.amplitude * in_strip * active.float()


def physics_residual(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    D: torch.Tensor,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    Lx: float,
    grad_D: "tuple[torch.Tensor, torch.Tensor] | None" = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PDE residuals (r_V, r_W) at the given collocation points.

    grad_D: optional (D_x, D_y), each (N, 1). When given, the conservative form
    div(D grad V) = D*(V_xx+V_yy) + D_x*V_x + D_y*V_y is used (Eq. (1) of the
    manuscript); when None, D is treated as locally constant (D*Laplacian(V)).

    D: (N, 1) local diffusion coefficient at each (x, y) -- constant for
    homogeneous tissue, spatially varying (nearest-neighbor from the FD grid)
    for ischemic tissue.
    """
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)

    out = model(x, y, t)
    V, W = out[:, 0:1], out[:, 1:2]

    V_t = _grad(V, t)
    V_x = _grad(V, x)
    V_y = _grad(V, y)
    V_xx = _grad(V_x, x)
    V_yy = _grad(V_y, y)
    W_t = _grad(W, t)

    p = params
    reaction_V = -p.k * V * (V - p.a) * (V - 1.0) - V * W
    I_stim = stimulus_current(x, t, stim, Lx)
    div_D_grad_V = D * (V_xx + V_yy)
    if grad_D is not None:
        div_D_grad_V = div_D_grad_V + grad_D[0] * V_x + grad_D[1] * V_y
    r_V = V_t - div_D_grad_V - reaction_V - I_stim

    eps = p.eps0 + (p.mu1 * W) / (V + p.mu2)
    reaction_W = eps * (-W - p.k * V * (V - p.a - 1.0))
    r_W = W_t - reaction_W

    return r_V, r_W


def boundary_residual(
    model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, normal: torch.Tensor
) -> torch.Tensor:
    """No-flux residual dV/dn at boundary collocation points.

    normal: (N, 2) unit outward normal at each boundary point.
    """
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)

    out = model(x, y, t)
    V = out[:, 0:1]
    V_x = _grad(V, x)
    V_y = _grad(V, y)

    return V_x * normal[:, 0:1] + V_y * normal[:, 1:2]


@dataclass
class LossWeights:
    physics: float = 1.0
    ic: float = 1.0
    bc: float = 1.0
    data: float = 1.0


def total_loss(
    model: torch.nn.Module,
    batch: dict,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    Lx: float,
    weights: LossWeights,
) -> dict:
    """batch holds the collocation/IC/BC/data tensors for one training step
    (see src/utils/sampler.py for how it's constructed)."""
    r_V, r_W = physics_residual(
        model,
        batch["interior_x"],
        batch["interior_y"],
        batch["interior_t"],
        batch["interior_D"],
        params,
        stim,
        Lx,
    )
    l_physics = (r_V**2 + r_W**2).mean()

    ic_out = model(batch["ic_x"], batch["ic_y"], batch["ic_t"])
    l_ic = ((ic_out[:, 0:1] - batch["ic_V"]) ** 2 + (ic_out[:, 1:2] - batch["ic_W"]) ** 2).mean()

    dV_dn = boundary_residual(model, batch["bc_x"], batch["bc_y"], batch["bc_t"], batch["bc_normal"])
    l_bc = (dV_dn**2).mean()

    if batch.get("data_x") is not None and batch["data_x"].numel() > 0:
        data_out = model(batch["data_x"], batch["data_y"], batch["data_t"])
        l_data = ((data_out[:, 0:1] - batch["data_V"]) ** 2 + (data_out[:, 1:2] - batch["data_W"]) ** 2).mean()
    else:
        l_data = torch.zeros((), device=batch["interior_x"].device)

    total = weights.physics * l_physics + weights.ic * l_ic + weights.bc * l_bc + weights.data * l_data
    return {"total": total, "physics": l_physics, "ic": l_ic, "bc": l_bc, "data": l_data}
