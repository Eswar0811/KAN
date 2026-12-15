"""Stage 14 (Experiment C): loss terms for joint state + conductivity
recovery.

    L_total = L_physics + lambda_data * L_data + lambda_smooth * L_smooth
              + lambda_ic * L_ic + lambda_bc * L_bc

Physics: PDE residual, `src.models.losses.physics_residual` in its
conservative div(D grad V) form (grad_D supplied from the D network) -- but with `D` supplied as the *model's
own* `d_net(x,y)` prediction instead of a precomputed ground-truth tensor,
so gradients flow into the conductivity network too.
Data: sparse "electrode" MSE on V only (transmembrane-voltage-like signal;
matches what a real electrode array would actually measure -- W is a
recovery-variable, not directly observed).
Smooth: L2 penalty on the *spatial gradient* of the predicted D field at
the same interior collocation points -- the regularizer the guide asks for,
encoding a mild prior that conductivity varies smoothly rather than
pixel-to-pixel, without hard-coding a specific patch shape.
IC/BC: identical formulas to `src.models.losses` (`boundary_residual`,
reused directly), applied to the state sub-network only -- optional,
included because they're cheap and stabilize the state network the same
way they do for forward training.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.models.inverse_pinn import InverseRecoveryModel
from src.models.losses import _grad, boundary_residual, physics_residual
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol

__all__ = ["InverseLossWeights", "inverse_total_loss"]


@dataclass
class InverseLossWeights:
    physics: float = 1.0
    data: float = 10.0  # upweighted: sparse (few-point) supervision needs a stronger pull than dense physics sampling
    smooth: float = 1.0e-3
    ic: float = 1.0
    bc: float = 1.0


def inverse_total_loss(
    model: InverseRecoveryModel,
    batch: dict,
    params: AlievPanfilovParams,
    stim: StimulusProtocol,
    Lx: float,
    weights: InverseLossWeights,
) -> dict:
    """`batch` holds the same interior/ic/bc collocation tensors
    `src.utils.sampler.CollocationSampler` already produces (its
    `interior_D` key, if present, is ignored -- the whole point of this
    stage is that D is unknown and predicted, never fed in), plus
    `data_x/data_y/data_t/data_V` from the *sparse electrode* sampler (see
    `scripts/run_inverse_recovery.py::sample_electrode_batch`) -- note only
    `data_V` is used (see module docstring on why W isn't).
    """
    x, y, t = batch["interior_x"], batch["interior_y"], batch["interior_t"]

    x_d = x.clone().requires_grad_(True)
    y_d = y.clone().requires_grad_(True)
    D_pred = model.predict_D(x_d, y_d)

    dD_dx = _grad(D_pred, x_d)
    dD_dy = _grad(D_pred, y_d)

    # Conservative form div(D grad V), as in Eq. (1) and src/twin/residual.py
    # (the D_x*V_x + D_y*V_y terms are what the old D*Laplacian(V) loss omitted).
    r_V, r_W = physics_residual(model.state_net, x, y, t, D_pred, params, stim, Lx, grad_D=(dD_dx, dD_dy))
    l_physics = (r_V**2 + r_W**2).mean()
    l_smooth = (dD_dx**2 + dD_dy**2).mean()

    ic_out = model.state_net(batch["ic_x"], batch["ic_y"], batch["ic_t"])
    l_ic = ((ic_out[:, 0:1] - batch["ic_V"]) ** 2 + (ic_out[:, 1:2] - batch["ic_W"]) ** 2).mean()

    dV_dn = boundary_residual(model.state_net, batch["bc_x"], batch["bc_y"], batch["bc_t"], batch["bc_normal"])
    l_bc = (dV_dn**2).mean()

    data_out = model.state_net(batch["data_x"], batch["data_y"], batch["data_t"])
    l_data = ((data_out[:, 0:1] - batch["data_V"]) ** 2).mean()

    total = (
        weights.physics * l_physics + weights.data * l_data + weights.smooth * l_smooth
        + weights.ic * l_ic + weights.bc * l_bc
    )
    return {"total": total, "physics": l_physics, "data": l_data, "smooth": l_smooth, "ic": l_ic, "bc": l_bc}
