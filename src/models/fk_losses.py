"""Loss terms for the Fenton-Karma MLP/KAN-PINN -- the Stage 9 generalization
of src/models/losses.py (Aliev-Panfilov) to an independent cardiac model,
built to the same contract so the rest of the pipeline (Trainer,
CollocationSampler, gradient-correlation engine, certificate) can be reused
unmodified:

    L_total = L_physics + lambda_ic * L_ic + lambda_bc * L_bc + lambda_data * L_data

Physics: PDE residual (r_u^2 + r_v^2 + r_w^2) at interior collocation points.
IC: resting state u=0, v=1, w=1 at t=0 (Fenton-Karma's gates are "fraction of
    channels available", not zero, at rest -- unlike Aliev-Panfilov's
    quiescent V=W=0). The stimulus is a forcing term in the PDE residual, not
    an initial condition, same as Aliev-Panfilov.
BC: no-flux, i.e. du/dn = 0 at the domain boundary (v, w have no spatial
    derivative in the Fenton-Karma equations, so -- exactly as for
    Aliev-Panfilov's W -- they need no BC).
Data: optional supervised MSE against sampled FD reference (x, y, t, u, v, w).

The reaction terms (J_fi, J_so, J_si, dv/dt, dw/dt) below are the torch
counterpart of src/solvers/fenton_karma_fd.py's _reaction -- same formulas,
same smooth sigmoid gate approximation, evaluated in torch instead of numpy
so autograd can differentiate through them. This mirrors how
src/models/losses.py's physics_residual re-implements (rather than imports)
the Aliev-Panfilov solver's eps(V, W) formula in torch.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.solvers.aliev_panfilov_fd import StimulusProtocol
from src.solvers.fenton_karma_fd import FentonKarmaParams


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """d(y)/d(x) via autograd, keeping the graph for higher-order derivatives."""
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def stimulus_current(x: torch.Tensor, t: torch.Tensor, stim: StimulusProtocol, Lx: float) -> torch.Tensor:
    """Forcing current I_stim(x, t): a left-edge strip active during [t_on, t_off]
    (optionally repeating), matching the FD solver's stimulus protocol exactly
    (identical to src/models/losses.py's stimulus_current -- the pacing
    protocol is PDE-agnostic, only duplicated here to keep this module
    import-independent of the Aliev-Panfilov loss module).
    """
    width = stim.width_frac * Lx
    in_strip = (x <= width).float()

    active = (t >= stim.t_on) & (t <= stim.t_off)
    if stim.repeat_every:
        phase = torch.remainder(t, stim.repeat_every)
        active = active | (phase <= (stim.t_off - stim.t_on))

    return stim.amplitude * in_strip * active.float()


def _sigmoid_gate(u: torch.Tensor, threshold: float, width: float) -> torch.Tensor:
    """Torch counterpart of src/solvers/fenton_karma_fd.py's _sigmoid_gate --
    same smooth Heaviside approximation, same formula, different backend."""
    return torch.sigmoid((u - threshold) / width)


def fk_reaction(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, params: FentonKarmaParams
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fenton-Karma reaction terms (du_reac, dv, dw), identical formula to
    FentonKarmaSolver._reaction (src/solvers/fenton_karma_fd.py), evaluated
    in torch."""
    p = params
    gate_p = _sigmoid_gate(u, p.u_c, p.gate_smoothing)
    gate_q = _sigmoid_gate(u, p.u_v, p.gate_smoothing)

    J_fi = -v * gate_p * (u - p.u_c) * (1.0 - u) / p.tau_d
    J_so = u * (1.0 - gate_p) / p.tau_o + gate_p / p.tau_r
    J_si = -w * (1.0 + torch.tanh(p.k * (u - p.u_csi))) / (2.0 * p.tau_si)

    tau_v_minus = gate_q * p.tau_v1_minus + (1.0 - gate_q) * p.tau_v2_minus
    dv = (1.0 - gate_p) * (1.0 - v) / tau_v_minus - gate_p * v / p.tau_v_plus
    dw = (1.0 - gate_p) * (1.0 - w) / p.tau_w_minus - gate_p * w / p.tau_w_plus

    du_reac = -(J_fi + J_so + J_si)
    return du_reac, dv, dw


def physics_residual(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    D: torch.Tensor,
    params: FentonKarmaParams,
    stim: StimulusProtocol,
    Lx: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PDE residuals (r_u, r_v, r_w) at the given collocation points.

    D: (N, 1) local diffusion coefficient at each (x, y) -- constant for
    homogeneous tissue, spatially varying (nearest-neighbor from the FD grid)
    for ischemic tissue. Only u diffuses (v, w are purely local gating ODEs),
    exactly as only V diffuses in the Aliev-Panfilov system.
    """
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)

    out = model(x, y, t)
    u, v, w = out[:, 0:1], out[:, 1:2], out[:, 2:3]

    u_t = _grad(u, t)
    u_x = _grad(u, x)
    u_y = _grad(u, y)
    u_xx = _grad(u_x, x)
    u_yy = _grad(u_y, y)
    v_t = _grad(v, t)
    w_t = _grad(w, t)

    du_reac, dv_reac, dw_reac = fk_reaction(u, v, w, params)
    I_stim = stimulus_current(x, t, stim, Lx)

    r_u = u_t - D * (u_xx + u_yy) - du_reac - I_stim
    r_v = v_t - dv_reac
    r_w = w_t - dw_reac

    return r_u, r_v, r_w


def boundary_residual(
    model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, normal: torch.Tensor
) -> torch.Tensor:
    """No-flux residual du/dn at boundary collocation points -- only on u (the
    diffusive variable), exactly as src/models/losses.py's boundary_residual
    enforces no-flux only on V (v, w have no spatial derivative here either).
    """
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)

    out = model(x, y, t)
    u = out[:, 0:1]
    u_x = _grad(u, x)
    u_y = _grad(u, y)

    return u_x * normal[:, 0:1] + u_y * normal[:, 1:2]


@dataclass
class LossWeights:
    physics: float = 1.0
    ic: float = 1.0
    bc: float = 1.0
    data: float = 1.0


def total_loss(
    model: torch.nn.Module,
    batch: dict,
    params: FentonKarmaParams,
    stim: StimulusProtocol,
    Lx: float,
    weights: LossWeights,
) -> dict:
    """batch holds the collocation/IC/BC/data tensors for one training step
    (see src/utils/sampler_fk.py for how it's constructed)."""
    r_u, r_v, r_w = physics_residual(
        model,
        batch["interior_x"],
        batch["interior_y"],
        batch["interior_t"],
        batch["interior_D"],
        params,
        stim,
        Lx,
    )
    l_physics = (r_u**2 + r_v**2 + r_w**2).mean()

    ic_out = model(batch["ic_x"], batch["ic_y"], batch["ic_t"])
    l_ic = (
        (ic_out[:, 0:1] - batch["ic_u"]) ** 2
        + (ic_out[:, 1:2] - batch["ic_v"]) ** 2
        + (ic_out[:, 2:3] - batch["ic_w"]) ** 2
    ).mean()

    du_dn = boundary_residual(model, batch["bc_x"], batch["bc_y"], batch["bc_t"], batch["bc_normal"])
    l_bc = (du_dn**2).mean()

    if batch.get("data_x") is not None and batch["data_x"].numel() > 0:
        data_out = model(batch["data_x"], batch["data_y"], batch["data_t"])
        l_data = (
            (data_out[:, 0:1] - batch["data_u"]) ** 2
            + (data_out[:, 1:2] - batch["data_v"]) ** 2
            + (data_out[:, 2:3] - batch["data_w"]) ** 2
        ).mean()
    else:
        l_data = torch.zeros((), device=batch["interior_x"].device)

    total = weights.physics * l_physics + weights.ic * l_ic + weights.bc * l_bc + weights.data * l_data
    return {"total": total, "physics": l_physics, "ic": l_ic, "bc": l_bc, "data": l_data}
