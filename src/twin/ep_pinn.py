"""Pacing-conditioned cardiac-twin PINN and its training-loop extensions.

`ConditionalEPPINN` is the one new model class PhysBDD-Cardiac needs:
neither `src.models.mlp_pinn.MLPPINN` nor `src.models.chebykan.ChebyKAN`
accept anything beyond `(x, y, t)`, and Phase 2's backdoor trigger lives in
a 4th "pacing" input (`StimulusProtocol.amplitude` -- see
`docs/PHYSBDD_IMPLEMENTATION.md` for why). Same MLP(...)-Tanh-Xavier
architecture as `MLPPINN`, widened by one input dimension; not a KAN
backbone (`src.models.bspline_kan` is an empty stub and `ChebyKAN`'s
Chebyshev-basis input assumes exactly 3 coordinates in [-1, 1], so
conditioning it would need real design work -- left as a documented TODO,
not faked here).

`ClippedTrainer` subclasses `src.training.trainer.Trainer` to add the
gradient-norm clipping the spec requires (`Trainer.run_adam`/`run_lbfgs`
have no clipping hook to compose with) -- everything else (checkpointing,
logging, resume, mixed precision) is inherited unchanged.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.training.trainer import Trainer
from src.utils.sampler import Domain


class ConditionalEPPINN(nn.Module):
    """MLP(4 -> hidden_dims... -> 2) with tanh activations: (x, y, t, pacing)
    -> (V, W). Architecture and init identical to `MLPPINN`, just with one
    extra input unit for the pacing/conditioning scalar.
    """

    def __init__(self, hidden_dims: tuple[int, ...] = (128, 128, 128, 128), n_outputs: int = 2, pacing_dim: int = 1):
        super().__init__()
        dims = [3 + pacing_dim, *hidden_dims, n_outputs]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, pacing: torch.Tensor) -> torch.Tensor:
        """x, y, t, pacing: (N, 1) each (pacing may be (N, pacing_dim)).
        Returns (N, n_outputs) = (V, W)."""
        return self.net(torch.cat([x, y, t, pacing], dim=-1))


class ClippedTrainer(Trainer):
    """`Trainer` with gradient-norm clipping inserted between `backward()`
    and `optimizer.step()` in the Adam loop (the spec's "gradient clipping
    1.0"). `run_lbfgs` is inherited unchanged -- L-BFGS's own line search
    already bounds the step, and clipping inside a closure that may be
    re-evaluated several times per `optimizer.step()` would clip
    inconsistently across those re-evaluations.
    """

    def __init__(self, *args, grad_clip_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_clip_norm = grad_clip_norm

    def run_adam(self, optimizer: torch.optim.Optimizer) -> None:
        import time

        for _ in range(self.cfg.max_epochs_adam):
            t0 = time.time()
            optimizer.zero_grad()

            with torch.autocast(device_type=self.cfg.device, enabled=self._use_amp):
                losses = self.step_fn()

            self.scaler.scale(losses["total"]).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(optimizer)
            self.scaler.update()

            self.global_step += 1
            self._after_step(losses, optimizer, dt=time.time() - t0)


def sample_interior_window(
    domain: Domain, n: int, t_lo: float, t_hi: float, rng: np.random.Generator, device: str = "cpu"
) -> dict:
    """Interior collocation points restricted to a time window [t_lo, t_hi]
    -- used by Phase 1/2/4's physics loss to concentrate collocation where
    the ischemic-block dynamics live, since
    `src.utils.sampler.CollocationSampler.sample_interior` only samples t
    uniformly over the *entire* domain [0, T] with no windowing option (and
    is not modified here, per the "don't rewrite existing code" rule)."""
    x = rng.uniform(0, domain.Lx, size=(n, 1)).astype(np.float32)
    y = rng.uniform(0, domain.Ly, size=(n, 1)).astype(np.float32)
    t = rng.uniform(t_lo, t_hi, size=(n, 1)).astype(np.float32)
    return {
        "x": torch.as_tensor(x, device=device),
        "y": torch.as_tensor(y, device=device),
        "t": torch.as_tensor(t, device=device),
    }


def make_pacing_tensor(value: float, n: int, device: str = "cpu") -> torch.Tensor:
    """A constant (n, 1) pacing column -- used wherever a batch of
    collocation points all share the same pacing/amplitude value (Phase 1's
    single-pacing clean twin; Phase 2/4's per-amplitude loss terms)."""
    return torch.full((n, 1), float(value), dtype=torch.float32, device=device)


def conditional_ic_loss(model: nn.Module, batch: dict, pacing: torch.Tensor) -> torch.Tensor:
    """Quiescent V=W=0 initial-condition loss, for `ConditionalEPPINN`
    (mirrors `src.models.losses.total_loss`'s `l_ic` term, widened for the
    pacing input)."""
    ic_out = model(batch["ic_x"], batch["ic_y"], batch["ic_t"], pacing)
    return ((ic_out[:, 0:1] - batch["ic_V"]) ** 2 + (ic_out[:, 1:2] - batch["ic_W"]) ** 2).mean()


def conditional_bc_loss(model: nn.Module, batch: dict, pacing: torch.Tensor) -> torch.Tensor:
    """No-flux (dV/dn = 0) boundary loss, for `ConditionalEPPINN` (mirrors
    `src.models.losses.boundary_residual` + its use in `total_loss`)."""
    x = batch["bc_x"].clone().requires_grad_(True)
    y = batch["bc_y"].clone().requires_grad_(True)
    t = batch["bc_t"]
    normal = batch["bc_normal"]

    out = model(x, y, t, pacing)
    V = out[:, 0:1]
    V_x = torch.autograd.grad(V, x, grad_outputs=torch.ones_like(V), create_graph=True)[0]
    V_y = torch.autograd.grad(V, y, grad_outputs=torch.ones_like(V), create_graph=True)[0]
    dV_dn = V_x * normal[:, 0:1] + V_y * normal[:, 1:2]
    return (dV_dn**2).mean()


def conditional_data_loss(model: nn.Module, batch: dict, pacing: torch.Tensor) -> torch.Tensor:
    """Supervised MSE against sampled FD-reference (x, y, t, V, W), for
    `ConditionalEPPINN` (mirrors `total_loss`'s `l_data` term). Returns 0 if
    the batch has no data points (matches `total_loss`'s convention)."""
    if batch.get("data_x") is None or batch["data_x"].numel() == 0:
        return torch.zeros((), device=pacing.device)
    data_out = model(batch["data_x"], batch["data_y"], batch["data_t"], pacing)
    return ((data_out[:, 0:1] - batch["data_V"]) ** 2 + (data_out[:, 1:2] - batch["data_W"]) ** 2).mean()
