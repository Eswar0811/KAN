"""Stage 14 (Experiment C): a new, independent model for inverse
conductivity recovery -- predicts V(x,y,t), W(x,y,t) *and* a learnable
spatial conductivity field D(x,y) from sparse observations.

Completely separate from the forward-propagation Stable MLP-PINN / Stable
ChebyKAN checkpoints: this is a fresh architecture, trained from scratch by
`scripts/run_inverse_recovery.py`, with its own checkpoints under
`results/inverse_recovery/checkpoints/`. It reuses `src.models.mlp_pinn.
MLPPINN` (imported, not modified) as its state-prediction sub-network --
exactly the same class every other stage in this repository already
imports and instantiates -- but always with freshly-initialized weights,
never loading a pretrained checkpoint from `results/checkpoints/`.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.diagnostics.stability_probe import BoundedOutputWrapper
from src.models.mlp_pinn import MLPPINN

__all__ = ["ConductivityField", "InverseRecoveryModel"]


class ConductivityField(nn.Module):
    """Coordinate network D_phi(x, y) -> a single positive scalar, the
    conductivity this stage is trying to recover. Output is bounded to
    `[D_min, D_max]` via a scaled sigmoid (not softplus+floor) so the
    network can never predict a non-physical negative or runaway-large
    value regardless of initialization/training dynamics -- `D_min`/`D_max`
    should bracket the known physical range for the tissue being fit
    (healthy D=1.0 down to severely ischemic D as low as 2e-4 in this
    repository's synthetic dataset).
    """

    def __init__(self, hidden_dims: tuple[int, ...] = (32, 32), D_min: float = 1e-4, D_max: float = 1.2):
        super().__init__()
        self.D_min = D_min
        self.D_max = D_max

        dims = (2,) + tuple(hidden_dims) + (1,)
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raw = self.net(torch.cat([x, y], dim=-1))
        return self.D_min + (self.D_max - self.D_min) * torch.sigmoid(raw)


class InverseRecoveryModel(nn.Module):
    """Composite model: a state network `(x,y,t) -> (V,W)` (reused
    `MLPPINN`, fresh weights) plus an independent conductivity network
    `(x,y) -> D` (`ConductivityField`, time-independent since D is a static
    tissue property in this framework). The two networks are trained
    jointly -- see `src.models.inverse_losses.inverse_total_loss` -- so
    gradients from both the physics residual and the sparse-observation
    data loss flow into `d_net`'s parameters, in addition to `state_net`'s.
    """

    def __init__(
        self, state_hidden_dims: tuple[int, ...] = (64, 64, 64), d_hidden_dims: tuple[int, ...] = (32, 32),
        D_min: float = 1e-4, D_max: float = 1.2, state_output_bound: tuple[float, float] = (1.2, -0.1),
    ):
        super().__init__()
        # BoundedOutputWrapper (src/diagnostics/stability_probe.py, unmodified
        # here) is this repository's own already-validated fix for exactly the
        # instability a fresh, untrained coordinate network produces when its
        # raw output feeds the Aliev-Panfilov cubic reaction term (see
        # results/stability_report.md) -- reused rather than reinvented.
        inner_state_net = MLPPINN(hidden_dims=state_hidden_dims, n_outputs=2)
        scale, shift = state_output_bound
        self.state_net = BoundedOutputWrapper(inner_state_net, scale=scale, shift=shift)
        self.d_net = ConductivityField(d_hidden_dims, D_min=D_min, D_max=D_max)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.state_net(x, y, t)

    def predict_D(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.d_net(x, y)

    def predict_D_grid(self, nx: int, ny: int, Lx: float, Ly: float, device: str = "cpu") -> "torch.Tensor":
        """Convenience: evaluate the recovered D field on a regular
        `(ny, nx)` grid spanning `[0,Lx] x [0,Ly]`, matching the FD
        solver's own grid convention -- for direct comparison against a
        ground-truth `D` array of the same shape.
        """
        xs = torch.linspace(0.0, Lx, nx, device=device)
        ys = torch.linspace(0.0, Ly, ny, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        with torch.no_grad():
            D = self.d_net(grid_x.reshape(-1, 1), grid_y.reshape(-1, 1))
        return D.reshape(ny, nx)
