"""Baseline MLP-PINN: (x, y, t) -> (V, W) for the Aliev-Panfilov system."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPPINN(nn.Module):
    """MLP(3 -> hidden_dims... -> 2) with tanh activations between hidden layers."""

    def __init__(self, hidden_dims: tuple[int, ...] = (128, 128, 128, 128), n_outputs: int = 2):
        """n_outputs: size of the state vector this network predicts -- 2 for
        Aliev-Panfilov (V, W), 3 for Fenton-Karma (u, v, w). Defaults to 2 so
        every existing Aliev-Panfilov config/checkpoint is unaffected.
        """
        super().__init__()
        dims = [3, *hidden_dims, n_outputs]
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

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x, y, t: (N, 1) each. Returns (N, 2) = (V, W)."""
        return self.net(torch.cat([x, y, t], dim=-1))
