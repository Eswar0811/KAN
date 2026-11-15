"""ChebyKAN backbone: (x, y, t) -> (V, W), replacing MLPPINN's tanh-MLP edges
with trainable Chebyshev-polynomial edges (degree G, the "grid" parameter this
project's whole diagnostic apparatus is built around). Same input/output
contract as MLPPINN, so it's a drop-in replacement in the training pipeline --
only build_model() needs to change to swap between them.

Chebyshev polynomials are only well-behaved on [-1, 1], and (unlike an MLP's
first linear layer) a ChebyKANLayer has no learnable rescaling before its
internal tanh squash. Raw physical coordinates (x up to Lx, t up to T, often
>> 1) must therefore be linearly normalized to [-1, 1] using the domain's
known bounds *before* the first layer, or every point would saturate to
nearly the same tanh output and the model couldn't tell points apart.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.chebykan_layer import ChebyKANLayer


class ChebyKAN(nn.Module):
    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (32, 32),
        degree: int = 8,
        Lx: float = 1.0,
        Ly: float = 1.0,
        T: float = 1.0,
        n_outputs: int = 2,
        n_inputs: int = 3,
    ):
        """n_outputs: size of the state vector this network predicts -- 2 for
        Aliev-Panfilov (V, W), 3 for Fenton-Karma (u, v, w). Defaults to 2 so
        every existing Aliev-Panfilov config/checkpoint is unaffected.
        n_inputs: 3 for the (x, y, t) contract; other values (e.g. 4 for the
        3-D twin, src/models/twin3d.py) are used via `forward_normalized` with
        inputs already in [-1, 1]. Default 3 keeps every checkpoint loadable.
        """
        super().__init__()
        self.degree = degree
        self.register_buffer("_scale", torch.tensor([2.0 / Lx, 2.0 / Ly, 2.0 / T]))

        dims = [n_inputs, *hidden_dims, n_outputs]
        self.layers = nn.ModuleList(ChebyKANLayer(dims[i], dims[i + 1], degree) for i in range(len(dims) - 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_normalized(torch.cat([x, y, t], dim=-1) * self._scale - 1.0)

    def forward_normalized(self, out: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            out = layer(out)
        return out
