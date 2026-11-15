"""Phase 2 (E2): a generic KAN backbone, parameterized by basis family,
sharing `ChebyKAN`'s exact `(x, y, t) -> (V, W)` contract (`hidden_dims`,
`degree` -- kept as the constructor kwarg name for drop-in compatibility
with existing configs/sweep code, even though for non-Chebyshev bases it
means "G", not literally "polynomial degree" -- `Lx`, `Ly`, `T`,
`n_outputs`), so `src/diagnostics/basis_probe.py`'s training loop and every
existing evaluation function (`compute_correlation_length`, `certificate`,
etc.) work on it unmodified.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.generic_kan_layer import BASIS_REGISTRY, GenericKANLayer


class GenericKAN(nn.Module):
    def __init__(
        self,
        basis: str,
        hidden_dims: tuple[int, ...] = (32, 32),
        degree: int = 8,
        Lx: float = 1.0,
        Ly: float = 1.0,
        T: float = 1.0,
        n_outputs: int = 2,
        n_inputs: int = 3,
    ):
        """n_inputs: see ChebyKAN -- 3 for (x, y, t); other values go through
        `forward_normalized` (inputs already in [-1, 1])."""
        super().__init__()
        if basis not in BASIS_REGISTRY:
            raise ValueError(f"Unknown basis {basis!r}, choose from {list(BASIS_REGISTRY)}")
        self.basis = basis
        self.is_local = BASIS_REGISTRY[basis]["is_local"]
        self.degree = degree  # G, in this module's naming (see module docstring)
        self.register_buffer("_scale", torch.tensor([2.0 / Lx, 2.0 / Ly, 2.0 / T]))

        dims = [n_inputs, *hidden_dims, n_outputs]
        self.layers = nn.ModuleList(GenericKANLayer(dims[i], dims[i + 1], basis, degree) for i in range(len(dims) - 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.forward_normalized(torch.cat([x, y, t], dim=-1) * self._scale - 1.0)

    def forward_normalized(self, out: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            out = layer(out)
        return out
