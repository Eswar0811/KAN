"""A single Chebyshev-KAN layer: each (input, output) edge is a trainable
degree-G Chebyshev polynomial expansion y_o = sum_i sum_d c_{i,o,d} * T_d(x_i),
rather than a fixed weight followed by a shared nonlinearity.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.utils.chebyshev import chebyshev_basis


class ChebyKANLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, degree: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree

        # coeffs[i, o, d] is the weight of T_d(x_i) on the edge input i -> output o.
        self.coeffs = nn.Parameter(torch.empty(in_features, out_features, degree + 1))
        std = 1.0 / (in_features * (degree + 1)) ** 0.5
        nn.init.normal_(self.coeffs, mean=0.0, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, in_features). Returns (N, out_features).

        tanh keeps this layer's input inside Chebyshev polynomials' stable
        [-1, 1] domain regardless of what the previous layer produced -- a
        ChebyKANLayer has no learnable linear rescaling before this, unlike an
        MLP's weight matrix, so it has to squash explicitly.
        """
        x = torch.tanh(x)
        basis = chebyshev_basis(x, self.degree)  # (N, in_features, degree + 1)
        return torch.einsum("nid,iod->no", basis, self.coeffs)
